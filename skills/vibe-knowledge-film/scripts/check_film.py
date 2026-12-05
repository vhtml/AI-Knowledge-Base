#!/usr/bin/env python3
"""校验一条 Vibe 知识动画的工程：施工图与渲染代码是否对得上，指标是否达标。

这个脚本解决什么问题：知识短片最容易出的两类错，是"字幕、分镜表、渲染代码各说各话"，
以及"指标看着差不多，其实没达标"。这两类错肉眼看一遍很难发现，
但会让片子在最后一步翻车，返工成本是片段的几十倍。

它只读不写、纯标准库、不联网：
    python3 scripts/check_film.py <工程目录>
    python3 scripts/check_film.py <工程目录> --json

stdout 输出 JSON（结果数组），诊断信息走 stderr。退出码 0 = 全过，1 = 有检查项没过。

判据常量来自本仓库《Vibe 知识动画》十二章与附录 B/C/E：
句长 ≤ 24 字、停留 3–5 秒、语速 4.4–7 字/秒、"不画"占比 15%–30%、
片名卡在片长 5%–30%、至少一段 ≥ 2 秒纯画面、1920×1080 @30fps、yuv420p、
render(t) 纯函数、事实表双向核对。
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import wave
from fractions import Fraction
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# —— 判据常量：改这里等于改口径，必须同时改教程 ——
MAX_SUBTITLE_CHARS = 24
HOLD_MIN, HOLD_MAX = 3.0, 5.0
SPEED_MIN, SPEED_MAX = 4.4, 7.0
NO_DRAW_MIN, NO_DRAW_MAX = 0.15, 0.30
TITLE_CARD_MIN, TITLE_CARD_MAX = 0.05, 0.30
CARD_HOLD_MIN = 3.0
MIN_BLANK_SECONDS = 2.0
BLANK_EVERY_SECONDS = 30
EXPECTED_WIDTH, EXPECTED_HEIGHT = 1920, 1080
EXPECTED_FPS = 30
EXPECTED_PIX_FMT = "yuv420p"

DRAW_STYLES = ("位置排布", "时间推进", "比例分割", "对照比较", "代入体验", "道具实验")
# 声音登记表的事件名。取值来自教程 09-声音.md 的四种用法与附录-D 的分镜表。
SOUND_EVENTS = ("noise", "split", "rise", "merge")
COLOR_TOKENS = ("金色", "玫红", "青色")
MEDIA_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg",
    ".mp3", ".wav", ".m4a", ".aac", ".mp4", ".mov", ".webm",
}

MARKER_RE = re.compile(r"\{[^}]*\}")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
COMMENT_LINE_RE = re.compile(r"//[^\n]*")
NONDETERMINISM = ("Math.random", "Date.now", "performance.now", "new Date")

REQUIRED_FILES = {
    "plan": ("storyboard.md", "facts.csv", "subtitles.json", "timeline.json"),
    "film": ("index.html", "film.js", "scenes.js"),
}


@dataclass
class Finding:
    """一条检查结果。ok=False 表示这条没过。"""

    check: str
    ok: bool | None
    detail: str = ""


@dataclass
class Report:
    """一次校验的结论。"""

    findings: list[Finding] = field(default_factory=list)

    def add(self, check: str, ok: bool, detail: str = "") -> None:
        self.findings.append(Finding(check, ok, detail))

    @property
    def failed(self) -> list[Finding]:
        return [f for f in self.findings if f.ok is False]

    @property
    def ok(self) -> bool:
        return not self.failed


def strip_markers(text: str) -> str:
    """去掉染色标记，剩下的是观众真正读到的字。"""
    return MARKER_RE.sub("", text or "").strip()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def split_markdown_row(line: str) -> list[str]:
    """把一行 markdown 表格切成单元格。"""
    cells = line.strip().removeprefix("|").removesuffix("|").split("|")
    return [c.strip() for c in cells]


def parse_storyboard(path: Path) -> list[dict[str, str]]:
    """取出分镜表的行。表头必须同时含"字幕"和"画法"，避免认错时间轴表。"""
    rows: list[dict[str, str]] = []
    header: list[str] | None = None
    for line in read_text(path).splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            header = None
            continue
        cells = split_markdown_row(stripped)
        if set(cells) <= {"---", ""}:
            continue
        if header is None:
            if "字幕" in cells and "画法" in cells:
                if cells != ["镜", "字幕", "画法", "屏上是什么", "它在干什么", "小字", "观众明白了什么", "声音"]:
                    raise ValueError("分镜表应按模板填写八列，最后一列为「声音」")
                header = cells
            continue
        if len(cells) != len(header):
            raise ValueError(f"第 {len(rows) + 1} 镜有 {len(cells)} 列，应为 {len(header)} 列；静音保留空格")
        rows.append({key: cells[i] for i, key in enumerate(header)})
    return rows


def extract_json_array(source: str, name: str) -> list | None:
    """从 JS 源码里取一个 JSON 数组字面量。"""
    match = re.search(
        r"const\s+" + re.escape(name) + r"\s*=\s*(\[.*?\])\s*;",
        source,
        re.DOTALL,
    )
    if not match:
        return None
    try:
        value = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def extract_config(source: str) -> dict[str, float]:
    """从 JS 源码里取 CONFIG 里的数值字段。"""
    match = re.search(r"const\s+CONFIG\s*=\s*\{(.*?)\}\s*;", source, re.DOTALL)
    if not match:
        return {}
    config: dict[str, float] = {}
    for key, value in re.findall(r"(\w+)\s*:\s*([0-9.]+)", match.group(1)):
        config[key] = float(value)
    return config


def strip_comments(source: str) -> str:
    """扫描前先剥注释：注释里写"不要用 Math.random"是正常说明文字，不该算违规。"""
    source = COMMENT_BLOCK_RE.sub("", source)
    return COMMENT_LINE_RE.sub("", source)


def check_structure(project: Path, report: Report) -> bool:
    missing: list[str] = []
    for folder, names in REQUIRED_FILES.items():
        for name in names:
            if not (project / folder / name).is_file():
                missing.append(f"{folder}/{name}")
    if missing:
        report.add("工程结构", False, "缺少文件：" + "、".join(missing))
        return False
    report.add("工程结构", True, "plan/ 四件套与 film/ 三件套齐全")
    return True


def load_inputs(project: Path, report: Report):
    """读入四件套与渲染代码。读不进来就在这里停下，后面的检查没意义。"""
    try:
        rows = parse_storyboard(project / "plan" / "storyboard.md")
        cues = json.loads(read_text(project / "plan" / "subtitles.json")).get("cues", [])
        scenes = json.loads(read_text(project / "plan" / "timeline.json")).get("scenes", [])
    except (ValueError, OSError, AttributeError) as exc:
        report.add("读取施工图", False, f"读不出来：{exc}")
        return None

    film_js = read_text(project / "film" / "film.js")
    subs_js = extract_json_array(film_js, "SUBS")
    scenes_js = extract_json_array(film_js, "SCENES")
    if subs_js is None:
        report.add("film.js 可解析", False, "SUBS 不是合法 JSON 字面量，无法机器核对")
        return None
    if scenes_js is None:
        report.add("film.js 可解析", False, "SCENES 不是合法 JSON 字面量，无法机器核对")
        return None

    report.add("读取施工图", True, f"分镜 {len(rows)} 镜、字幕 {len(cues)} 条、场景 {len(scenes)} 段")
    return {
        "rows": rows,
        "cues": cues,
        "scenes": scenes,
        "subs_js": subs_js,
        "scenes_js": scenes_js,
        "config": extract_config(film_js),
        "film_js": film_js,
        "scenes_js_source": read_text(project / "film" / "scenes.js"),
    }


def check_storyboard_matches_cues(data: dict, report: Report) -> None:
    """分镜表 ↔ 字幕稿 ↔ film.js 的 SUBS，三处必须逐字一致。"""
    rows, cues, subs_js = data["rows"], data["cues"], data["subs_js"]
    if len(rows) != len(cues):
        report.add(
            "分镜 ↔ 字幕条数",
            False,
            f"分镜表 {len(rows)} 行，字幕稿 {len(cues)} 条，对不上",
        )
        return
    report.add("分镜 ↔ 字幕条数", True, f"{len(rows)} 行 ↔ {len(cues)} 条")

    mismatches: list[str] = []
    for index, (row, cue) in enumerate(zip(rows, cues), start=1):
        board = row.get("字幕", "")
        if board != cue.get("text", ""):
            mismatches.append(f"第 {index} 镜字幕不一致")
        note = row.get("小字", "")
        if note != (cue.get("note") or ""):
            mismatches.append(f"第 {index} 镜小字不一致")
    if mismatches:
        report.add("分镜 ↔ 字幕逐字一致", False, "；".join(mismatches[:8]))
    else:
        report.add("分镜 ↔ 字幕逐字一致", True, "字幕与小字逐字对得上")

    if len(subs_js) != len(cues):
        report.add(
            "film.js ↔ 字幕稿",
            False,
            f"film.js 的 SUBS 有 {len(subs_js)} 条，字幕稿有 {len(cues)} 条",
        )
        return
    code_mismatch = [
        f"第 {i} 镜" for i, (a, b) in enumerate(zip(subs_js, cues), start=1)
        if a.get("text") != b.get("text") or a.get("t") != b.get("t") or a.get("hold") != b.get("hold")
    ]
    if code_mismatch:
        report.add("film.js ↔ 字幕稿", False, "；".join(code_mismatch[:8]))
    else:
        report.add("film.js ↔ 字幕稿", True, "SUBS 与字幕稿一致")


def check_subtitle_rules(data: dict, report: Report) -> None:
    """字幕四条判据：句长、停留、语速、染色。"""
    cues = data["cues"]
    problems: list[str] = []
    speeds: list[float] = []

    for index, cue in enumerate(cues, start=1):
        kind = cue.get("kind", "line")
        text = cue.get("text", "")
        hold = float(cue.get("hold", 0))
        chars = len(strip_markers(text))

        if kind == "line":
            if chars > MAX_SUBTITLE_CHARS:
                problems.append(f"第 {index} 句 {chars} 字，超出 {MAX_SUBTITLE_CHARS} 字")
            if not (HOLD_MIN <= hold <= HOLD_MAX):
                problems.append(f"第 {index} 句停留 {hold}s，不在 {HOLD_MIN}–{HOLD_MAX}s")
            if hold > 0:
                speed = chars / hold
                speeds.append(speed)
                if not (SPEED_MIN <= speed <= SPEED_MAX):
                    problems.append(
                        f"第 {index} 句语速 {speed:.2f} 字/秒，不在 {SPEED_MIN}–{SPEED_MAX}"
                    )
        else:
            if hold < CARD_HOLD_MIN:
                problems.append(f"第 {index} 句是{kind}卡，停留 {hold}s，短于 {CARD_HOLD_MIN}s")

        markers = MARKER_RE.findall(text)
        if len(markers) > 1:
            problems.append(f"第 {index} 句染了 {len(markers)} 处，一句最多染一处")
        for marker in markers:
            token = marker.strip("{}")
            if token not in COLOR_TOKENS:
                problems.append(f"第 {index} 句用了未知颜色「{token}」，只允许 {'/'.join(COLOR_TOKENS)}")

    if problems:
        report.add("字幕四条判据", False, "；".join(problems[:10]))
    else:
        mean = sum(speeds) / len(speeds) if speeds else 0.0
        report.add(
            "字幕四条判据",
            True,
            f"句长 ≤ {MAX_SUBTITLE_CHARS} 字、停留 {HOLD_MIN}–{HOLD_MAX}s、"
            f"语速 {SPEED_MIN}–{SPEED_MAX} 字/秒（均值 {mean:.2f}）、一句一色",
        )


def check_no_draw_ratio(data: dict, report: Report) -> None:
    """"不画"占全片约五分之一，太多太少都是问题。"""
    rows = data["rows"]
    if not rows:
        report.add("不画占比", False, "分镜表是空的")
        return
    no_draw = sum(1 for row in rows if row.get("画法") == "不画")
    ratio = no_draw / len(rows)
    ok = NO_DRAW_MIN <= ratio <= NO_DRAW_MAX
    detail = f"{no_draw}/{len(rows)} = {ratio:.1%}"
    if not ok:
        detail += f"，不在 {NO_DRAW_MIN:.0%}–{NO_DRAW_MAX:.0%}"
    report.add("不画占比", ok, detail)


def check_draw_styles(data: dict, report: Report) -> None:
    """画法列只能是六种之一或"不画"。"""
    problems = [
        f"第 {i} 镜画法「{row.get('画法')}」不在允许范围"
        for i, row in enumerate(data["rows"], start=1)
        if row.get("画法") not in DRAW_STYLES + ("不画",)
    ]
    if problems:
        report.add("画法取值", False, "；".join(problems[:6]))
    else:
        report.add("画法取值", True, "每镜画法都在六种之内或为不画")


def check_storyboard_three_questions(data: dict, report: Report) -> None:
    """每一镜都要过三问：屏上是什么、它在干什么、观众明白了什么。"""
    problems = []
    for index, row in enumerate(data["rows"], start=1):
        for column in ("屏上是什么", "它在干什么", "观众明白了什么"):
            if not row.get(column, "").strip():
                problems.append(f"第 {index} 镜缺「{column}」")
    if problems:
        report.add("分镜三问", False, "；".join(problems[:8]))
    else:
        report.add("分镜三问", True, "每镜三问都填了")


def check_sound_column(data: dict, report: Report) -> None:
    """声音列是登记表：取值必须在四个事件名之内，「不画」镜必须留空。

    为什么「不画」镜必须无声：提问、命名、结论那几镜不配图，
    留白本身就是信号——加一声事件音就把这个信号毁了。
    """
    problems: list[str] = []
    counted = 0
    for index, row in enumerate(data["rows"], start=1):
        name = (row.get("声音") or "").strip()
        style = (row.get("画法") or "").strip()
        if name in ("", "—"):
            if style != "不画":
                pass  # 不是不画镜，留空是允许的（声音是登记，不是打卡）
            continue
        if name not in SOUND_EVENTS:
            problems.append(f"第 {index} 镜的声音「{name}」不在登记表词汇内")
            continue
        if style == "不画":
            problems.append(f"第 {index} 镜是「不画」镜，不该有声音（现在写着「{name}」）")
            continue
        counted += 1

    if problems:
        report.add("声音登记表", False, "；".join(problems[:8]))
    else:
        report.add("声音登记表", True, f"取值都在四个事件名之内，登记了 {counted} 条")


def check_voice_alignment(project: Path, report: Report, cues: list[dict],
                          delivery: str | None = None) -> None:
    """交付时对照本版字幕和实际 WAV，防止旧清单或缺句混入成片。"""
    path = project / "out" / "voice" / "manifest.json"
    if delivery == "no-voice":
        report.findings.append(Finding("旁白对齐", None, "不适用（无人声档）"))
        return
    if not path.exists():
        if delivery == "voice":
            report.add("旁白对齐", False, "交付缺旁白清单；先跑 voice.py")
        else:
            report.findings.append(Finding("旁白对齐", None, "待生成（制作阶段）"))
        return

    expected = {i for i, cue in enumerate(cues)
                if cue.get("kind", "line") == "line" and strip_markers(cue["text"])}
    seen: set[int] = set()
    try:
        for line in json.loads(read_text(path))["lines"]:
            i = line["index"]
            if type(i) is not int or not 0 <= i < len(cues) or i in seen:
                raise ValueError(f"清单句号重复或越界：{i}")
            seen.add(i)
            cue = cues[i]
            if (line["text"] != strip_markers(cue["text"])
                    or abs(line["start"] - cue["t"]) > 0.001
                    or abs(line["hold"] - cue["hold"]) > 0.001):
                raise ValueError(f"字幕索引 {i} 的内容或时间已变；重新生成旁白")
            if line["file"] != f"{i:02d}.wav":
                raise ValueError(f"字幕索引 {i} 的音频文件名错误")
            with wave.open(str(path.parent / line["file"]), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
            if not (0 < duration <= cue["hold"] + 0.05
                    and abs(duration - line["duration"]) <= 0.05
                    and 4.0 <= line["speed"] <= 6.0):
                raise ValueError(f"字幕索引 {i} 的语音时长或语速不合格（{duration:.2f}s）")
        if expected - seen or not seen:
            raise ValueError(f"清单缺少正文录音，缺失索引 {sorted(expected - seen)}")
    except (ValueError, TypeError, KeyError, OSError, wave.Error, EOFError) as exc:
        report.add("旁白对齐", False, str(exc))
        return
    report.add("旁白对齐", True, f"{len(seen)} 条实际录音与当前字幕对齐")


def check_delivery(project: Path, duration: float, report: Report) -> None:
    """从交付文件本身读取规格，避免把工程配置当成导出结果。"""
    path = project / "out" / "final.mp4"
    try:
        result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json",
                                 str(path)], check=True, capture_output=True, text=True)
        streams = json.loads(result.stdout)["streams"]
        video = next(s for s in streams if s["codec_type"] == "video")
        audio = next(s for s in streams if s["codec_type"] == "audio")
        frames = int(video["nb_frames"])
        ok = (video["width"] == EXPECTED_WIDTH and video["height"] == EXPECTED_HEIGHT
              and video["pix_fmt"] == EXPECTED_PIX_FMT
              and Fraction(video["avg_frame_rate"]) == EXPECTED_FPS
              and frames == round(duration * EXPECTED_FPS)
              and abs(float(video["duration"]) - duration) <= 1 / EXPECTED_FPS
              and abs(float(audio["duration"]) - duration) <= 0.1)
        report.add("交付文件", ok, f"{frames} 帧，视频 {video['duration']}s，音轨 {audio['duration']}s")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration,
            ZeroDivisionError) as exc:
        report.add("交付文件", False, f"检查 {path} 的视频和音轨失败：{exc}")


def check_timeline(data: dict, report: Report) -> float:
    """场景必须首尾相接铺满 [0, DUR]，末段结束时间必须等于 DUR。"""
    scenes = data["scenes"]
    config = data["config"]
    if not scenes:
        report.add("场景铺满", False, "timeline.json 里没有场景")
        return 0.0

    problems: list[str] = []
    if abs(float(scenes[0]["t0"])) > 1e-6:
        problems.append(f"第一镜 t0 = {scenes[0]['t0']}，应为 0")
    for previous, current in zip(scenes, scenes[1:]):
        if abs(float(previous["t1"]) - float(current["t0"])) > 1e-6:
            problems.append(
                f"场景「{previous.get('name')}」结束于 {previous['t1']}，"
                f"下一镜开始于 {current['t0']}，中间断了"
            )
    duration = float(scenes[-1]["t1"])
    if "DUR" in config and abs(config["DUR"] - duration) > 1e-6:
        problems.append(f"CONFIG.DUR = {config['DUR']}，场景表结束于 {duration}")
    if problems:
        report.add("场景铺满", False, "；".join(problems[:8]))
    else:
        report.add("场景铺满", True, f"{len(scenes)} 段首尾相接，铺满 [0, {duration}]")

    # film.js 的 SCENES 必须与 timeline.json 一致
    code_scenes = data["scenes_js"]
    if len(code_scenes) != len(scenes):
        report.add("film.js ↔ 时间轴", False, f"SCENES {len(code_scenes)} 段，timeline.json {len(scenes)} 段")
    else:
        mismatch = [
            f"第 {i} 段" for i, (a, b) in enumerate(zip(code_scenes, scenes), start=1)
            if abs(float(a["t0"]) - float(b["t0"])) > 1e-6
            or abs(float(a["t1"]) - float(b["t1"])) > 1e-6
            or a.get("name") != b.get("name")
        ]
        if mismatch:
            report.add("film.js ↔ 时间轴", False, "；".join(mismatch[:8]))
        else:
            report.add("film.js ↔ 时间轴", True, "SCENES 与 timeline.json 一致")

    # 每个 fn 都要在 scenes.js 里真的存在
    source = data["scenes_js_source"]
    missing_fn = [
        scene.get("fn", "?")
        for scene in code_scenes
        if not re.search(r"function\s+" + re.escape(str(scene.get("fn", ""))) + r"\s*\(", source)
    ]
    if missing_fn:
        report.add("场景函数存在", False, "scenes.js 里找不到：" + "、".join(missing_fn))
    else:
        report.add("场景函数存在", True, f"{len(code_scenes)} 个 fn 都在 scenes.js 里")

    return duration


def check_cards_and_blank(data: dict, duration: float, report: Report) -> None:
    """片名卡位置、纯画面留白、字幕必须落在某个场景里。"""
    cues = data["cues"]
    scenes = data["scenes"]

    titles = [c for c in cues if c.get("kind") == "title"]
    if not titles:
        report.add("片名卡位置", False, "没有 kind=title 的片名卡")
    elif len(titles) > 1:
        report.add("片名卡位置", False, f"有 {len(titles)} 个片名卡，只应有一个")
    else:
        title = titles[0]
        start = float(title["t"])
        ratio = start / duration if duration else 0.0
        ok = TITLE_CARD_MIN <= ratio <= TITLE_CARD_MAX and start > 1.0
        detail = f"起点 {start}s（片长的 {ratio:.1%}），区间 {TITLE_CARD_MIN:.0%}–{TITLE_CARD_MAX:.0%}"
        if start <= 1.0:
            detail += "；出现在第 1 秒，太早"
        report.add("片名卡位置", ok, detail)

    closings = [c for c in cues if c.get("kind") == "closing"]
    if closings:
        last = closings[-1]
        end = float(last["t"]) + float(last["hold"])
        ok = abs(end - duration) < 1e-6 and last is cues[-1]
        detail = f"结尾卡结束于 {end}s"
        if not ok:
            detail += f"；应与片长 {duration}s 对齐且是最后一条"
        report.add("结尾卡", ok, detail)
    else:
        report.add("结尾卡", True, "没有单独的结尾卡（不是硬要求）")

    # 纯画面：至少一段 ≥ 2 秒没有字幕
    spans = sorted(
        (float(c["t"]), float(c["t"]) + float(c["hold"])) for c in cues
    )
    gaps: list[float] = []
    cursor = 0.0
    for start, end in spans:
        if start - cursor > 0:
            gaps.append(start - cursor)
        cursor = max(cursor, end)
    if duration - cursor > 0:
        gaps.append(duration - cursor)

    long_gaps = [g for g in gaps if g >= MIN_BLANK_SECONDS]
    required = max(1, -(-duration // BLANK_EVERY_SECONDS))
    ok = len(long_gaps) >= required
    detail = f"{len(long_gaps)} 段 ≥ {MIN_BLANK_SECONDS}s 的纯画面（片长 {duration}s 需 {required} 段）"
    report.add("纯画面留白", ok, detail)

    # 每条字幕必须完整落在某个场景区间内
    outside = []
    for index, cue in enumerate(cues, start=1):
        start = float(cue["t"])
        end = start + float(cue["hold"])
        inside = any(
            float(s["t0"]) - 1e-6 <= start and end <= float(s["t1"]) + 1e-6 for s in scenes
        )
        if not inside:
            outside.append(f"第 {index} 句")
    if outside:
        report.add("字幕落在场景内", False, "、".join(outside[:8]) + " 没有被任何场景完整包含")
    else:
        report.add("字幕落在场景内", True, "每条字幕都完整落在某个场景里")


def check_facts(project: Path, data: dict, report: Report) -> None:
    """事实表双向核对：正查防编造，反查防遗漏。"""
    path = project / "plan" / "facts.csv"
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            facts = list(csv.DictReader(handle))
    except OSError as exc:
        report.add("事实表双向核对", False, f"读不出来：{exc}")
        return

    if not facts:
        report.add("事实表双向核对", False, "事实表是空的")
        return

    on_screen = []
    for cue in data["cues"]:
        on_screen.append(strip_markers(cue.get("text", "")))
        if cue.get("note"):
            on_screen.append(strip_markers(cue["note"]))
    blob = " ".join(on_screen)

    problems: list[str] = []
    shown_values = set()
    for row in facts:
        value = (row.get("上屏的值") or "").strip()
        # 「上屏？」列允许写成 "是" 或 "，是"——CSV 里手写全角逗号很容易带进来。
        flag = (row.get("上屏？") or "").strip().strip("，,、 ").strip()
        if flag != "是":
            continue
        shown_values.add(value)
        if value and value not in blob:
            problems.append(f"事实「{row.get('事实')}」的值 {value} 没有上屏")
        if not (row.get("出处") or "").strip():
            problems.append(f"事实「{row.get('事实')}」没有出处")

    screen_numbers = set(NUMBER_RE.findall(blob))
    for number in sorted(screen_numbers):
        if number not in shown_values:
            problems.append(f"屏上的数字 {number} 在事实表里找不到对应的上屏事实")

    if problems:
        report.add("事实表双向核对", False, "；".join(problems[:8]))
    else:
        report.add(
            "事实表双向核对",
            True,
            f"{len(facts)} 条事实，{len(shown_values)} 条上屏，屏上数字 {sorted(screen_numbers)} 都有出处",
        )


def check_purity(data: dict, report: Report) -> None:
    """render(t) 里不许有不确定性来源——这是逐帧渲染的地基。"""
    problems: list[str] = []
    for name, source in (("film.js", data["film_js"]), ("scenes.js", data["scenes_js_source"])):
        stripped = strip_comments(source)
        for token in NONDETERMINISM:
            if token in stripped:
                problems.append(f"{name} 里出现了 {token}")
    if problems:
        report.add("纯函数（无随机源）", False, "；".join(problems))
    else:
        report.add("纯函数（无随机源）", True, "剥注释后没有 Math.random / Date.now / performance.now")


def check_spec(data: dict, report: Report) -> None:
    """画幅与帧率必须与成片规格一致。"""
    config = data["config"]
    problems = []
    if config.get("W") != EXPECTED_WIDTH or config.get("H") != EXPECTED_HEIGHT:
        problems.append(f"画幅 {config.get('W')}×{config.get('H')}，应为 {EXPECTED_WIDTH}×{EXPECTED_HEIGHT}")
    if config.get("FPS") != EXPECTED_FPS:
        problems.append(f"帧率 {config.get('FPS')}，应为 {EXPECTED_FPS}")
    if problems:
        report.add("画幅与帧率", False, "；".join(problems))
    else:
        report.add("画幅与帧率", True, f"{EXPECTED_WIDTH}×{EXPECTED_HEIGHT} @ {EXPECTED_FPS}fps")


def check_assets(project: Path, report: Report) -> None:
    """素材必须由代码生成：工程里不该出现下载来的图片、音频、视频。"""
    found: list[str] = []
    for path in project.rglob("*"):
        if not path.is_file():
            continue
        if "out" in path.relative_to(project).parts:
            continue
        if path.parent == project / "plan" / "voice" and path.suffix == ".wav" and path.stem.isdigit():
            continue
        if path.suffix.lower() in MEDIA_SUFFIXES:
            found.append(str(path.relative_to(project)))
    if found:
        report.add("素材来源", False, "工程里有非代码生成的素材：" + "、".join(sorted(found)[:6]))
    else:
        report.add("素材来源", True, "没有外来图片/音频/视频素材")


def run(project: Path, delivery: str | None = None) -> Report:
    report = Report()
    if not project.is_dir():
        report.add("工程目录", False, f"{project} 不存在")
        return report
    if not check_structure(project, report):
        return report

    data = load_inputs(project, report)
    if data is None:
        return report

    check_storyboard_matches_cues(data, report)
    check_subtitle_rules(data, report)
    check_no_draw_ratio(data, report)
    check_draw_styles(data, report)
    check_storyboard_three_questions(data, report)
    check_sound_column(data, report)
    check_voice_alignment(project, report, data["cues"], delivery)
    duration = check_timeline(data, report)
    check_cards_and_blank(data, duration, report)
    check_facts(project, data, report)
    check_purity(data, report)
    check_spec(data, report)
    check_assets(project, report)
    if delivery:
        check_delivery(project, duration, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="校验 Vibe 知识动画工程：施工图 ↔ 渲染代码是否对得上，指标是否达标。"
    )
    parser.add_argument("project", help="工程目录（含 plan/ 与 film/）")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出（默认行为，保留兼容）")
    parser.add_argument("--delivery", choices=["voice", "no-voice"], help="核对最终成片与声音档位")
    args = parser.parse_args()

    project = Path(args.project).expanduser()
    report = run(project, args.delivery)

    payload = {
        "project": str(project),
        "ok": report.ok,
        "checks": [
            {"check": f.check, "ok": f.ok, "detail": f.detail} for f in report.findings
        ],
        "failed": len(report.failed),
        "total": len(report.findings),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    for finding in report.findings:
        mark = "·" if finding.ok is None else ("✓" if finding.ok else "✗")
        line = f"{mark} {finding.check}"
        if finding.detail:
            line += f"：{finding.detail}"
        print(line, file=sys.stderr)

    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
