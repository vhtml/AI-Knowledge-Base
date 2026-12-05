#!/usr/bin/env python3
"""把字幕稿变成旁白音轨，并卡住两件会毁掉成片的事。

这个脚本解决什么问题：旁白档里，字幕稿同时是配音稿。
一旦语音比字幕停留长，字幕还没念完画面就走了；一旦语速太慢，
观众听到的节奏就跟画面脱节——这两条都是**静默**的质量事故，
渲完片子才发现就晚了。所以这里把"装得进"和"念得对"当成硬门禁：
不合格就报错退出，不截断语音、不偷偷变速。

它只读 `plan/subtitles.json`，只写 `out/voice/`，不改工程源文件。
纯标准库；外部依赖只有系统 ffmpeg / ffprobe，以及可选的 TTS 后端。

用法：
    python3 scripts/voice.py <工程目录>                       # 用系统 TTS 生成旁白
    python3 scripts/voice.py <工程目录> --tts file            # 用 plan/voice/ 里的真人录音
    python3 scripts/voice.py <工程目录> --tts api             # 用 OpenAI 兼容端点
    python3 scripts/voice.py <工程目录> --measure-only        # 只测量已有音频，不生成
    python3 scripts/voice.py <工程目录> --list                # 只列要念的句子

退出码 0 表示全部通过，1 表示有检查项失败。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# 染色标记：字幕里的 {金色} 是给渲染器看的，送进 TTS 会念出"金色"。
COLOR_PATTERN = re.compile(r"\{[^{}]*\}")
# 数字与拉丁字母按半个字算——语速口径要跟人的感知一致。
ALNUM_PATTERN = re.compile(r"[0-9A-Za-z]")
# 中文标点不计入字数：逗号不占朗读时间，算进去会把语速算低。
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
PUNCT_PATTERN = re.compile(r"[\u3000-\u303f\uff01-\uff65]")

# 旁白档的朗读口径：语速落在 4–6 字/秒。这条来自教程 01-片型解剖「中文正常朗读大约 4–6 字/秒」。
MIN_SPEED = 4.0
MAX_SPEED = 6.0
# 语音时长允许的余量：ffprobe 量出来的时长有毫秒级误差，留一点。
FIT_TOLERANCE = 0.05
# 自动变速的允许区间。超出会改变语速口径，越界即报错。
MIN_TEMPO = 0.85
MAX_TEMPO = 1.2
# 自动变速的目标语速：取区间中点。
TARGET_SPEED = 5.0
# 系统 TTS 的默认语速。say 默认 175 念出来只有 3.7 字/秒（区间下沿之外），
# 200 落在 5.0 字/秒左右——正好是中文朗读的自然速度。
DEFAULT_SAY_RATE = 200


@dataclass
class Line:
    """一条要被念出来的字幕。"""

    index: int
    kind: str
    text: str
    start: float
    hold: float
    chars: float = 0.0
    duration: float = 0.0
    speed: float = 0.0
    tempo: float = 1.0
    path: Path | None = None

    @property
    def plain(self) -> str:
        """去掉染色标记之后的纯文本——这是真正要念出来的东西。"""
        return COLOR_PATTERN.sub("", self.text).strip()


@dataclass
class Report:
    """一次旁白生成的结论。"""

    name: str
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def log(message: str) -> None:
    print(message, file=sys.stderr)


def count_chars(text: str) -> float:
    """字数：中文一字算一个，数字与拉丁字母算半个，标点不算。

    为什么要这么算：语速口径说的是"观众扫过几个字"，
    一串 "1920×1080" 念出来比一个字长，但读起来一眼就过；
    而一个逗号根本占不了朗读时间，算进去只会把语速算低。
    """
    plain = COLOR_PATTERN.sub("", text)
    plain = PUNCT_PATTERN.sub("", plain)
    alnum = len(ALNUM_PATTERN.findall(plain))
    cjk = len(CJK_PATTERN.findall(plain))
    return cjk + alnum * 0.5


def read_cues(plan_dir: Path) -> list[Line]:
    """读字幕稿，只取要念的那几条（默认只念正文行）。"""
    path = plan_dir / "subtitles.json"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    lines: list[Line] = []
    for index, cue in enumerate(data.get("cues", [])):
        kind = str(cue.get("kind", "line"))
        text = str(cue.get("text", ""))
        lines.append(
            Line(
                index=index,
                kind=kind,
                text=text,
                start=float(cue.get("t", 0.0)),
                hold=float(cue.get("hold", 0.0)),
            )
        )
    return lines


def speakable(lines: list[Line], include_title: bool) -> list[Line]:
    """挑出要念的句子。

    片名卡与结尾卡不念：观众在读标题，不是在听标题。
    """
    if include_title:
        return [line for line in lines if line.plain]
    return [line for line in lines if line.kind == "line" and line.plain]


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def have_ffprobe() -> bool:
    return shutil.which("ffprobe") is not None


def probe_duration(path: Path) -> float:
    """量音频时长（秒）。用 ffprobe 而不是自己解 WAV——格式不只 WAV。"""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())


def to_wav(src: Path, dst: Path) -> None:
    """统一成 44.1kHz 单声道 wav——混音滤镜链要求输入格式一致。"""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(src),
            "-ac", "1", "-ar", "44100",
            str(dst),
        ],
        check=True,
        capture_output=True,
    )


def synth_say(text: str, dst: Path, voice: str, rate: int) -> None:
    """系统 TTS：macOS 自带 `say`，离线、可复现、零依赖。

    其它平台没有 say，调用会失败——报错时说清怎么换后端。
    """
    if not shutil.which("say"):
        raise RuntimeError(
            "本机没有 say 命令，系统 TTS 不可用；"
            "改用 --tts file（放 plan/voice/）或 --tts api（OpenAI 兼容端点）"
        )
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "line.aiff"
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate), "-o", str(raw), text],
            check=True,
            capture_output=True,
        )
        to_wav(raw, dst)


def synth_api(text: str, dst: Path) -> None:
    """在线 TTS：OpenAI 兼容端点的 /audio/speech。

    端点支不支持这条路**未验证**——所以失败时报清楚，不静默降级。
    """
    import urllib.error
    import urllib.request

    base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
    key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")
    if not base or not key:
        raise RuntimeError(
            "缺少 LLM_BASE_URL / LLM_API_KEY 环境变量；"
            "或者改用 --tts say / --tts file"
        )

    url = f"{base}/audio/speech"
    payload = json.dumps(
        {"model": model, "input": text, "voice": os.environ.get("TTS_VOICE", "alloy")}
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
    )
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "speech.mp3"
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw.write_bytes(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"端点 {url} 返回 {error.code}：可能不支持 /audio/speech；"
                "改用 --tts say 或 --tts file"
            ) from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"连不上端点 {url}：{error.reason}") from error
        to_wav(raw, dst)


def apply_tempo(src: Path, dst: Path, tempo: float) -> None:
    """变速。atempo 只改语速不改音高，是"念快一点/慢一点"的正解。"""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(src),
            "-filter:a", f"atempo={tempo:.4f}",
            "-ac", "1", "-ar", "44100",
            str(dst),
        ],
        check=True,
        capture_output=True,
    )


def build_line_voice(
    line: Line,
    out_dir: Path,
    backend: str,
    voice: str,
    rate: int,
    report: Report,
) -> None:
    """给一条字幕生成（或读取）语音，并记录时长、字数、语速。"""
    dst = out_dir / f"{line.index:02d}.wav"
    line.chars = count_chars(line.text)

    if backend == "file":
        src = out_dir.parent.parent / "plan" / "voice" / f"{line.index:02d}.wav"
        if not src.exists():
            src = out_dir.parent.parent / "plan" / "voice" / f"{line.index}.wav"
        if not src.exists():
            report.problems.append(
                f"第 {line.index} 句缺真人录音：期望 plan/voice/{line.index:02d}.wav"
            )
            return
        if src != dst:
            to_wav(src, dst)
    elif backend == "say":
        try:
            synth_say(line.plain, dst, voice, rate)
        except (subprocess.CalledProcessError, RuntimeError) as error:
            report.problems.append(f"第 {line.index} 句合成失败：{error}")
            return
    elif backend == "api":
        try:
            synth_api(line.plain, dst)
        except RuntimeError as error:
            report.problems.append(f"第 {line.index} 句合成失败：{error}")
            return
    else:
        report.problems.append(f"未知的 TTS 后端：{backend}")
        return

    line.path = dst
    line.duration = probe_duration(dst)
    line.speed = line.chars / line.duration if line.duration > 0 else 0.0


def fix_tempo(line: Line, report: Report) -> None:
    """语速不对时，在允许区间内自动变速一次。

    变速之后必须重新过门禁——变速本身可能把语速推出区间，
    也可能让语音更长、装不进停留。所以这里只做一次尝试，
    不行就报错让人改字幕。
    """
    if MIN_SPEED <= line.speed <= MAX_SPEED:
        return

    # 念得太慢（speed < 目标）就加速，atempo > 1 是变快。
    tempo = TARGET_SPEED / line.speed if line.speed > 0 else 1.0
    if not (MIN_TEMPO <= tempo <= MAX_TEMPO):
        report.problems.append(
            f"第 {line.index} 句语速 {line.speed:.1f} 字/秒，超出朗读区间 "
            f"{MIN_SPEED:.0f}–{MAX_SPEED:.0f}；自动变速需要 {tempo:.2f} 倍，"
            f"超出允许的 {MIN_TEMPO}–{MAX_TEMPO}，请改字幕"
        )
        return

    assert line.path is not None
    temp = line.path.with_suffix(".tempo.wav")
    apply_tempo(line.path, temp, tempo)
    temp.replace(line.path)

    line.duration = probe_duration(line.path)
    line.speed = line.chars / line.duration if line.duration > 0 else 0.0
    line.tempo = tempo

    if not (MIN_SPEED <= line.speed <= MAX_SPEED):
        report.problems.append(
            f"第 {line.index} 句变速 {tempo:.2f} 倍后语速仍为 {line.speed:.1f} 字/秒，"
            f"不在 {MIN_SPEED:.0f}–{MAX_SPEED:.0f} 区间，请改字幕"
        )


def check_fit(line: Line, report: Report) -> None:
    """语音必须装得进该句的停留。

    这是最要紧的一道门禁：装不进就意味着观众还没听完，画面已经走了。
    宁可报错让人改字幕，也不要截断语音——半句话比不同步更糟。
    """
    limit = line.hold + FIT_TOLERANCE
    if line.duration > limit:
        report.problems.append(
            f"第 {line.index} 句语音 {line.duration:.2f}s，装不进 {line.hold:.2f}s 停留"
            f"（超 {line.duration - limit:.2f}s）；请缩短这句或延长停留"
        )


def write_manifest(lines: list[Line], out_dir: Path) -> Path:
    """写清单：混音与检查器都读它，避免各读各的。"""
    manifest = out_dir / "manifest.json"
    payload = {
        "lines": [
            {
                "index": line.index,
                "kind": line.kind,
                "text": line.plain,
                "start": round(line.start, 3),
                "hold": round(line.hold, 3),
                "duration": round(line.duration, 3),
                "chars": round(line.chars, 2),
                "speed": round(line.speed, 2),
                "tempo": round(line.tempo, 4),
                "file": f"{line.index:02d}.wav",
            }
            for line in lines
            if line.path is not None
        ]
    }
    manifest.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="把字幕稿变成旁白音轨，并卡住时长与语速。")
    parser.add_argument("project", help="工程目录（含 plan/）")
    parser.add_argument("--tts", choices=["say", "file", "api"], default="say",
                        help="语音来源：say=系统 TTS（默认），file=真人录音，api=OpenAI 兼容端点")
    parser.add_argument("--voice", default="Tingting", help="系统 TTS 的声线名（默认 Tingting）")
    parser.add_argument("--rate", type=int, default=DEFAULT_SAY_RATE,
                        help=f"系统 TTS 的语速（默认 {DEFAULT_SAY_RATE}，落在 4–6 字/秒）")
    parser.add_argument("--include-title", action="store_true",
                        help="连片名卡与结尾卡也念（默认不念）")
    parser.add_argument("--measure-only", action="store_true",
                        help="只测量已有音频，不生成")
    parser.add_argument("--list", action="store_true", help="只列要念的句子，不生成")
    parser.add_argument("--out", default=None, help="输出目录（默认 <工程目录>/out/voice）")
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    plan_dir = project / "plan"
    if not plan_dir.is_dir():
        log(f"✗ {plan_dir} 不存在，不是一个工程目录")
        return 1

    out_dir = Path(args.out).expanduser() if args.out else project / "out" / "voice"

    try:
        all_lines = read_cues(plan_dir)
    except (FileNotFoundError, json.JSONDecodeError) as error:
        log(f"✗ 读字幕稿失败：{error}")
        return 1

    lines = speakable(all_lines, args.include_title)

    if args.list:
        for line in lines:
            mark = "会念" if line.kind == "line" else "会念（含片名卡）"
            print(f"{line.index:02d} [{line.kind}] {mark} {line.plain}")
        return 0

    if not have_ffmpeg() or not have_ffprobe():
        log("✗ 缺 ffmpeg / ffprobe，量不了时长也混不了音")
        return 1

    report = Report("旁白")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.measure_only:
        for line in lines:
            dst = out_dir / f"{line.index:02d}.wav"
            if not dst.exists():
                report.problems.append(f"第 {line.index} 句没有可测量的音频：{dst}")
                continue
            line.path = dst
            line.chars = count_chars(line.text)
            line.duration = probe_duration(dst)
            line.speed = line.chars / line.duration if line.duration > 0 else 0.0
            # 测量的意义就是复查门禁——改完字幕要能一眼看出装不装得下。
            if not (MIN_SPEED <= line.speed <= MAX_SPEED):
                report.problems.append(
                    f"第 {line.index} 句语速 {line.speed:.1f} 字/秒，"
                    f"不在朗读区间 {MIN_SPEED:.0f}–{MAX_SPEED:.0f}"
                )
            check_fit(line, report)
    else:
        for line in lines:
            build_line_voice(line, out_dir, args.tts, args.voice, args.rate, report)
            if line.path is None:
                continue
            fix_tempo(line, report)
            check_fit(line, report)

    manifest = write_manifest(lines, out_dir)

    print("旁白音轨")
    for line in lines:
        if line.path is None:
            print(f"  ✗ 第 {line.index} 句：{line.plain}")
            continue
        print(
            f"  · 第 {line.index} 句：{line.duration:.2f}s / {line.chars:.0f} 字 "
            f"= {line.speed:.1f} 字/秒（停留 {line.hold:.1f}s）"
        )
    print(f"  清单：{manifest}")

    if report.problems:
        print(f"\n旁白未通过：{len(report.problems)} 个问题")
        for problem in report.problems:
            print(f"      - {problem}")
        return 1

    print(f"\n旁白通过：{len(lines)} 句")
    return 0


if __name__ == "__main__":
    sys.exit(main())
