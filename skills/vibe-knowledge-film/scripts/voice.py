#!/usr/bin/env python3
"""把字幕稿变成旁白音轨，并卡住两件会毁掉成片的事。

这个脚本解决什么问题：旁白档里，字幕稿同时是配音稿。
一旦语音比字幕停留长，字幕还没念完画面就走了；一旦语速太慢，
观众听到的节奏就跟画面脱节——这两条都是**静默**的质量事故，
渲完片子才发现就晚了。所以这里把"装得进"和"念得对"当成硬门禁：
不合格就报错退出，不截断语音、不偷偷变速。

它只读 `plan/subtitles.json`，只写 `out/voice/`，不改工程源文件。
纯标准库；外部依赖只有系统 ffmpeg / ffprobe，以及可选的 TTS 后端。

后端按「好听程度」排成一条阶梯，默认用第一个：

    minimax  温润男声，走 mcode-tools 连接器调 MiniMax 账号；自然度最好，要联网
    edge     edge-tts 神经声线，免费无配额，要联网
    say      macOS 系统声线，真离线、真可复现，但只有 Tingting 一个正常中文声
    file     真人录音放 plan/voice/，最像人，什么都不用装
    api      OpenAI 兼容端点的 /audio/speech，能不能用取决于那个端点

用法：
    python3 scripts/voice.py <工程目录>                       # 默认 MiniMax 温润男声
    python3 scripts/voice.py <工程目录> --tts edge            # edge-tts 神经声线
    python3 scripts/voice.py <工程目录> --tts say             # 系统声线（离线兜底）
    python3 scripts/voice.py <工程目录> --tts file            # 用 plan/voice/ 里的真人录音
    python3 scripts/voice.py <工程目录> --tts api             # 用 OpenAI 兼容端点
    python3 scripts/voice.py <工程目录> --list-voices         # 列 MiniMax 的中文声线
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
# 自动变速的目标语速：取「刚好进区间」的位置，不是区间中点。
# 从 6.1 拉到 5.0 要缩 18%，观众听得出来；拉到 5.6 只缩 8%。
# 往回同理：4.0 以下拉到 4.2 就够，不必拽到中点。
TARGET_SPEED_FAST = 5.6
TARGET_SPEED_SLOW = 4.4
# 系统 TTS 的默认语速。say 默认 175 念出来只有 3.7 字/秒（区间下沿之外），
# 200 落在 5.0 字/秒左右——正好是中文朗读的自然速度。
DEFAULT_SAY_RATE = 200
# 系统声线名。macOS 上 zh_CN 只有 Tingting 一个正常声，其余全是 novelty 角色声。
DEFAULT_SAY_VOICE = "Tingting"
# MiniMax 的默认声线。温润男声是筛出来的——科普旁白要清楚、不端着，
# 甜美女声与播报腔都不适合讲推导。
DEFAULT_MINIMAX_VOICE = "Chinese (Mandarin)_Gentleman"
# edge-tts 的默认声线与调速。它默认念得偏慢（3.5–4.0 字/秒），+10% 才进朗读区间。
DEFAULT_EDGE_VOICE = "zh-CN-XiaoxiaoNeural"
DEFAULT_EDGE_RATE = "+10%"
# MiniMax 的语速倍率。1.0 是它自己的默认，实测落在朗读区间下沿（4.0–4.9 字/秒），
# 慢到装不进 3 秒的停留；1.2 把它拉到 4.5–6.0，正好卡在区间里。
DEFAULT_MINIMAX_SPEED = 1.2
# 各后端默认声线。--voice 不给时按后端取这里的值。
DEFAULT_VOICES = {
    "say": DEFAULT_SAY_VOICE,
    "edge": DEFAULT_EDGE_VOICE,
    "minimax": DEFAULT_MINIMAX_VOICE,
}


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


@dataclass
class TTSConfig:
    """一次旁白生成用到的后端配置。

    语速参数必须按后端分开：say 收数字（字/分钟），edge 收百分比字符串，
    MiniMax 收倍率。硬塞进同一个 --rate 里必然串味——上次就串过一次。
    """

    backend: str
    voice: str
    say_rate: int = DEFAULT_SAY_RATE
    edge_rate: str = DEFAULT_EDGE_RATE
    speed: float = DEFAULT_MINIMAX_SPEED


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
            "改用 --tts edge / --tts minimax，或 --tts file（放 plan/voice/）"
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
            "或者改用 --tts minimax / --tts edge / --tts say"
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
                "改用 --tts minimax / --tts edge / --tts say"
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


def synth_edge(text: str, dst: Path, voice: str, rate: str) -> None:
    """edge-tts：微软的神经 TTS，免费、无需 key，中文自然度远好于系统声线。

    依赖 `edge-tts` 包；它默认念得偏慢，所以要显式给 rate。
    """
    if shutil.which("edge-tts") is None:
        raise RuntimeError(
            "没有 edge-tts 命令；装它：pip install edge-tts"
            "（或者改用 --tts minimax / --tts say）"
        )
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "line.mp3"
        result = subprocess.run(
            ["edge-tts", "--voice", voice, "--rate", rate,
             "--text", text, "--write-media", str(raw)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or "").strip().splitlines()
            raise RuntimeError(f"edge-tts 失败：{detail[-1] if detail else result.returncode}")
        to_wav(raw, dst)


def _mcode_call(tool: str, args: dict) -> dict:
    """调 mcode-tools 的连接器工具，拿 JSON 回来。

    为什么走 CLI 而不是直接调 API：MiniMax 的语音合成在用户的
    MiniMax Code 账号里，connector 已经有授权，不需要另配 key。
    """
    if shutil.which("mcode-tools") is None:
        raise RuntimeError(
            "没有 mcode-tools 命令（MiniMax 后端走它）；"
            "改用 --tts say / --tts edge"
        )
    result = subprocess.run(
        ["mcode-tools", "connector", "call", tool, "--args", json.dumps(args, ensure_ascii=False)],
        capture_output=True,
        text=True,
    )
    # stderr 里有 CLI 的告警行，只从 stdout 取 JSON。
    start = result.stdout.find("{")
    if result.returncode != 0 or start < 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        raise RuntimeError(f"mcode-tools 调用失败：{detail[-1] if detail else '未知错误'}")
    payload = json.loads(result.stdout[start:])
    if payload.get("code") not in (0, None):
        raise RuntimeError(f"{tool} 返回错误：{payload.get('message')}")
    return payload


def minimax_voice_list() -> list[tuple[str, str]]:
    """列 MiniMax 的可用声线（voice_id, 声线名），用于挑声音。

    voice_id 是英文标识（Chinese (Mandarin)_Gentleman），voice_name 是中文名（温润男声）。
    """
    payload = _mcode_call("connector__matrix__get_voice_list", {})
    return [
        (item.get("voice_id", ""), item.get("voice_name", ""))
        for item in payload.get("available_voices", [])
    ]


def mandarin_voices() -> list[tuple[str, str]]:
    """普通话声线。

    只取 voice_id 里带 "Chinese" 的那一族（26 条）：它们是配好的普通话角色声，
    名字起得直白（温润男声、沉稳高管…），好挑。
    声线表里另外那几十条是 `male-qn-*` / `female-*` 这类更早的编号音色，
    名字看不出是什么声音，不适合当默认值摆在这里。
    """
    return [
        (voice_id, name)
        for voice_id, name in minimax_voice_list()
        if "chinese" in voice_id.lower()
    ]


def synth_minimax_batch(
    items: list[tuple[int, str]],
    out_dir: Path,
    voice_id: str,
    speed: float,
) -> tuple[dict[int, Path], list[str]]:
    """MiniMax 批量合成：一次调用合成多句，再逐个取回音频。

    返回 (index → 本地 wav 路径, 失败说明)。失败的那几句不在结果里。
    """
    produced: dict[int, Path] = {}
    failures: list[str] = []

    # 接口一次最多 10 条，所以分批。
    for start in range(0, len(items), 10):
        chunk = items[start : start + 10]
        requests = [
            {
                "text": text,
                "voice_id": voice_id,
                "output_file": f"{index:02d}.wav",
            }
            for index, text in chunk
        ]
        if speed != 1.0:
            for request in requests:
                request["speed"] = speed
        payload = _mcode_call(
            "connector__matrix__batch_text_to_audio", {"requests": requests}
        )

        for item in payload.get("failed_items", []):
            position = int(item.get("index", -1))
            # index 是批内位置，映射回全局行号。
            row = chunk[position][0] if 0 <= position < len(chunk) else "?"
            failures.append(
                f"第 {row} 句合成失败：{item.get('error_msg', '未知错误')}"
            )

        # file_name 是**最终**文件名，服务端会改扩展名（我们传 .wav，它回 .mp3），
        # 而且重名时会追加 " (N)" 后缀（同名文件在账号盘里存在过就会加）。
        # 所以只取开头的数字编号来认行，不认全名。
        by_index: dict[str, str] = {}
        for item in payload.get("success_items", []):
            stem = Path(item.get("file_name", "")).stem
            match = re.match(r"^(\d+)", stem)
            if match:
                by_index[match.group(1)] = item.get("node_id", "")
        for index, _text in chunk:
            node = by_index.get(f"{index:02d}")
            if not node:
                failures.append(f"第 {index} 句没有拿到音频")
                continue
            url = _asset_url(node)
            if not url:
                failures.append(f"第 {index} 句取下载地址失败")
                continue
            raw = out_dir / f"{index:02d}.raw"
            if not _download(url, raw):
                failures.append(f"第 {index} 句下载音频失败")
                continue
            wav = out_dir / f"{index:02d}.wav"
            to_wav(raw, wav)
            raw.unlink(missing_ok=True)
            produced[index] = wav

    return produced, failures


def _asset_url(node_id: str) -> str:
    """取一个生成物的临时下载地址。"""
    if shutil.which("mcode-tools") is None:
        return ""
    result = subprocess.run(
        ["mcode-tools", "get_asset_url", node_id],
        capture_output=True,
        text=True,
    )
    start = result.stdout.find("{")
    if result.returncode != 0 or start < 0:
        return ""
    return json.loads(result.stdout[start:]).get("download_url", "")


def _download(url: str, dst: Path) -> bool:
    """下载音频。失败返回 False，不抛——单句失败不该中断整批。"""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            dst.write_bytes(response.read())
    except (urllib.error.URLError, OSError):
        return False
    return True


def resolve_voice(backend: str, requested: str | None) -> str:
    """--voice 不给时，按后端取默认声线。

    不同后端的声线名完全不通用（"Tingting" / "zh-CN-XiaoxiaoNeural" /
    "Chinese (Mandarin)_Gentleman"），所以默认值必须跟着后端走。
    """
    if requested:
        return requested
    return DEFAULT_VOICES.get(backend, "")


def build_line_voice(
    line: Line,
    out_dir: Path,
    config: TTSConfig,
    report: Report,
) -> None:
    """给一条字幕生成（或读取）语音，并记录时长、字数、语速。

    minimax 走的是批量路径，不经过这里——它一次合成全部句子。
    """
    dst = out_dir / f"{line.index:02d}.wav"
    line.chars = count_chars(line.text)

    if config.backend == "file":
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
    elif config.backend == "say":
        try:
            synth_say(line.plain, dst, config.voice, config.say_rate)
        except (subprocess.CalledProcessError, RuntimeError) as error:
            report.problems.append(f"第 {line.index} 句合成失败：{error}")
            return
    elif config.backend == "edge":
        try:
            synth_edge(line.plain, dst, config.voice, config.edge_rate)
        except (subprocess.CalledProcessError, RuntimeError) as error:
            report.problems.append(f"第 {line.index} 句合成失败：{error}")
            return
    elif config.backend == "api":
        try:
            synth_api(line.plain, dst)
        except RuntimeError as error:
            report.problems.append(f"第 {line.index} 句合成失败：{error}")
            return
    else:
        report.problems.append(f"未知的 TTS 后端：{config.backend}")
        return

    line.path = dst
    line.duration = probe_duration(dst)
    line.speed = line.chars / line.duration if line.duration > 0 else 0.0


def build_minimax_voice(
    lines: list[Line],
    out_dir: Path,
    config: TTSConfig,
    report: Report,
) -> None:
    """MiniMax 批量合成整片旁白，再逐句过门禁。

    批量而不是逐句：接口一次最多 10 条，一句一次调用会把网络往返
    变成主要耗时；而且整批用同一个 voice_id、同一份参数，语速才一致——
    逐句调用时批次边界容易出现语速跳变。
    """
    items = [(line.index, line.plain) for line in lines]
    try:
        produced, failures = synth_minimax_batch(
            items, out_dir, config.voice, config.speed
        )
    except RuntimeError as error:
        report.problems.append(f"MiniMax 合成失败：{error}")
        return

    report.problems.extend(failures)

    if not produced:
        # 一条都没成，多半是声线名不对——把中文声线列出来，省得猜。
        try:
            names = "、".join(name for _voice_id, name in mandarin_voices())
        except RuntimeError:
            names = "（取不到声线表）"
        report.problems.append(
            f"声线「{config.voice}」一条也没合成出来；可用中文声线：{names}"
        )
        return

    for line in lines:
        path = produced.get(line.index)
        if path is None:
            continue
        line.path = path
        line.chars = count_chars(line.text)
        line.duration = probe_duration(path)
        line.speed = line.chars / line.duration if line.duration > 0 else 0.0
        fix_tempo(line, report)
        check_fit(line, report)


def fix_tempo(line: Line, report: Report) -> None:
    """语速不对时，在允许区间内自动变速一次。

    变速之后必须重新过门禁——变速本身可能把语速推出区间，
    也可能让语音更长、装不进停留。所以这里只做一次尝试，
    不行就报错让人改字幕。
    """
    if MIN_SPEED <= line.speed <= MAX_SPEED:
        return

    # 念得太慢（speed < 目标）就加速，atempo > 1 是变快。
    target = TARGET_SPEED_FAST if line.speed > MAX_SPEED else TARGET_SPEED_SLOW
    tempo = target / line.speed if line.speed > 0 else 1.0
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
            f"（超 {line.duration - limit:.2f}s）；"
            f"把停留加到 {line.duration + 0.2:.1f}s 以上，或把这句话改短"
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
    parser.add_argument("--tts", choices=["minimax", "edge", "say", "file", "api"],
                        default="minimax",
                        help="语音来源：minimax=MiniMax 温润男声（默认），edge=edge-tts 神经声线，"
                             "say=系统声线，file=真人录音，api=OpenAI 兼容端点")
    parser.add_argument("--voice", default=None,
                        help="声线名。不给就按后端取默认：minimax=温润男声，edge=Xiaoxiao，say=Tingting")
    parser.add_argument("--say-rate", type=int, default=DEFAULT_SAY_RATE,
                        help=f"系统 TTS 的语速（默认 {DEFAULT_SAY_RATE}，落在 4–6 字/秒）")
    parser.add_argument("--edge-rate", default=DEFAULT_EDGE_RATE,
                        # argparse 会拿 %-格式去展开 help 文本，裸的 % 会炸——
                        # 所以这里的百分号要写成 %%。
                        help=f"edge-tts 的语速调整（默认 {DEFAULT_EDGE_RATE.replace('%', '%%')}，它默认念得偏慢）")
    parser.add_argument("--speed", type=float, default=DEFAULT_MINIMAX_SPEED,
                        help=f"MiniMax 的语速倍率（默认 {DEFAULT_MINIMAX_SPEED}，范围 0.5–2.0）")
    parser.add_argument("--list-voices", action="store_true",
                        help="列 MiniMax 的中文声线，不生成")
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

    if args.list_voices:
        try:
            voices = mandarin_voices()
        except RuntimeError as error:
            log(f"✗ 取声线表失败：{error}")
            return 1
        print(f"MiniMax 中文声线（{len(voices)} 条）")
        for voice_id, name in voices:
            mark = " ← 默认" if voice_id == DEFAULT_MINIMAX_VOICE else ""
            print(f"  {voice_id}\t{name}{mark}")
        return 0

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
        config = TTSConfig(
            backend=args.tts,
            voice=resolve_voice(args.tts, args.voice),
            say_rate=args.say_rate,
            edge_rate=args.edge_rate,
            speed=args.speed,
        )
        if config.backend == "minimax":
            build_minimax_voice(lines, out_dir, config, report)
        else:
            for line in lines:
                build_line_voice(line, out_dir, config, report)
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
