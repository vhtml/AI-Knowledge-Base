#!/usr/bin/env python3
"""把事件音、旁白、BGM 混成一条带音轨的成片。

这个脚本解决什么问题：声音不是"配"上去的，是**登记**上去的。
分镜表里「声音」那一列就是登记表——哪些镜该响、响什么，写在表里；
这条脚本读这张表、按教程 09 章的四种用法合成事件音，再和旁白、BGM 混在一起。

混音的层次是固定的：**人声 > 事件音 > BGM**。
有人声在场时事件音与 BGM 各压 6dB 让位——观众在听人声，
事件音盖过去就变成噪音了。

它只读 `plan/`，只写 `out/`，不改工程源文件。纯标准库，
外部依赖只有系统 ffmpeg。

用法：
    python3 scripts/mix.py <工程目录>                       # 事件音 + 旁白
    python3 scripts/mix.py <工程目录> --no-voice           # 只要事件音（原生片型形态）
    python3 scripts/mix.py <工程目录> --bgm 曲子.mp3        # 再垫一层 BGM（默认 -8dB）
    python3 scripts/mix.py <工程目录> --list               # 只列登记表，不混音

退出码 0 表示混音完成，1 表示失败。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_film import Report, check_voice_alignment, parse_storyboard, read_text  # noqa: E402  同目录模块，复用同一套表格解析

# 事件名 → 合成方案。取值与来源来自教程 09-声音.md 的四种用法与附录-D 的分镜表。
# 每个方案都是 ffmpeg 的 lavfi 音源，不需要任何采样素材——所以没有版权问题。
EVENT_SOURCES: dict[str, dict[str, str]] = {
    # 一次变化 = 一声短音（中频）。频率与时长取自附录-B B8 的合成模板。
    "split": {"src": "sine=frequency=520:duration=0.14:sample_rate=44100", "gain": "0.35"},
    # 推拉 = 上滑音。频率从 320 滑到 760，末端淡出。
    "rise": {
        "src": "aevalsrc=exprs='sin(2*PI*(320*t+366.67*t*t))':d=0.6:s=44100",
        "gain": "0.30",
    },
    # 落定 = 低音。95Hz 起手，0.6 秒里快速衰减。
    "merge": {
        "src": "sine=frequency=95:duration=0.6:sample_rate=44100",
        "gain": "0.40",
        "fade": "afade=t=out:st=0.02:d=0.5",
    },
    # 噪 = 画面在抖。固定 seed——随机噪声源每次都不一样，
    # 那就违反「同一份输入必须渲出同一份成片」这条纪律了。
    "noise": {
        "src": "anoisesrc=color=pink:duration=0.4:sample_rate=44100:seed=42",
        "gain": "0.25",
        "band": "bandpass=f=1200:width_type=h:w=900",
    },
}

# 混音层次（dB）。
VOICE_GAIN = 0.0        # 人声不动，它是要听清的那个
EVENT_GAIN_WITH_VOICE = -6.0   # 有人声时事件音让位
EVENT_GAIN_ALONE = 0.0  # 没人声时事件音是主角
BGM_GAIN = -8.0         # BGM 垫底
BGM_GAIN_WITH_VOICE = -14.0    # 再让 6dB
# 成片响度。纯合成音比有人声时可以更安静——动态更大，压平了反而难听。
LOUDNESS_WITH_VOICE = -14.0
LOUDNESS_ALONE = -18.0
# 真峰天花板：平台转码后不削波。
TRUE_PEAK = -1.5
# 限幅器卡的是样本峰值，真峰（两个采样点之间）还要再高约 1 dB，
# 所以限幅天花板比目标低 0.5 dB 留余量——实测成品真峰落在 -1.2 dBTP。
LIMIT_MARGIN = 0.5
# 响度允许的偏差。超出即报错——响度不达标不会自己暴露，播放器照样出声。
LOUDNESS_TOLERANCE = 1.0
# 迭代到这么准就停。每轮都是一次 ffmpeg，别设太紧。
LOUDNESS_CONVERGE = 0.3
# 最多迭代几轮。实测三轮内能收敛到 0.3 dB 内。
MAX_LOUDNESS_PASSES = 6


@dataclass
class Event:
    """登记表里的一条：哪个镜、什么事件、什么时刻。"""

    shot: int
    name: str
    at: float


def log(message: str) -> None:
    print(message, file=sys.stderr)


def load_events(project: Path) -> list[Event]:
    """读登记表：分镜表的「声音」列 × 时间轴的场景起点。"""
    rows = parse_storyboard(project / "plan" / "storyboard.md")
    scenes = json.loads(read_text(project / "plan" / "timeline.json")).get("scenes", [])
    if len(rows) != len(scenes):
        raise ValueError(
            f"分镜表 {len(rows)} 镜，时间轴 {len(scenes)} 段，对不上——声音没法定位"
        )

    events: list[Event] = []
    for index, row in enumerate(rows):
        name = (row.get("声音") or "").strip()
        if not name or name == "—":
            continue
        events.append(Event(shot=index + 1, name=name, at=float(scenes[index]["t0"])))
    return events


def load_voice_manifest(project: Path) -> list[dict]:
    """读旁白清单。voice.py 生成的，这里只消费。"""
    path = project / "out" / "voice" / "manifest.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("lines", [])


def build_event_track(events: list[Event], out_path: Path) -> bool:
    """把登记表合成一条事件音轨。

    每条事件： lavfi 音源 → 滤波 → 按时刻定位 → 混起来。
    """
    if not events:
        return False

    inputs: list[str] = []
    chains: list[str] = []
    labels: list[str] = []
    for index, event in enumerate(events):
        spec = EVENT_SOURCES.get(event.name)
        if spec is None:
            log(f"  ! 第 {event.shot} 镜的事件名「{event.name}」不认识，跳过")
            continue
        inputs += ["-f", "lavfi", "-i", spec["src"]]
        delay = max(0, int(round(event.at * 1000)))
        filters: list[str] = []
        if "band" in spec:
            filters.append(spec["band"])
        if "fade" in spec:
            filters.append(spec["fade"])
        filters.append(f"adelay={delay}|{delay}")
        filters.append(f"volume={spec['gain']}")
        chains.append(f"[{index}:a]{','.join(filters)}[e{index}]")
        labels.append(f"[e{index}]")

    if not chains:
        return False

    mixed = "".join(labels)
    filter_complex = ";".join(chains)
    filter_complex += f";{mixed}amix=inputs={len(labels)}:duration=longest:normalize=0[out]"

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-ac", "1", "-ar", "44100",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )
    return True


def build_voice_track(manifest: list[dict], voice_dir: Path, out_path: Path) -> bool:
    """把逐句旁白按各自时刻拼成一条人声轨。"""
    lines = [line for line in manifest if (voice_dir / line["file"]).exists()]
    if not lines:
        return False

    inputs: list[str] = []
    chains: list[str] = []
    labels: list[str] = []
    for index, line in enumerate(lines):
        inputs += ["-i", str(voice_dir / line["file"])]
        delay = max(0, int(round(float(line["start"]) * 1000)))
        chains.append(f"[{index}:a]adelay={delay}|{delay}[v{index}]")
        labels.append(f"[v{index}]")

    mixed = "".join(labels)
    filter_complex = ";".join(chains)
    filter_complex += f";{mixed}amix=inputs={len(labels)}:duration=longest:normalize=0[out]"

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-ac", "1", "-ar", "44100",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )
    return True


def mix_tracks(
    event_track: Path | None,
    voice_track: Path | None,
    bgm: Path | None,
    out_path: Path,
) -> None:
    """把三条轨混成一条。

    这里**不做响度归一化**——归一化要按整条时间线算（片尾的静音也在里面），
    所以留到补静音之后再做。
    """
    inputs: list[str] = []
    chains: list[str] = []
    labels: list[str] = []
    index = 0

    if voice_track is not None:
        inputs += ["-i", str(voice_track)]
        chains.append(f"[{index}:a]volume={VOICE_GAIN}dB[v]")
        labels.append("[v]")
        index += 1

    if event_track is not None:
        inputs += ["-i", str(event_track)]
        gain = EVENT_GAIN_WITH_VOICE if voice_track is not None else EVENT_GAIN_ALONE
        chains.append(f"[{index}:a]volume={gain}dB[e]")
        labels.append("[e]")
        index += 1

    if bgm is not None:
        inputs += ["-i", str(bgm)]
        gain = BGM_GAIN_WITH_VOICE if voice_track is not None else BGM_GAIN
        chains.append(f"[{index}:a]volume={gain}dB,afade=t=in:d=0.4[b]")
        labels.append("[b]")
        index += 1

    mixed = "".join(labels)
    filter_complex = ";".join(chains)
    filter_complex += (
        f";{mixed}amix=inputs={len(labels)}:duration=longest:normalize=0[out]"
    )

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-ac", "1", "-ar", "48000",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )


def pad_to_length(src: Path, dst: Path, duration: float) -> None:
    """把音轨补静音到画面全长。

    为什么先补再量响度：积分响度是按整条时间线算的，片尾那几秒的静音
    也在里面。先量后补，量到的就不是观众听到的那条。
    """
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(src),
            "-af", "apad",
            "-t", f"{duration:.3f}",
            "-ac", "1", "-ar", "48000",
            str(dst),
        ],
        check=True,
        capture_output=True,
    )


def measure_loudness(path: Path) -> tuple[float, float]:
    """量一条音轨的积分响度（LUFS）与真峰（dBTP）。

    为什么自己量而不信 loudnorm 的单遍：单遍模式内部会做动态处理，
    出来多少算多少——实测同一条素材它只推到 -18.7 LUFS，比目标低 4 dB，
    而且**不报任何错**。量一遍再按测量值给静态增益，才算可控。
    """
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-af", f"loudnorm=I={LOUDNESS_WITH_VOICE}:TP={TRUE_PEAK}:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    start = result.stderr.find("{")
    end = result.stderr.find("}", start)
    if start < 0 or end < 0:
        raise RuntimeError("量响度失败：ffmpeg 没有吐出测量值")
    payload = json.loads(result.stderr[start : end + 1])
    return float(payload["input_i"]), float(payload["input_tp"])


def normalize_loudness(src: Path, dst: Path, target: float) -> tuple[float, float]:
    """把一条音轨推到目标响度，返回（实际 LUFS，实际真峰 dBTP）。

    为什么不能一把 loudnorm 完事：TTS 人声是峰值归一化的
    （峰在 -4 dBFS，峰值比积分响度高 19 dB），要把它推到 -14 LUFS
    就得抬 9 dB，峰值会冲到 +5 dBTP。loudnorm 的动态处理为了不削波
    会少给增益，结果只落到 -18.7 LUFS——**比目标低 4 dB，而且不报任何错**。

    所以这里自己来：量 → 给静态增益 → 限幅 → 再量 → 再修正。
    每轮都从同一份源素材重新加增益（不在上一轮的结果上叠加），
    所以限幅的失真不会被重复施加；同样输入必然同样输出，逐字节可复现。
    """
    measured_i, _measured_tp = measure_loudness(src)
    gain = target - measured_i
    ceiling = 10 ** ((TRUE_PEAK - LIMIT_MARGIN) / 20)
    work = dst.with_name(dst.stem + ".pass.wav")
    measured_i, measured_tp = 0.0, 0.0

    for _ in range(MAX_LOUDNESS_PASSES):
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(src),
                "-af",
                (
                    f"volume={gain:.2f}dB,"
                    f"alimiter=limit={ceiling:.4f}:level=disabled:attack=1:release=50"
                ),
                "-ac", "1", "-ar", "48000",
                str(work),
            ],
            check=True,
            capture_output=True,
        )
        measured_i, measured_tp = measure_loudness(work)
        if abs(measured_i - target) <= LOUDNESS_CONVERGE:
            break
        gain += target - measured_i

    work.replace(dst)
    return measured_i, measured_tp


def mux(video: Path, audio: Path, out_path: Path) -> None:
    """音轨贴到画面上。视频直接 copy，不重编码——重编码会掉画质还慢。

    音轨要先 apad 补静音再接上去：结尾卡那几秒本来就没有声音，
    不补的话音轨比画面短，`-shortest` 会把画面一起截短——片子就少了尾巴。
    """
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(video),
            "-i", str(audio),
            "-filter_complex", "[1:a]apad[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart",
            "-shortest",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )


def probe_duration(path: Path) -> float:
    """量一个媒体文件的时长（秒）。"""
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


def check_same_length(video: Path, out_path: Path) -> bool:
    """成片必须和无声底版一样长。

    为什么要有这道核对：音轨比画面短时，`-shortest` 会把画面一起截短，
    而成片照样渲得出来——**静默截掉片尾**是最难发现的一类事故。
    """
    film_length = probe_duration(video)
    final_length = probe_duration(out_path)
    if abs(film_length - final_length) > 0.05:
        log(f"✗ 成片 {final_length:.2f}s 与底版 {film_length:.2f}s 不等长——片子被截了")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="把事件音、旁白、BGM 混成带音轨的成片。")
    parser.add_argument("project", help="工程目录（含 plan/ 与 out/）")
    parser.add_argument("--bgm", default=None, help="BGM 文件（用户自带，默认不垫）")
    parser.add_argument("--no-voice", action="store_true", help="不混旁白（原生片型形态）")
    parser.add_argument("--film", default=None, help="无声底版（默认 <工程目录>/out/film.mp4）")
    parser.add_argument("--out", default=None, help="成片输出路径（默认 <工程目录>/out/final.mp4）")
    parser.add_argument("--list", action="store_true", help="只列登记表，不混音")
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    plan_dir = project / "plan"
    out_dir = project / "out"
    if not plan_dir.is_dir():
        log(f"✗ {plan_dir} 不存在，不是一个工程目录")
        return 1

    try:
        events = load_events(project)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        log(f"✗ 读登记表失败：{error}")
        return 1

    if not args.no_voice and not args.list:
        cues = json.loads(read_text(plan_dir / "subtitles.json"))["cues"]
        report = Report()
        check_voice_alignment(project, report, cues, "voice")
        if report.failed:
            log(report.failed[0].detail)
            return 1
    manifest = [] if args.no_voice else load_voice_manifest(project)

    if args.list:
        print("声音登记表")
        for event in events:
            print(f"  第 {event.shot} 镜 {event.at:6.2f}s  {event.name}")
        for line in manifest:
            print(
                f"  旁白 第 {line['index']} 句 {float(line['start']):6.2f}s  "
                f"{line['duration']:.2f}s  {line['speed']:.1f} 字/秒"
            )
        if not events and not manifest:
            print("  （空——这一片没有登记任何声音）")
        return 0

    film = Path(args.film).expanduser() if args.film else out_dir / "film.mp4"
    if not film.exists():
        log(f"✗ 找不到无声底版 {film}；先渲画面（render_film.py）再混音")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "audio"
    work.mkdir(parents=True, exist_ok=True)

    event_track: Path | None = None
    voice_track: Path | None = None

    try:
        if events:
            candidate = work / "events.wav"
            if build_event_track(events, candidate):
                event_track = candidate
                log(f"✓ 事件音 {len(events)} 条 → {candidate}")

        if manifest:
            candidate = work / "voice.wav"
            if build_voice_track(manifest, out_dir / "voice", candidate):
                voice_track = candidate
                log(f"✓ 旁白 {len(manifest)} 句 → {candidate}")
            else:
                log("! 旁白清单在，但没有音频文件——先跑 voice.py")

        if event_track is None and voice_track is None and args.bgm is None:
            log("! 这一片没有登记任何声音，成片保持无声底版")
            return 0

        mixed = work / "mixed.wav"
        mix_tracks(event_track, voice_track, Path(args.bgm).expanduser() if args.bgm else None, mixed)

        # 响度要按整条时间线算，所以先补静音到画面全长，再量再推。
        padded = work / "padded.wav"
        pad_to_length(mixed, padded, probe_duration(film))
        target = LOUDNESS_WITH_VOICE if voice_track is not None else LOUDNESS_ALONE
        normalized = work / "normalized.wav"
        measured_i, measured_tp = normalize_loudness(padded, normalized, target)
        log(
            f"✓ 响度 {measured_i:.1f} LUFS（目标 {target:.0f}），"
            f"真峰 {measured_tp:.1f} dBTP"
        )
        if abs(measured_i - target) > LOUDNESS_TOLERANCE:
            log(
                f"✗ 响度 {measured_i:.1f} LUFS 偏离目标 {target:.0f} 超过 "
                f"{LOUDNESS_TOLERANCE:.0f} dB——这条素材的动态撑不住目标响度"
            )
            return 1

        final = Path(args.out).expanduser() if args.out else out_dir / "final.mp4"
        mux(film, normalized, final)
        if not check_same_length(film, final):
            return 1
        log(f"✓ 成片：{final}")
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", "replace") if error.stderr else ""
        log(f"✗ 混音失败：{detail.strip()[:400]}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
