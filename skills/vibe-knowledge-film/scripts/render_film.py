#!/usr/bin/env python3
"""把一条 Vibe 知识动画的工程渲成帧序列、检查图与 mp4。

这个脚本解决什么问题：逐帧渲染最容易翻车的地方不是画，而是"取景"——
视口没钉死、某一帧没截出来、帧数对不上。因此这里只做机械动作：
截图、拼图、编码。**它不含任何画面逻辑**——画面代码每条片子自己写。

用法：
    python3 scripts/render_film.py <工程目录> --sheet 3 8 15 22   # 联络表
    python3 scripts/render_film.py <工程目录> --sheet 16           # 均匀 16 帧
    python3 scripts/render_film.py <工程目录> --stills 5.9 18.1    # 原尺寸静帧
    python3 scripts/render_film.py <工程目录> --motion 8.2 10.6    # 转场检查图
    python3 scripts/render_film.py <工程目录> --det               # 确定性门禁
    python3 scripts/render_film.py <工程目录> --clip 0 12         # 渲片段
    python3 scripts/render_film.py <工程目录> --frames 756 758    # 补缺帧
    python3 scripts/render_film.py <工程目录> --jobs 4             # 渲全片并导出
    python3 scripts/render_film.py <工程目录> --serve              # 浏览器预览

退出码：
    0 成功
    1 失败（截图失败、确定性不通过、编码失败等）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WIDTH, HEIGHT = 1920, 1080
FPS = 30
TILE_WIDTH, TILE_HEIGHT = 480, 270

_print_lock = threading.Lock()


def log(message: str) -> None:
    """诊断信息走 stderr，stdout 留给结果。"""
    with _print_lock:
        print(message, file=sys.stderr, flush=True)


# —— 浏览器驱动 ——

def find_chrome() -> str | None:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        shutil.which("google-chrome") or "",
        shutil.which("google-chrome-stable") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
        shutil.which("microsoft-edge") or "",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def have_playwright() -> bool:
    try:
        import playwright  # noqa: F401
    except ImportError:
        return False
    return True


class Capture:
    """按 t 截一帧。视口必须钉死，否则同一份代码在不同窗口大小下会渲出不同尺寸。"""

    def __init__(self, film_dir: Path, browser: str, width: int = WIDTH, height: int = HEIGHT):
        self.film_dir = film_dir
        self.browser = browser
        self.width = width
        self.height = height
        self._local = threading.local()
        self._profiles: list[Path] = []
        self._profiles_lock = threading.Lock()
        self._playwright = None
        self._browser_handle = None

    def profile_dir(self) -> Path:
        """每个渲染任务一个独立的浏览器空间。

        同名空间是复用的：两个渲染并发跑时后者会把前者的空间关掉，
        前者就直接报"空间不存在"（Chrome 退出码 21）。
        """
        if getattr(self._local, "profile", None) is None:
            path = Path(tempfile.mkdtemp(prefix="vibe-film-chrome-"))
            self._local.profile = path
            with self._profiles_lock:
                self._profiles.append(path)
        return self._local.profile

    def url_for(self, t: float) -> str:
        return f"file://{(self.film_dir / 'index.html').resolve()}?t={t:.4f}"

    def _capture_chrome(self, url: str, out_png: Path) -> None:
        cmd = [
            self.browser,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            f"--window-size={self.width},{self.height}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-features=Translate,MediaRouter",
            f"--user-data-dir={self.profile_dir()}",
            "--virtual-time-budget=2500",
            f"--screenshot={out_png.resolve()}",
            url,
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)

    def _playwright_page(self):
        if self._playwright is None:
            from playwright.sync_api import sync_playwright

            self._playwright = sync_playwright().start()
            self._browser_handle = self._playwright.chromium.launch()
        return self._browser_handle

    def _capture_playwright(self, url: str, out_png: Path) -> None:
        browser = self._playwright_page()
        page = browser.new_page(viewport={"width": self.width, "height": self.height})
        try:
            page.goto(url)
            page.wait_for_load_state("load")
            page.screenshot(path=str(out_png))
        finally:
            page.close()

    def capture(self, t: float, out_png: Path) -> None:
        """截一帧。偶发失败重试一次——一帧截不到不该让整条片子前功尽弃。"""
        out_png.parent.mkdir(parents=True, exist_ok=True)
        url = self.url_for(t)
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                if self.browser:
                    self._capture_chrome(url, out_png)
                else:
                    self._capture_playwright(url, out_png)
                if out_png.exists() and out_png.stat().st_size > 0:
                    return
                last_error = RuntimeError("截图文件没有生成")
            except Exception as exc:  # 截图失败的原因很多，统一重试一次
                last_error = exc
            log(f"  第 {attempt + 1} 次截图失败（t={t:.3f}）：{last_error}")
        raise RuntimeError(f"截帧失败 t={t:.3f}：{last_error}")

    def close(self) -> None:
        if self._browser_handle is not None:
            self._browser_handle.close()
        if self._playwright is not None:
            self._playwright.stop()
        for path in self._profiles:
            shutil.rmtree(path, ignore_errors=True)


# —— 读工程的配置 ——

def read_config(film_dir: Path) -> dict[str, float]:
    source = (film_dir / "film.js").read_text(encoding="utf-8")
    import re

    match = re.search(r"const\s+CONFIG\s*=\s*\{(.*?)\}\s*;", source, re.DOTALL)
    config: dict[str, float] = {}
    if match:
        for key, value in re.findall(r"(\w+)\s*:\s*([0-9.]+)", match.group(1)):
            config[key] = float(value)
    return config


# —— 各个动作 ——

def render_frames(
    capture: Capture,
    frames_dir: Path,
    indices: list[int],
    fps: int,
    jobs: int,
) -> int:
    """渲染给定的帧号。帧号 = t × fps，全片绝对编号。"""
    frames_dir.mkdir(parents=True, exist_ok=True)

    def one(index: int) -> None:
        out_png = frames_dir / f"{index:05d}.png"
        if out_png.exists() and out_png.stat().st_size > 0:
            return
        capture.capture(index / fps, out_png)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for _ in pool.map(one, indices):
            done += 1
            if done % 20 == 0 or done == len(indices):
                log(f"  已渲 {done}/{len(indices)} 帧")
    return done


def make_sheet(capture: Capture, out_dir: Path, times: list[float]) -> Path:
    """联络表：几个时刻各截一帧拼成一张。"""
    sheet_dir = out_dir / "sheet"
    if sheet_dir.exists():
        shutil.rmtree(sheet_dir)
    sheet_dir.mkdir(parents=True, exist_ok=True)

    for index, t in enumerate(times):
        capture.capture(t, sheet_dir / f"{index:03d}.png")

    columns = math.ceil(math.sqrt(len(times)))
    rows = math.ceil(len(times) / columns)
    capacity = columns * rows
    # tile 需要凑满网格才吐出一张，缺的位置用最后一帧补齐。
    for index in range(len(times), capacity):
        shutil.copyfile(sheet_dir / f"{len(times) - 1:03d}.png", sheet_dir / f"{index:03d}.png")

    out_png = out_dir / "sheet.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "1", "-start_number", "0",
            "-i", str(sheet_dir / "%03d.png"),
            "-vf", f"scale={TILE_WIDTH}:{TILE_HEIGHT},tile={columns}x{rows}",
            "-frames:v", "1", str(out_png),
        ],
        check=True, capture_output=True,
    )
    return out_png


def make_stills(capture: Capture, out_dir: Path, times: list[float]) -> list[Path]:
    """原尺寸静帧：看字号、描边、小字位置这类细节。"""
    stills_dir = out_dir / "stills"
    stills_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for t in times:
        out_png = stills_dir / f"t_{t:07.3f}.png".replace(".", "_", 1)
        out_png = stills_dir / ("t_" + f"{t:07.3f}".replace(".", "_") + ".png")
        capture.capture(t, out_png)
        paths.append(out_png)
    return paths


def make_motion(capture: Capture, out_dir: Path, times: list[float]) -> Path:
    """转场检查图：连取两帧并排看交接。"""
    motion_dir = out_dir / "motion"
    motion_dir.mkdir(parents=True, exist_ok=True)
    shots: list[Path] = []
    for index, t in enumerate(times):
        out_png = motion_dir / f"{index:02d}.png"
        capture.capture(t, out_png)
        shots.append(out_png)

    out_png = out_dir / "motion.png"
    inputs = []
    for shot in shots:
        inputs += ["-i", str(shot)]
    filters = "".join(
        f"[{i}:v]scale={WIDTH // 2}:{HEIGHT // 2}[a{i}];" for i in range(len(shots))
    )
    streams = "".join(f"[a{i}]" for i in range(len(shots)))
    subprocess.run(
        [
            "ffmpeg", "-y", *inputs,
            "-filter_complex", f"{filters}{streams}hstack=inputs={len(shots)}",
            "-frames:v", "1", str(out_png),
        ],
        check=True, capture_output=True,
    )
    return out_png


def run_det(capture: Capture, out_dir: Path, duration: float) -> bool:
    """确定性检查：同一 t 渲两遍，逐字节比对。这是整条流水线的地基。"""
    det_dir = out_dir / "det"
    if det_dir.exists():
        shutil.rmtree(det_dir)
    det_dir.mkdir(parents=True, exist_ok=True)

    probes = [0.0, duration / 3, duration * 2 / 3, max(0.0, duration - 0.1)]
    ok = True
    for t in probes:
        first = det_dir / "a.png"
        second = det_dir / "b.png"
        capture.capture(t, first)
        capture.capture(t, second)
        same = first.read_bytes() == second.read_bytes()
        log(f"  t={t:.3f}：{'逐字节一致' if same else '不一致'}")
        ok = ok and same
    return ok


def export_mp4(frames_dir: Path, out_dir: Path, fps: int) -> Path:
    """编码。yuv420p 这条别改：很多平台的转码器只吃 420。"""
    out_mp4 = out_dir / "film.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps), "-start_number", "0",
            "-i", str(frames_dir / "%05d.png"),
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True, capture_output=True,
    )
    return out_mp4


def serve(film_dir: Path, port: int) -> None:
    """浏览器预览。file:// 下浏览器不让读本地音频，所以预览一律走本地服务器。"""
    import http.server
    import socketserver

    handler = http.server.SimpleHTTPRequestHandler
    os.chdir(film_dir)
    with socketserver.TCPServer(("", port), handler) as httpd:
        log(f"预览：http://localhost:{port}/index.html?t=0")
        log("Ctrl+C 停止")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            log("已停止")


def run_audio(project: Path, out_dir: Path, args) -> str | None:
    """跑旁白与混音，产出带音轨的成片。

    旁白默认开：字幕稿同时是配音稿，生成的人声按字幕时刻落位。
    `--no-voice` 只留事件音与 BGM，那是这个片型的原生形态（无人声）。

    旁白没过门禁（语音装不进停留、语速不在朗读区间）就**停下**——
    渲完片子才发现语音对不上，返工成本是几十倍。
    """
    scripts = Path(__file__).resolve().parent

    if not args.no_voice:
        voice_cmd = [
            sys.executable, str(scripts / "voice.py"), str(project), "--tts", args.tts,
        ]
        if args.voice:
            voice_cmd += ["--voice", args.voice]
        voice = subprocess.run(voice_cmd, capture_output=True, text=True)
        sys.stdout.write(voice.stdout)
        sys.stderr.write(voice.stderr)
        if voice.returncode != 0:
            log("✗ 旁白没过门禁，先改字幕（语音装不进停留 / 语速不在 4–6 字/秒）")
            return None

    mix_cmd = [sys.executable, str(scripts / "mix.py"), str(project)]
    if args.no_voice:
        mix_cmd.append("--no-voice")
    if args.bgm:
        mix_cmd += ["--bgm", args.bgm]
    mixed = subprocess.run(mix_cmd, capture_output=True, text=True)
    sys.stderr.write(mixed.stderr)
    if mixed.returncode != 0:
        log("✗ 混音失败；画面产物仍在 out/film.mp4")
        return None

    final = out_dir / "final.mp4"
    return str(final) if final.exists() else None


def main() -> int:
    parser = argparse.ArgumentParser(description="把 Vibe 知识动画工程渲成帧序列、检查图与 mp4。")
    parser.add_argument("project", help="工程目录（含 film/）")
    parser.add_argument("--out", default=None, help="输出目录（默认 <工程目录>/out）")
    parser.add_argument("--browser", choices=["auto", "chrome", "playwright"], default="auto")
    parser.add_argument("--jobs", type=int, default=1, help="并发渲染路数")
    parser.add_argument("--sheet", nargs="+", type=float, default=None,
                        help="联络表：给若干时刻，或给一个整数表示均匀帧数")
    parser.add_argument("--stills", nargs="+", type=float, default=None, help="原尺寸静帧的时刻")
    parser.add_argument("--motion", nargs="+", type=float, default=None, help="转场检查图的时刻")
    parser.add_argument("--det", action="store_true", help="确定性检查：同一 t 渲两遍逐字节比对")
    parser.add_argument("--clip", nargs=2, type=float, default=None, help="渲染区间 [起, 止) 秒")
    parser.add_argument("--frames", nargs="+", type=int, default=None, help="只渲这些帧号")
    parser.add_argument("--serve", action="store_true", help="起本地服务器预览")
    parser.add_argument("--port", type=int, default=8737, help="预览端口")
    parser.add_argument("--no-voice", action="store_true",
                        help="不生成旁白（原生片型形态：无人声，字幕即内容）")
    parser.add_argument("--tts", choices=["minimax", "edge", "say", "file", "api"],
                        default="minimax",
                        help="旁白来源：minimax=MiniMax 温润男声（默认），edge=edge-tts 神经声线，"
                             "say=系统声线，file=真人录音，api=OpenAI 兼容端点")
    parser.add_argument("--voice", default=None,
                        help="旁白声线名（默认按后端取：minimax=温润男声，edge=Xiaoxiao，say=Tingting）")
    parser.add_argument("--bgm", default=None, help="BGM 文件（用户自带，默认不垫）")
    parser.add_argument("--mix-only", action="store_true",
                        help="只重新混音，不重渲画面")
    args = parser.parse_args()

    project = Path(args.project).expanduser()
    film_dir = project / "film"
    if not film_dir.is_dir():
        log(f"✗ {film_dir} 不存在，不是一个工程目录")
        return 1

    if args.serve:
        serve(film_dir, args.port)
        return 0

    out_dir = Path(args.out).expanduser() if args.out else project / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mix_only:
        final = run_audio(project, out_dir, args)
        if final is None:
            return 1
        print(json.dumps({"project": str(project), "final": final}, ensure_ascii=False, indent=2))
        return 0

    config = read_config(film_dir)
    duration = config.get("DUR", 0.0)
    fps = int(config.get("FPS", FPS))

    browser = None
    if args.browser in ("auto", "chrome"):
        browser = find_chrome()
    if browser is None and args.browser in ("auto", "playwright"):
        if not have_playwright():
            log("✗ 找不到浏览器驱动：系统没有 Chrome，也没有 playwright")
            log("  装 Chrome，或 `uv add --project Demos playwright` 后用 --browser playwright")
            return 1
    log(f"驱动：{'chrome ' + browser if browser else 'playwright'}；输出：{out_dir}")

    capture = Capture(film_dir, browser)
    result: dict[str, object] = {"project": str(project), "out": str(out_dir)}
    try:
        if args.sheet is not None:
            if len(args.sheet) == 1 and float(args.sheet[0]).is_integer() and args.sheet[0] > 1:
                count = int(args.sheet[0])
                times = [(i + 0.5) * duration / count for i in range(count)]
            else:
                times = list(args.sheet)
            out_png = make_sheet(capture, out_dir, times)
            result["sheet"] = str(out_png)
            log(f"✓ 联络表：{out_png}")

        if args.stills is not None:
            paths = make_stills(capture, out_dir, list(args.stills))
            result["stills"] = [str(p) for p in paths]
            log(f"✓ 静帧 {len(paths)} 张：{out_dir / 'stills'}")

        if args.motion is not None:
            out_png = make_motion(capture, out_dir, list(args.motion))
            result["motion"] = str(out_png)
            log(f"✓ 转场检查图：{out_png}")

        if args.det:
            ok = run_det(capture, out_dir, duration)
            result["deterministic"] = ok
            if not ok:
                log("✗ 确定性检查不通过：同一时刻两帧不一致，停止")
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 1
            log("✓ 确定性检查通过")

        if args.clip is not None:
            start, end = args.clip
            indices = list(range(int(round(start * fps)), int(round(end * fps))))
            render_frames(capture, out_dir / "frames", indices, fps, args.jobs)
            result["clip"] = [start, end]
            log(f"✓ 片段 {start}–{end}s 已渲（{len(indices)} 帧）")

        if args.frames is not None:
            render_frames(capture, out_dir / "frames", list(args.frames), fps, args.jobs)
            result["frames"] = list(args.frames)
            log(f"✓ 补渲 {len(args.frames)} 帧")

        if args.clip is None and args.frames is None and not any(
            [args.sheet, args.stills, args.motion, args.det]
        ):
            total = int(round(duration * fps))
            render_frames(capture, out_dir / "frames", list(range(total)), fps, args.jobs)
            out_mp4 = export_mp4(out_dir / "frames", out_dir, fps)
            result["frames_total"] = total
            result["mp4"] = str(out_mp4)
            log(f"✓ 全片已渲（{total} 帧 = {duration}s × {fps}fps）")
            log(f"✓ 无声底版：{out_mp4}")

            final = run_audio(project, out_dir, args)
            if final is None:
                return 1
            result["final"] = final
            log(f"✓ 成片：{final}")
    finally:
        capture.close()

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
