# 渲染契约与渲染器

> 第 6、9 步的细节。判据出自《07 渲染引擎》《10 工程管线》与附录-B 的 B4/B5/B7。

## 目录

- 铁律：画面是时间的纯函数
- 三个文件各管什么
- `film.js` 的机器可读约束
- 视口要钉死
- 渲染器支持的动作
- 浏览器驱动
- 编码参数
- 并发与续渲
- 失败定位顺序

---

## 铁律：画面是时间的纯函数

```javascript
function render(ctx, t) {
  ctx.clearRect(0, 0, W, H);
  drawBackground(ctx, t);
  scene.draw(ctx, t);       // 场景只看自己那段时间
  drawTitleCard(ctx, t);
  drawVignette(ctx);
  drawSubtitle(ctx, t);     // 永远在最上面
}
```

给定 `t`，画出那一帧应该有的**全部**像素。函数内部不读"上一帧画过什么"，
不读全局的累加计数器，不读墙上时钟。

**为什么这条最硬**：播放器可以"接着上一帧画"，逐帧渲染器不行——它手里只有 `t`。
画面偷偷依赖上一帧，浏览器里播放完全正常，导出成视频就一帧一帧地跳。
这种 bug 极难排查，因为**预览永远是对的**，只能靠机器检查（`--det`）。

配套两条：

1. **不确定性必须被种子固定**：星点、噪点这类"随机"元素用带种子的伪随机，初始化时算一次就固定。
2. **常驻元素画在最外层**：场景不许画字幕，也不许画进字幕区——
   结构上就不可能发生"字幕区被占掉"。

## 三个文件各管什么

| 文件 | 只干这一件事 |
| --- | --- |
| `index.html` | 把 URL 上的 `t` 交给 `seek(t)`。画布尺寸取 `CONFIG.W` / `CONFIG.H`。**逻辑不许进渲染页** |
| `film.js` | `CONFIG`（宽高帧率时长）/ `WORLD`（配色）/ `SUBS`（字幕）/ `SCENES`（场景表）/ `render(t)` / `seek(t)` |
| `scenes.js` | 一镜一个场景函数，只画自己那段 |

场景表首尾相接铺满全片：第一镜 `t0` = 0，最后一镜 `t1` = 片长。
场景之间用推拉或生长过渡，别硬切。

## `film.js` 的机器可读约束

为了让检查器能把"施工图 ↔ 渲染代码"逐字对上，`film.js` 里两个数组必须写成**合法 JSON 字面量**：

```javascript
const SUBS = [
  { "t": 1.4, "kind": "title", "text": "一段线，怎么切怎么接", "hold": 3.0 }
];

const SCENES = [
  { "t0": 0.0, "t1": 4.6, "name": "片名", "fn": "drawTitle" }
];
```

- `SUBS` 的字段与 `plan/subtitles.json` 的 `cues` 一一对应；
- `SCENES` 的 `t0` / `t1` / `name` 与 `plan/timeline.json` 一一对应，
  `fn` 是 `scenes.js` 里的函数名（用字符串，是为了让这一段保持 JSON 合法）。

检查器会核对三处：分镜表 ↔ 字幕稿 ↔ `film.js` 的 `SUBS`，
分镜表/时间轴 ↔ `film.js` 的 `SCENES`，以及每个 `fn` 在 `scenes.js` 里确实存在。

## 视口要钉死

截图尺寸必须等于目标分辨率，**与浏览器窗口多大无关**。
做法是在无头浏览器里把视口设成 1920×1080、缩放 1（CDP 的
`Emulation.setDeviceMetricsOverride`），或用等价的命令行参数钉死窗口。

不钉死的后果：同一份代码在不同窗口大小下会渲出不同尺寸的帧，
逐帧比对必然失败，而且症状很像"渲染结果不稳定"。

本仓库的实作用 **ego lite**（不依赖系统里装没装 Chrome）；用别的浏览器也行，
但**先把视口钉死再截图**。

## 渲染器支持的动作

`scripts/render_film.py` 把附录-B B7 的接口做成了可执行的版本：

| 命令 | 干什么 | 不通过就回去改哪一步 |
| --- | --- | --- |
| `--sheet 3 8 15 22` | 几个时刻各截一帧拼一张联络表 | 第 4 步（分镜）或第 5 步（外观） |
| `--sheet 16` | 均匀 16 帧的联络表 | 同上 |
| `--stills 5.9 18.1` | 原尺寸静帧 | 第 6 步（渲染代码） |
| `--motion 8.2 10.6` | 转场检查图（两帧并排） | 第 6 步 |
| `--det` | 同一 `t` 渲两遍，逐字节比对 | 第 6 步（找状态泄漏） |
| `--clip 0 12` | 只渲几秒验证 | — |
| `--jobs 4` | 渲全片并导出 mp4 | — |
| `--frames 756 758` | 补缺帧（续渲） | — |
| `--serve` | 浏览器预览 | — |
| `--no-voice` | 不生成旁白（原生片型形态） | 第 8 步（声音） |
| `--tts minimax\|edge\|say\|file\|api` | 旁白来源，默认 `minimax`（温润男声） | 第 8 步 |
| `--voice 声线名` | 旁白声线（按后端解释），不填取后端默认 | 第 8 步 |
| `--bgm 曲子.mp3` | 垫一层 BGM（用户自带） | 第 8 步 |
| `--mix-only` | 只重混音，不重渲画面 | 第 8 步 |

产物布局：

```
<out>/
├── frames/00000.png …    # 帧序列（--clip / --jobs 产出）
├── stills/               # --stills 产物
├── sheet.png             # --sheet 产物
├── motion.png            # --motion 产物
├── det/                  # --det 的两份对照帧
├── voice/                # 逐句旁白 + manifest.json（时长/字数/语速）
├── audio/                # voice.wav / events.wav / mixed.wav
├── film.mp4              # 无声底版
└── final.mp4             # 带音轨的成片
```

**渲染在哪做**：仓库根的 `sandbox/` 是试玩区，整目录被 git 忽略。
`python3 scripts/new_sandbox.py <名字>` 会复制一份样例工程到那儿，
在那边改、那边渲——技能包里的样例工程是原件，保持干净。

## 浏览器驱动

| 驱动 | 说明 |
| --- | --- |
| `--browser chrome` | 用系统装的 Chrome 无头截图。命令行钉死视口（1920×1080、缩放 1、隐藏滚动条） |
| `--browser playwright` | 用 playwright 的 Chromium。视口由 `viewport` 参数钉死 |
| `--browser auto` | 默认。先试 chrome，没有再试 playwright |

**不要用 `file://` 预览带声音的片子**——浏览器的安全策略禁止 `file://` 页面读本地音频，
预览要用 `--serve` 起本地服务器。

## 编码参数

```bash
ffmpeg -y -framerate 30 -i frames/%05d.png \
  -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart \
  out/film.mp4
```

`yuv420p` 这条别改：很多平台的转码器只吃 420，
用 444 渲出来的片子在别人手机上可能根本没有画面。

验收两条命令：

```bash
ls frames/*.png | wc -l          # 应等于 时长 × 帧率（30.1 秒 → 903）
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height,r_frame_rate,nb_frames,pix_fmt \
  -show_entries format=duration -of default=noprint_wrappers=1 out/film.mp4
```

## 并发与续渲

- `--jobs N` 并发截图，但**并行不一定更快**：每帧的固定成本是一次启动 + 一次截图，
  这部分能摊薄，抢核那部分摊不掉。**实测 1 路 vs 4 路，报出加速比**。
- 每帧截图失败**自动重试一次**：偶发失败不该让整条片子前功尽弃。
- 帧号连续的目录里，只补缺的那几帧就行：`--frames 756 758`，不用从头再渲。
- 每个渲染任务开独立的浏览器空间：同名空间是复用的，
  两个渲染并发跑时后者会把前者的空间关掉，前者就报"空间不存在"。

## 失败定位顺序

渲废了按"检查图 → 静帧 → 单帧"逐级往下找，**不要直接重渲全片**：

联络表上看风格、静帧上看细节、转场图上看交接、单帧上看那一帧到底画了什么。

| 症状 | 先查什么 |
| --- | --- |
| 截出来是白图 | 页面没加载完就截了；视口没钉死 |
| 某一帧没生成 | 并发时页面预算用尽；补渲缺帧 |
| 预览里正常、导出后抖 | 画面里有跨帧状态（跨帧变量、未播种随机数、依赖上一帧的插值） |
| 片子在手机上黑屏 | 用了 `yuv444p` 或 10bit |
| 改了文案时长对不上 | `CONFIG.DUR` 与字幕时间轴是两处独立维护的数字 |
