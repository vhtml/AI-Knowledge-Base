# Vibe 知识动画 Skill

输入一个话题，技能会先推荐拍法，给出从开头到结尾的文字稿，等你对稿。你明确同意按当前稿开始制作之后，它才会建工程、生成素材或配音。选型和写稿在聊天里即可完成。

跨片型的选题依据见[选型与审稿](references/editorial.md)。其中代码动画的制作与交付沿用仓库的[知识动画教程](../../AI/Knowledge-Film/)，包内附带可复用的脚本和样例。

## 装法

仓库里不存运行时状态，装法是软链：

```bash
ln -s "$(pwd)/skills/vibe-knowledge-film" ~/.agents/skills/vibe-knowledge-film
```

装完这个目录就是一个标准 skill 包：Agent 按 `SKILL.md` 的 frontmatter 触发，
按阶段读取 `references/`，进入获准的制作环节时才使用相应工具。

## 怎么用

**用户**　「利润增长，为什么账上还是没钱？」

**技能 · 初稿**　推荐用两条并排的时间轴讲一笔赊销生意。上面记收入和成本，下面记银行账户的实际收付，同一笔交易何时影响哪条线一眼可见。按第一次读财报的观众来写，约 30 秒，旁白配简图。标题《赚了钱，钱在哪？》。全片只讲收入确认与回款的时间差。

| 时间 | 旁白原文 | 屏上画面 |
| --- | --- | --- |
| 0–8 秒 | “今天交货，一百元的货卖出去了。客户答应下个月付款。” | 上轴写入销售收入 100 元，下轴停在本日，标明当日到账 0 元。 |
| 8–20 秒 | “这批货成本六十元。只看这笔买卖，毛利有四十元。可客户的钱还没打来。” | 上轴显示 100 − 60 = 40；下轴同一位置显示应收 100 元，新增回款 0 元。 |
| 20–30 秒 | “下个月，一百元终于到账了。这一天收到了钱，上个月那笔销售却不用再记一遍。” | 下轴在下月亮起一笔回款，上轴保留原来的销售记录。 |

这是虚构教学案例，假设交货时已满足收入确认条件，忽略税费与其他业务。核对点是“只讲这笔交易的毛利”是否符合你的意思。你可以指出要改的段落；定稿后告诉我是否按这版开始制作。

**用户**　「方向可以，第二段改口语一点。」

**技能 · 修改稿**　已把第二段的解释拆成短句。仍用双时间轴，约 30 秒，虚构案例和交货假设沿用初稿。

| 时间 | 旁白原文 | 屏上画面 |
| --- | --- | --- |
| 0–8 秒 | “今天交货，一百元的货卖出去了。客户答应下个月付款。” | 上轴记销售收入 100 元，下轴显示当日到账 0 元。 |
| 8–20 秒 | “这货成本六十，卖一百，毛利四十。打开银行账户看看，今天收了多少？零。” | 上轴算出毛利 40 元；镜头移到下轴，当日新增回款仍为 0 元。 |
| 20–30 秒 | “下个月，一百元终于到账了。这一天收到了钱，上个月那笔销售却不用再记一遍。” | 下轴在下月记回款，上轴保留原来的销售记录。 |

按这版开始制作吗？

**用户**　「通过，只做前八秒看看。」

**技能**　按修改稿制作 0–8 秒预览。配音只取第一句，画面只演到交货当天。交付这一段后等待反馈。

也可以说「整份修改稿通过，开始制作」来授权整条片子。有现成分镜需要评审或渲染报错需要定位时，直接提供分镜或错误信息，技能会按这项委托处理。

## 目录

```
vibe-knowledge-film/
├── README.md              ← 本文件
├── SKILL.md               ← 给模型看的正文（≤ 400 行）
├── references/            ← 细节，一层深，按需读
│   ├── editorial.md       ← 首轮选型、完整脚本与对稿
│   ├── topic.md           ← 选题与形象
│   ├── facts.md           ← 事实、出处与版权档位
│   ├── subtitle.md        ← 字幕稿四条判据
│   ├── storyboard.md      ← 分镜表
│   ├── look.md            ← 外观与颜色语义
│   ├── render.md          ← 渲染契约与渲染器
│   ├── review.md          ← 时间轴、卡点、终检
│   └── voice.md           ← 旁白档：语速与停留的两套口径、混音层次
├── assets/                ← 模板与样例工程（不进上下文）
│   ├── storyboard.md / facts.csv / subtitles.json / timeline.json
│   └── example-project/   ← 一条 26.5 秒的完整样例工程
├── scripts/               ← 可执行，不进上下文
│   ├── check_film.py      ← 确定性检查器（纯标准库）
│   ├── render_film.py     ← 渲染器：截图、拼图、编码
│   ├── voice.py           ← 旁白生成与时长/语速门禁
│   └── mix.py             ← 事件音合成 + 三轨混音
└── selftest.py            ← 包结构自检
```

## 代码动画获批后的工程目录

Skill 产出的东西长这样——**分镜表是唯一真相**：

```
<工程目录>/
├── plan/
│   ├── storyboard.md      # 八列分镜表（母本）
│   ├── facts.csv          # 事实表（含「上屏？」列）
│   ├── subtitles.json     # 字幕稿
│   └── timeline.json      # 场景时间轴（首尾相接铺满 [0, DUR]）
└── film/
    ├── index.html         # 渲染页：只把 URL 上的 t 交给 seek(t)
    ├── film.js            # CONFIG / WORLD / SUBS / SCENES / render(t) / seek(t)
    └── scenes.js          # 一镜一个场景函数
```

改文案先改 `plan/storyboard.md`，改完再和代码对账。

`assets/example-project/` 是一份可直接复制的起点：一条讲"把一条线对折"的
26.5 秒样例，7 镜、纯代码画的画面、自己编的示意数值。
它的停留时长是**照着旁白实测出来的**（每句 3.0–3.6 秒），换声线要重算。

**但别直接改它**——它是教学原件，改脏了就交不出去了。
想改想试，在仓库根的试玩区复制一份：

```bash
python3 scripts/new_sandbox.py 我的第一条片子
cd sandbox/我的第一条片子
# 改 plan/ 里的东西，然后
python3 ../../skills/vibe-knowledge-film/scripts/check_film.py .
python3 ../../skills/vibe-knowledge-film/scripts/render_film.py . --jobs 4
```

`sandbox/` 整个目录被 git 忽略，改脏了、渲出一堆帧，都不影响仓库。

## 命令

```bash
# 包结构自检（改了包就跑）
python3 skills/vibe-knowledge-film/selftest.py

# 检查工程：施工图 ↔ 渲染代码是否对得上，指标是否达标
python3 skills/vibe-knowledge-film/scripts/check_film.py <工程目录>

# 旁白：生成 + 过门禁（语音装不进停留、语速不在 4–6 字/秒就报错退出）
python3 skills/vibe-knowledge-film/scripts/voice.py <工程目录>
python3 skills/vibe-knowledge-film/scripts/voice.py <工程目录> --list
python3 skills/vibe-knowledge-film/scripts/voice.py <工程目录> --list-voices

# 混音：事件音 + 旁白 → 带音轨的成片
python3 skills/vibe-knowledge-film/scripts/mix.py <工程目录>
python3 skills/vibe-knowledge-film/scripts/mix.py <工程目录> --no-voice
python3 skills/vibe-knowledge-film/scripts/mix.py <工程目录> --bgm 曲子.mp3

# 渲染：顺序是死的——检查图 → 确定性 → 全片
python3 skills/vibe-knowledge-film/scripts/render_film.py <工程目录> --sheet 3 8 15 22
python3 skills/vibe-knowledge-film/scripts/render_film.py <工程目录> --stills 5.9 18.1
python3 skills/vibe-knowledge-film/scripts/render_film.py <工程目录> --motion 8.2 10.6
python3 skills/vibe-knowledge-film/scripts/render_film.py <工程目录> --det
python3 skills/vibe-knowledge-film/scripts/render_film.py <工程目录> --clip 0 12
python3 skills/vibe-knowledge-film/scripts/render_film.py <工程目录> --jobs 4
```

脚本退出码都是 0/1，stdout 是 JSON，诊断走 stderr。

渲染器的输出都在 `<工程目录>/out/`（帧序列、检查图、无声底版 `film.mp4`、
带音轨成片 `final.mp4`）。这个目录是渲染产物，不要提交进仓库。

## 代码动画的声音档位

| 档位 | 声音 | 怎么出 |
| --- | --- | --- |
| **旁白档（默认）** | 字幕被读出来 + 事件音 +（可选）BGM | 默认就是它 |
| **原生片型档** | 只有事件音，无人声 | `--no-voice` |

旁白档**换的是时间账**：语速按朗读算（4–6 字/秒，不是扫读的 4.4–7），
停留由语音时长顶死（装不进就报错，**不截断语音**），画面必须与语音同步。
默认的语音来自 MiniMax 的温润男声（`mcode-tools` 连接器）；换后端用 `--tts edge` /
`--tts say` / `--tts file`。详见 [`references/voice.md`](references/voice.md)。

## 制作代码动画时的依赖

- **必需**：Python 3.13（只用标准库跑检查器与自检）、系统装了 Chrome（渲染器默认驱动）、
  `ffmpeg` + `ffprobe`（拼联络表、编码成片、混音、量语音时长）。
- **旁白档（默认）**：`mcode-tools` 命令 + 一个已连接的 MiniMax 账号。
  语音合成走连接器，账号凭据在 MiniMax Code 侧，脚本不读也不打印任何密钥。
  没有它就退到 `--tts edge`（`pip install edge-tts`，免费无配额）或
  `--tts say`（macOS 自带 `Tingting`，真离线但机械感明显），
  再不行用 `--tts file`（把真人录音放 `plan/voice/`）。
- **可选**：`playwright`（没有 Chrome 时的备选驱动）。

```bash
# 没有 Chrome 时（playwright 装在 Demos 环境里，脚本从那里读）
uv add --project Demos playwright && cd Demos && uv run playwright install chromium

# 想用 edge-tts 而不是 MiniMax 时
pip install edge-tts
```

## 未验事项

- 这些脚本只在**包内自带的样例工程**上跑过，尚未在真实章节上验证（真实章节的
  验证随该章节的制作一起进行）。
- `render_film.py` 默认用 Chrome 无头命令行截图；仓库教程里的参考实现用的是 ego lite，
  两者都要求先把视口钉死——本包用窗口尺寸 + 隐藏滚动条实现钉死，**未在多种浏览器上交叉验证**。
- 确定性检查（`--det`）是**同机同版本**比对；换机器或换浏览器版本的逐字节一致性未验证。
- 旁白档验过两个后端：macOS 的 `say`（`Tingting`）与 MiniMax 的
  `Chinese (Mandarin)_Gentleman`（温润男声，`--speed 1.2`）。
  **edge-tts 只在试听样本上试过**，没跑过整条流水线；
  MiniMax 的其余 25 条普通话声线也只做过试听，没跑过整片。
- **在线 TTS（`--tts api`）依赖端点支持 `/audio/speech`，该端点是否支持未验证**。
- 在线 TTS（MiniMax / edge-tts）**每次生成的声音不一样**：实测同一句同一参数，
  两次时长能差 11%。所以在线 TTS 下的音轨**不逐字节可复现**——
  混音在音轨不变时是可复现的，但重跑 `voice.py` 就换了声音。
  需要严格可复现就用 `--tts say`。
- 混音响度**实测过**：旁白档 -14.2 LUFS（目标 -14）、纯事件音档 -18.0 LUFS（目标 -18），
  真峰 -1.1 dBTP。响度超容差会报错退出——响度不达标不会自己暴露。
  同一份输入的音轨已验过逐字节可复现，但**不同机器之间的响度一致性未验证**。
- 交付时如果片子要公开发布，先按 `references/facts.md` 的版权档位表核一遍来源，
  并把片子里的每一处外来素材清干净。
