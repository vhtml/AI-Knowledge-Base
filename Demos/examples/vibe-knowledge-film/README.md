# Vibe 知识动画 Skill

把《Vibe 知识动画》十二章教程变成一份**能被 Agent 加载执行**的技能：
一个抽象概念 → 一套施工图 → 一条从施工图渲出来的 mp4。

- 判据来源：仓库里的 [`AI/Knowledge-Film/`](../../../AI/Knowledge-Film/) 十二章 + 附录 B/C/D/E。
- 这个包**不另立标准**：阈值、模板、失败模式都以那套为准，本包只把它们变成能按顺序执行的流程与脚本。

## 装法

仓库里不存运行时状态，装法是软链：

```bash
ln -s "$(pwd)/Demos/examples/vibe-knowledge-film" ~/.agents/skills/vibe-knowledge-film
```

装完这个目录就是一个标准 skill 包：Agent 按 `SKILL.md` 的 frontmatter 触发，
按需读 `references/`，直接跑 `scripts/`。

## 怎么用

跟 Agent 说人话就行，不用背命令：

- 「把这个概念做成一条知识动画」
- 「按 Vibe 知识动画的流程做一条讲 XXX 的短片」
- 「这份分镜表过不了检查，帮我看看问题在哪」
- 「渲染器报确定性检查不过，帮我定位状态泄漏」

Agent 会按十步骨架推进：选题 → 形象 → 事实表 → 字幕稿 → 分镜表 → 外观 → 渲染代码 →
时间轴 → 声音 → 渲成片 → 终检交片。每一步都有止损点，不过就停在那一步。

## 目录

```
vibe-knowledge-film/
├── README.md              ← 本文件
├── SKILL.md               ← 给模型看的正文（≤ 400 行）
├── references/            ← 细节，一层深，按需读
│   ├── topic.md           ← 选题与形象
│   ├── facts.md           ← 事实、出处与版权档位
│   ├── subtitle.md        ← 字幕稿四条判据
│   ├── storyboard.md      ← 分镜表
│   ├── look.md            ← 外观与颜色语义
│   ├── render.md          ← 渲染契约与渲染器
│   └── review.md          ← 时间轴、卡点、终检
├── assets/                ← 模板与样例工程（不进上下文）
│   ├── storyboard.md / facts.csv / subtitles.json / timeline.json
│   └── example-project/   ← 一条 25.6 秒的完整样例工程
├── scripts/               ← 可执行，不进上下文
│   ├── check_film.py      ← 确定性检查器（纯标准库）
│   └── render_film.py     ← 渲染器：截图、拼图、编码
└── selftest.py            ← 包结构自检
```

## 工程目录契约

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
25.6 秒样例，7 镜、纯代码画的画面、自己编的示意数值。

## 命令

```bash
# 包结构自检（改了包就跑）
python3 Demos/examples/vibe-knowledge-film/selftest.py

# 检查工程：施工图 ↔ 渲染代码是否对得上，指标是否达标
python3 Demos/examples/vibe-knowledge-film/scripts/check_film.py <工程目录>

# 渲染：顺序是死的——检查图 → 确定性 → 全片
python3 Demos/examples/vibe-knowledge-film/scripts/render_film.py <工程目录> --sheet 3 8 15 22
python3 Demos/examples/vibe-knowledge-film/scripts/render_film.py <工程目录> --stills 5.9 18.1
python3 Demos/examples/vibe-knowledge-film/scripts/render_film.py <工程目录> --motion 8.2 10.6
python3 Demos/examples/vibe-knowledge-film/scripts/render_film.py <工程目录> --det
python3 Demos/examples/vibe-knowledge-film/scripts/render_film.py <工程目录> --clip 0 12
python3 Demos/examples/vibe-knowledge-film/scripts/render_film.py <工程目录> --jobs 4
```

两个脚本退出码都是 0/1，stdout 是 JSON，诊断走 stderr。

渲染器的输出都在 `<工程目录>/out/`（帧序列、检查图、成片）。这个目录是渲染产物，
不要提交进仓库。

## 依赖

- **必需**：Python 3.13（只用标准库跑检查器与自检）、系统装了 Chrome（渲染器默认驱动）。
- **可选**：`playwright`（没有 Chrome 时的备选驱动）。
- **可选**：`ffmpeg`（拼联络表与编码成片）。

```bash
# 没有 Chrome 时
uv add --project Demos playwright && cd Demos && uv run playwright install chromium
```

## 未验事项

- 两个脚本只在**包内自带的样例工程**上跑过，尚未在真实章节上验证（真实章节的
  验证随该章节的制作一起进行）。
- `render_film.py` 默认用 Chrome 无头命令行截图；仓库教程里的参考实现用的是 ego lite，
  两者都要求先把视口钉死——本包用窗口尺寸 + 隐藏滚动条实现钉死，**未在多种浏览器上交叉验证**。
- 确定性检查（`--det`）是**同机同版本**比对；换机器或换浏览器版本的逐字节一致性未验证。
- 交付时如果片子要公开发布，先按 `references/facts.md` 的版权档位表核一遍来源，
  并把片子里的每一处外来素材清干净。
