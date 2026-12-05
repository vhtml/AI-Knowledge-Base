# 给技能包加一条「字幕配音」轨：把「无旁白」从片型硬定义降为默认档

> 状态：已实施（未决 1/2/3 均已定，见文末「未决事项与风险」）。
> 前序：`chore/skills-dir` 分支已把两个课程技能包迁到仓库根 `skills/`（本计划的改动落在该分支之上）。
> 本计划的两处触发：一是教程把「有人声旁白」写成片型的**排除项**，与「必要时把字幕读出来」的需求直接冲突；二是技能包只做了画面，`SKILL.md` 却承诺「事件音表（+ 合成音）」。

## Summary

**目标**：让 `skills/vibe-knowledge-film/` 在**必要时**能把字幕读出来——即新增一条可选的**旁白轨**（字幕稿 → TTS → 按时间轴对齐 → 与事件音/BGM 混音 → 成片带人声），同时把事件音与 BGM 这条声音支线补成真的。

**这次要解决的是一处「没对齐」**：本仓库教程把「有人声旁白」写成了片型的**排除项**（`01-片型解剖.md:47`「有人声就不是它了」），而需求要的恰恰是这个。所以本计划的核心不是「加个 TTS」，而是**把口径从「单档」改成「两档」**：默认档仍是这个片型（无旁白），新增「旁白档」作为同一技能的扩展档，并说清旁白档下哪些判据必须跟着换。

**范围**：三块——① 教程侧口径降级与分叉；② 技能包新增旁白轨 + 事件音 + 混音；③ 自检与口径契约同步。约 8 个新文件 + 16 个改动文件。

**关键设计决定**：

1. **「无旁白」从片型硬定义降级为「默认档」**，不是删掉也不是加个例外。片型定义改写为「默认无人声；旁白档另立判据」，并在 `01-片型解剖.md` 的对照表与规矩 5 处标注档位。
2. **旁白稿 = 字幕稿**（同一份 `subtitles.json` 的 `text`），不是另写一份稿——否则又多一个信息通道要同步。TTS 前**必须剥离 `{金色}{青色}{玫红}` 染色标记**，否则会念出「金色」。默认只念 `kind == "line"`，片名卡与结尾卡不念。
3. **TTS 引擎分三层可插拔**，默认用 **macOS `say`（`Tingting` 中文声线）**：离线、零依赖、系统自带。其后是用户自带音频（真人录音，最稳），再后是 OpenAI 兼容端点的 `/v1/audio/speech`（仓库已有 `LLM_BASE_URL`/`LLM_API_KEY` 配置，但该端点是否支持 TTS **未验证**，所以只作可选路径）。
4. **时间对齐是硬门禁，不是「尽量对齐」**：用 ffprobe 量每条语音实际时长，必须 ≤ 该句停留，且语速落在**朗读口径 4–6 字/秒**；超了就报错并给出具体数字（按教程的止损点哲学：这一步不过就停在这步）。允许在 0.9–1.1 倍内自动变速兜底，越界即报错。
5. **旁白档下三条判据要跟着换**（这是最容易被糊过去的地方）：停留不再是固定 3–5 秒而是「≥ 语音时长 + 留白」；语速口径从「4.4–7 字/秒（扫读）」换成「4–6 字/秒（朗读）」；信息通道从「字幕唯一」变成「声音 + 字幕双通道」，于是画面判据从「画面演示字幕」变成「画面与语音同步」。
6. **事件音用纯 ffmpeg 实现**，沿用本仓库教程自己的事件名 `noise/split/rise/merge` 与附录-B B8 模板风格；**不移植上游 `engine/audio.py` 的 numpy/scipy 合成器**——那会引入 scipy 依赖、带来第二套事件词汇（`tick/tock/thud/chord…`），与本仓库「口径单一来源」冲突。
7. **BGM 作为可选 `--bgm` 输入**（用户提供、-8dB 压低、缺省不带），保留教程「BGM 后期再配」的取舍。
8. **零新增 Python 依赖**：`skills/` 仍只用标准库 + 系统工具（ffmpeg / ffprobe / say）。

**非目标**：不移植上游 numpy/scipy 合成器与混响；不做音色克隆、变声、说话人识别；不改渲染器的画面逻辑；不打包发布。

---

## 「没对齐」诊断（本计划要修的核心矛盾）

### 教程把「无旁白」写成了排除项

| 位置 | 现在写着 | 需要变成 |
| --- | --- | --- |
| `AI/Knowledge-Film/01-片型解剖.md:47` | 有人声旁白 → 全部没有 →「**有人声就不是它了**」 | 默认档全部没有；旁白档另立判据（并说明它为什么仍是这个片型） |
| `AI/Knowledge-Film/01-片型解剖.md:129` | 规矩 5「**没有人声**，外观统一」 | 「默认没有人声，外观统一」+ 旁白档补充条款 |
| `AI/Knowledge-Film/README.md:6` | 「没有真人、没有实拍、没有旁白」 | 补「默认没有旁白；需要时可加字幕配音轨」 |
| `AI/Knowledge-Film/README.md:36` | 「无人声字幕科普」 | 「默认无人声字幕科普（可加旁白档）」 |
| `AI/Knowledge-Film/附录-A-术语表.md:8` | 片型定义含「无人声」 | 加一条「旁白档」术语，定义两档关系 |
| `AI/Knowledge-Film/04-文案即字幕.md:3` | 「**没有旁白的时候**，文案该怎么写？」 | 保留，并补「有旁白档时文案多一条约束：它同时是配音稿」 |
| `AI/Knowledge-Film/08-时间轴与卡点.md:3` | 「没有旁白，节奏靠什么撑？」 | 保留默认档说法，补旁白档下节奏多一个来源 |
| `AI/Knowledge-Film/09-声音.md` | 整章以「一句旁白都没有」为前提 | 新增一节讲旁白档（保留原有事件音/BGM 设计） |

### 技能包现在只做了一半

| 位置 | 现状 | 后果 |
| --- | --- | --- |
| `skills/vibe-knowledge-film/scripts/render_film.py` 的 `export_mp4()` | 只有 PNG 帧序列 + libx264 + yuv420p，**无音轨** | 渲出来的 mp4 是无声的 |
| `skills/vibe-knowledge-film/scripts/check_film.py` | **不校验**分镜表「声音」列 | 声音列写错没人拦 |
| `skills/vibe-knowledge-film/assets/example-project/plan/storyboard.md` | 7 镜声音列**全是「—」** | 样例工程没给声音任何示范 |
| `skills/vibe-knowledge-film/SKILL.md:36` | 第 8 步交付物写「事件音表（**+ 合成音**）」 | 承诺了管线做不到的事 |
| `skills/vibe-knowledge-film/references/look.md:25` | 声音「**完全由代码合成**」 | 同上 |

### 参照物核实结果

`https://ohmwork.linjiejim.com/learn/analog/opamp-circuits` 是**纯静默的交互式讲解页**，不是带旁白的视频：页面 HTML + `index-4btx2Jaz.js`(148KB) + `course-GuVnLuCv.js`(105KB) 三个分片里，`speechSynthesis`/`AudioContext`/`<video>`/`<audio>`/`.mp3`/`.mp4` **全部零命中**。它要的是「把这段讲解读出来」——正好对应本计划新增的**旁白档**，而不是给无声片加个背景音乐。

### 外部佐证：真实爆款确实有声音

抖音「Vibe 知识大赏」爆款的通用形态是**无旁白 + 纯器乐 BGM + 点睛音效**（"没有旁白，纯器乐 BGM…点睛音效 5~8 处"，"画面、文案、音效一起爆"）。所以事件音与 BGM 也一并补齐，但**旁白不是这个片型的标配**——它是本仓库要加的扩展档。

---

## 判据分叉表（本方案的核心内容）

| 判据 | 原生片型档（`--no-voice`） | 旁白档（**默认**） |
| --- | --- | --- |
| 信息通道 | 字幕是**唯一**通道 | 声音 + 字幕**双通道** |
| 画面判据 | 画面**演示**字幕说的事情 | 画面必须与**语音**同步（同一条字幕） |
| 句长上限 | 24 字 | 24 字**不变**（否则语音塞不进停留） |
| 停留 | 3–5 秒（固定） | **≥ 语音时长 + 留白**（跟着语音走，不能截断） |
| 语速口径 | 4.4–7 字/秒（观众**扫**读，比朗读快） | **4–6 字/秒**（真人**朗读**，`01-片型解剖.md:60` 已有出处） |
| 事件音 | 衬在语音下面 | 同，但**给人声让位**（人声在场时压低） |
| BGM | 用户提供、-8dB、后期配 | 同 |
| 成片响度 | -18 LUFS（纯合成音） | -14 LUFS（有人声） |

---

## 目标结构

```
skills/vibe-knowledge-film/
├── SKILL.md                       ← 改：description 增加「字幕配音」触发语；十步骨架第 8 步拆成 8a 事件音 / 8b 旁白
├── scripts/
│   ├── check_film.py              ← 改：加「声音列校验」与「旁白门禁」
│   ├── render_film.py             ← 改：全片渲完后接混音阶段
│   ├── voice.py                   ← 新：TTS 适配 + 时长测量 + 语速门禁 + 对齐
│   └── mix.py                     ← 新：事件音合成 + 三轨混音 + 响度统一
├── references/
│   ├── voice.md                   ← 新：旁白档的做法与判据
│   ├── look.md                    ← 改：声音规格标注档位
│   ├── render.md                  ← 改：渲染契约加混音阶段
│   ├── review.md                  ← 改：未验事项与终检项
│   └── storyboard.md              ← 改：声音列 + 旁白档约定
├── assets/example-project/        ← 改：分镜表补事件音；新增一条旁白样例
└── selftest.py                    ← 改：口径 token 增加声音/旁白相关

AI/Knowledge-Film/                 ← 改：8 处口径（见上表）+ 09-声音.md 新增旁白档一节
scripts/check_knowledge_film_notes.py  ← 改：CANON_RULES 增加旁白档口径契约
skills/README.md                   ← 改：补一句两档说明
README.md                          ← 改：技能包小节补一句
```

---

## 实施步骤

### Step 1　教程侧口径降级与分叉（先做，因为后面所有实现都挂在它上面）

1. `AI/Knowledge-Film/01-片型解剖.md`
   - 第 1 节特征表「声音」行改为：「**默认没有人声**，只有 BGM 和零星音效；旁白档另见第 9 章旁白补充条款」——**保持这一行的事实陈述为真**，旁白是可选扩展而不是这个片型的固有属性。
   - 第 2 节对照表「有人声旁白 | 全部没有 | 有人声就不是它了」改为三档：`全部没有（默认） | 旁白档可选 | 默认档有人声就不是它了；旁白档另立判据`。
   - 第 6 节规矩 5 改为「**默认没有人声**，外观统一」，并补一条规矩 9「**有旁白时，画面跟着语音走**」（对应判据分叉表第 2 行）。
2. `AI/Knowledge-Film/09-声音.md` 新增一节「## 10 · 旁白档：把字幕读出来」，写清：什么时候开这一档、旁白稿=字幕稿、染色标记必须剥离、语速/停留换朗读口径、语音时长必须装得进停留、TTS 引擎三选一、版权与平台风险（引用 `Business/Self-Media/附录-C-避坑清单.md:122` 的「AI 旁白 + 模板画面 = repetitious content」口径）。
3. `AI/Knowledge-Film/10-工程管线.md:19` 的流水线图把「混音（事件音 / BGM；可选）」改为「混音（事件音 / BGM / 旁白；可选）」，并注明各档组合。
4. `AI/Knowledge-Film/附录-A-术语表.md` 新增「旁白档」条目。
5. `AI/Knowledge-Film/README.md:6,36`、`04-文案即字幕.md:3`、`08-时间轴与卡点.md:3` 按上表微调措辞。
6. `AI/Knowledge-Film/附录-B-模板库.md` 的 B8 补一条旁白轨的混音命令变体（人声优先、事件音与人声 ducking）。

### Step 2　新增 `scripts/voice.py`（旁白生成与对齐）

职责：从 `plan/subtitles.json` 取 `kind == "line"` 的条目 → 剥染色标记 → 逐条生成语音 → ffprobe 量时长 → 过门禁 → 按 `cues[i].t` 定位输出 `out/voice/<i>.wav`。

- **TTS 后端适配层**（`--tts say|file|api`，默认 `say`）：
  - `say`：`say -v Tingting -o <tmp>.aiff "<text>"`，再 ffmpeg 转 wav（44.1kHz 单声道）；
  - `file`：读 `plan/voice/<i>.wav`（真人录音），不生成只测量；
  - `api`：POST `{LLM_BASE_URL}/audio/speech`（OpenAI 兼容），读 `LLM_API_KEY` 同款环境变量；**该端点是否支持 TTS 未验证**，失败时明确报「端点不支持 /audio/speech，请改用 --tts say 或 --tts file」，不静默降级。
- **门禁**（`--strict` 默认开）：
  - 语音时长 ≤ 该句停留 `hold` → 否则报「第 N 句语音 X.XXs，装不进 Y.YYs 停留」。
  - 语速 = 字数 / 语音时长，必须落在 **4–6 字/秒** → 否则报具体字/秒。
  - 允许 0.9–1.1 倍 `atempo` 兜底，且变速后仍要过语速门禁；越界即报错。
  - 字数按**剥离标记后**的中文字符计（数字与符号各算 0.5 字，与教程语速口径一致）。
- 输出：`out/voice/manifest.json`（每条的 text / 时长 / 字数 / 语速 / 起始时刻 / 文件名），供 `mix.py` 与 `check_film.py` 共用。

### Step 3　新增 `scripts/mix.py`（事件音合成 + 三轨混音）

职责：读 `plan/storyboard.md` 的「声音」列与 `out/voice/manifest.json` → 合成事件音 → 混三轨 → 出带音轨成片。

- **事件音合成**（纯 ffmpeg，沿用附录-B B8 模板）：事件名 → 音源的映射表，取自 `09-声音.md` 的四种用法与附录-D 的实际取值：

  | 事件名 | 语义 | 合成 | 依据 |
  | --- | --- | --- | --- |
  | `noise` | 画面在抖/噪 | `anoisesrc` + 带通 + 短衰减 | 附录-D 镜 1（抖动的波形） |
  | `split` | 一次变化 | `sine` 中频短音（520Hz/0.14s，附录-B B8 原值） | `09-声音.md`「一次变化 = 一声短音（中频）」 |
  | `rise` | 推拉 | `aevalsrc` 频率上滑 | `09-声音.md`「推拉 = 上滑音」 |
  | `merge` | 落定 | `sine` 低音（95Hz）+ 快衰减 | `09-声音.md`「落定 = 低音」 |
  | 空 | 提问/不画那镜 | **不出声** | `09-声音.md`「提问那镜确实不出声」 |

- **混音**：人声（旁白）优先 → 事件音 → BGM（可选，`--bgm`，-8dB）；有人声时事件音与 BGM 各自再压 6dB 让位；响度统一用 `loudnorm`（有旁白 -14 LUFS / 无旁白 -18 LUFS），成片 `aac 192k` + 48kHz。
- **确定性**：同一份输入必须产出逐字节一致的音轨——事件音用固定频率与固定包络，不用随机噪声源（`anoisesrc` 要带固定 seed，否则每次不同 → 与教程「逐帧可复现」的纪律冲突，**这一条必须在实现时解决**）。

### Step 4　`render_film.py` 接入混音阶段

- 新增参数：`--no-voice`（**显式关掉旁白**，产出原生片型形态）、`--tts <say|file|api>`、`--bgm <文件>`、`--mix-only`（只做混音不重渲画面）。
- 全片路径：现有 `render_frames()` → `export_mp4()` 之后，若有声音内容则调 `voice.py` + `mix.py` 产出 `out/final.mp4`；**旁白默认开**，带 `--no-voice` 时跳过 `voice.py` 只做事件音/BGM。
- `film.mp4` 保留为无声底版，`final.mp4` 为带音轨成片——与上游「raw.mp4 / final.mp4」的分工一致。

### Step 5　`check_film.py` 加两道门禁

- **声音列校验**：`storyboard.md` 的「声音」列取值必须是 `{noise, split, rise, merge, 空}` 之一；提问/命名/结论那几镜若填了值 → 报错（「提问那镜不该出声」）。
- **旁白门禁**：调用 `voice.py` 的测量结果，校验语速 4–6 字/秒、语音装得进停留；检查 `plan/voice/` 下真人录音文件是否齐全（`--tts file` 时）。

### Step 6　技能包文档与自检同步

- `SKILL.md`：description 增加触发语「给这条片子加旁白」「把字幕读出来」「加配音」；同时把「不用于」补上「**口播人声讲解片**（真人出镜那种）」（区别于字幕配音）；第 8 步拆成 8a 事件音、8b 旁白档。
- `references/voice.md`（新）：旁白档完整做法与判据。
- `references/look.md:25`、`render.md`、`review.md`、`storyboard.md`：同步两档口径。
- `selftest.py`：`CANONICAL_TOKENS` 增加声音/旁白相关 token（如「4–6 字/秒」「旁白档」「事件音」），并把「教程文件缺失，跳过核对」的静默降级风险一并守住。

### Step 7　口径契约与校验器同步

- `scripts/check_knowledge_film_notes.py`：`CANON_RULES` 增加「旁白档语速口径 4–6 字/秒」等条目；`FORBIDDEN_PHRASES` 增加旧的单档表述残留检测（如把「有人声就不是它了」写成硬排除时会被检出）。

### Step 8　样例工程补齐

- `assets/example-project/plan/storyboard.md`：7 镜补上事件音（镜 3 折起→`split`，镜 6 摊开→`rise`，镜 7 落定→`merge`；提问/片名镜留空）。
- `assets/example-project/plan/subtitles.json`：留一档默认（不念），另在 `references/voice.md` 里给出一份「开了旁白档」的示例说明。

### Step 9　验证

---

## 逐文件改动清单

| 文件 | 动作 | 要点 |
| --- | --- | --- |
| `AI/Knowledge-Film/01-片型解剖.md` | 改 | 特征表、对照表、规矩 5、新增规矩 9 |
| `AI/Knowledge-Film/09-声音.md` | 改 | 新增第 10 节「旁白档」 |
| `AI/Knowledge-Film/10-工程管线.md` | 改 | 流水线图混音阶段 |
| `AI/Knowledge-Film/附录-A-术语表.md` | 改 | 新增「旁白档」条目 |
| `AI/Knowledge-Film/附录-B-模板库.md` | 改 | B8 补旁白混音变体 |
| `AI/Knowledge-Film/README.md` | 改 | 形态描述两档化 |
| `AI/Knowledge-Film/04-文案即字幕.md` | 改 | 补「有旁白档时文案多一条约束」 |
| `AI/Knowledge-Film/08-时间轴与卡点.md` | 改 | 补旁白档下节奏多一个来源 |
| `skills/vibe-knowledge-film/scripts/voice.py` | **新增** | TTS 适配 + 门禁 + 对齐 |
| `skills/vibe-knowledge-film/scripts/mix.py` | **新增** | 事件音合成 + 三轨混音 + 响度 |
| `skills/vibe-knowledge-film/scripts/render_film.py` | 改 | 接入混音阶段，新增 4 个参数 |
| `skills/vibe-knowledge-film/scripts/check_film.py` | 改 | 声音列校验 + 旁白门禁 |
| `skills/vibe-knowledge-film/references/voice.md` | **新增** | 旁白档做法与判据 |
| `skills/vibe-knowledge-film/references/{look,render,review,storyboard}.md` | 改 | 两档口径同步 |
| `skills/vibe-knowledge-film/SKILL.md` | 改 | description + 第 8 步拆两档 |
| `skills/vibe-knowledge-film/selftest.py` | 改 | 口径 token |
| `skills/vibe-knowledge-film/assets/example-project/plan/storyboard.md` | 改 | 补事件音 |
| `scripts/check_knowledge_film_notes.py` | 改 | CANON_RULES + FORBIDDEN_PHRASES |
| `skills/README.md`、根 `README.md` | 改 | 两档说明各一句 |

---

## 状态、并发、失败与恢复语义

- **并发**：旁白逐条合成可并行（`--jobs`），但**混音必须单线程串行**——ffmpeg 滤镜图对同一输入的输出必须逐字节可复现。
- **确定性**：音轨与画面同级——同一份 `plan/` 必须产出同一份 `final.mp4`。这意味着事件音**不能用随机噪声源**（`anoisesrc` 需固定 seed 或改用固定频谱合成），混音响度处理需固定 `loudnorm` 参数（两遍扫描会产生统计差异，需用固定参数单遍或写死测量值）。
- **失败与恢复**：
  - TTS 失败（端点不支持 / 声线缺失）→ 明确报错并给可选后端，不静默产出无声版。
  - 语音装不进停留 → 报错并给具体数字，**不自动截断语音**（截断=半句话，比不同步更糟）。
  - 混音失败 → 保留已渲好的 `film.mp4`，只是没有音轨，不删画面产物。
  - 任何一步失败都**不改写 `plan/` 下的源文件**。

---

## 测试与验收标准

1. **两个技能包自检通过**：`python3 skills/ai-product-manager/selftest.py`（7/7）、`python3 skills/vibe-knowledge-film/selftest.py --verbose`（全过，且**无「教程文件缺失，跳过核对」提示**）。
2. **笔记校验器通过**：`python3 scripts/check_ai_product_notes.py`、`python3 scripts/check_knowledge_film_notes.py`。
3. **默认行为不破坏**：`python3 skills/vibe-knowledge-film/scripts/check_film.py skills/vibe-knowledge-film/assets/example-project` 仍退出码 0；`render_film.py` 不带新参数时行为与现在一致。
4. **旁白档端到端跑通**：在样例工程上跑一次带旁白的混音，产出 `out/final.mp4`，且 `ffprobe` 确认**存在音轨**（`Stream #0:1: Audio: aac`）。
5. **门禁真的会拦**：构造一句超长的字幕，旁白生成必须**报错退出**并打印「语音 X.XXs 装不进 Y.YYs」；语速越界同理。
6. **可复现**：同一条命令跑两次，`final.mp4` 的音频流逐字节一致（用 `ffmpeg -i a.mp4 -map 0:a -f hash -hash sha256 -` 比对两次输出）。
7. **口径无残留**：全仓 grep 确认旧的单档硬表述已按设计改掉，且 `scripts/check_knowledge_film_notes.py` 的 `FORBIDDEN_PHRASES` 能检出回退。
8. **git 状态干净**：改动落在 `chore/skills-dir` 分支上，按「一个提交一件事」拆 3–4 次中文提交（口径降级 / 声音实现 / 校验与文档 / 样例），不 push。

---

## 不做的事

- 不移植上游 `engine/audio.py` 的 numpy/scipy 合成器（避免 scipy 依赖与第二套事件词汇）。
- 不做混响、声场、响度 LUFS 精细校准之外的母带处理。
- 不做音色克隆 / 变声 / 说话人识别。
- 不把 `plan/` 下的源文件改写；不提交任何生成音频（`out/` 已在 `.gitignore` 语义内）。
- 不改 `ai-product-manager` 技能包（本计划不涉及它）。
- 不 push、不发布。

## 未决事项与风险

- **未决 1（已定）**：旁白档的**默认 TTS 后端**。实施时用户试听后选定 **MiniMax `Chinese (Mandarin)_Gentleman`（温润男声）**，默认后端因此从 macOS `say` 改成 `minimax`；`say` 降为离线兜底，另加 `edge-tts`（免费神经声线）作第二档，`file`（真人录音）仍是最稳的一档，`api`（OpenAI 兼容端点）保留但**该端点是否支持 `/audio/speech` 仍未验证**。
  后端阶梯带来的两条新事实已写进文档：**在线 TTS 每次生成的声音都不一样**（实测同一句同一参数两次时长差 11%），所以在线 TTS 下的音轨**不逐字节可复现**；以及 MiniMax 默认倍率取 **1.2**（1.0 落在朗读区间下沿 4.0–4.9 字/秒，慢到装不进 3 秒停留）。
- **未决 2（已定）**：旁白档**默认开启**——有字幕稿就配音。原生片型（无人声）用 `--no-voice` 显式产出。于是「无旁白」不再是默认路径，而是**显式选择**；教程里「无旁白」应写成片型的原生特征与 `--no-voice` 的产出形态，而不是技能的默认行为。
- **未决 3（已定）**：样例工程的**停留要按新声线重算**。实测温润男声每句 2.3–3.2 秒，原来那版固定 3.0 秒的停留有三句装不下。样例的停留已改成 3.0–3.6 秒（照着语音实测加余量），片长 25.6s → 26.5s。**推论**：换声线、换倍率，停留都得跟着重算——这是旁白档要付的账，已写进教程与 `references/voice.md`。
- **风险 1**：把「无旁白」从硬定义降级为默认档，会让片型边界变模糊。对冲办法是判据分叉表写死——旁白档下画面必须与语音同步、信息通道变双通道，两档判据**互斥且都能自动检查**。
- **风险 2**：`loudnorm` 两遍扫描有统计差异，可能破坏「逐字节可复现」。对冲：混音用固定参数单遍 + 固定 seed 的噪声源，并在验收第 6 条实测。
- **风险 3**：`Business/Self-Media/` 已有口径「AI 旁白 + 模板画面 = repetitious content，批量生产会被判重复内容」。旁白档在**平台发布**场景下有政策风险，需在 `09-声音.md` 新节与 `references/voice.md` 各写一句提醒。
- **风险 4**：`say` 的中文声线质量与「真人朗读」的语速自然度可能不如商业 TTS，门禁里的 4–6 字/秒需要实测校准（`say` 实测 6 字 / 1.166 秒 = 5.1 字/秒，落在区间内，但长句的漂移要实测）。
- **风险 5**：在线 TTS 的语速会漂（同一句两次生成差 11%），偶发掉出 4–6 区间。对冲：`voice.py` 报出门禁并给出重跑提示（属预期行为），变速兜底的目标取「刚好进区间」（5.6 / 4.4）而不是区间中点，修得越少声音越接近原样。
