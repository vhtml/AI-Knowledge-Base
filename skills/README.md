# skills · 本仓库自产的技能包

这个目录装**仓库自产的 Skill 包**——会被 Agent 按 frontmatter 自动触发、直接执行的产物。

判据只有一条：**这个目录里的 `SKILL.md` 会被 Agent 加载吗？会 → 放这里。**

---

## 这里放什么

| 目录 | 是什么 | 谁用 |
| --- | --- | --- |
| `skills/<包名>/` | 仓库自产的 Skill 包：一份 `SKILL.md` + `references/` 细节 + `selftest.py` | Agent 加载执行 |
| `AI/Skill/` | 「怎么写 skill」的**教程笔记**——原理、触发设计、打包分发 | 人读 |
| `Demos/examples/` | 读者跑得起来的**教学材料**——教程实验、最小样例、毕业作品 | 人跑 |

## 和 `Demos/examples/` 的边界

两者都可能有 `SKILL.md`，但用途不同：

- `Demos/examples/skill_lab/`、`Demos/examples/skills/` 里的 skill 是**教学产物**：
  最小样例、七天教程实验、毕业作品（`capstone/kb-note-writer`）。它们服务于课程本身，
  **留在 `Demos/examples/`**。
- `skills/` 里的 skill 是**仓库对外提供的技能**：从某门课程提炼出来、可被直接安装使用。

一句话：`Demos/examples/` 的读者是**人**，判据是「读者会不会去跑它」；
`skills/` 的读者是**Agent**，判据是「Agent 会不会加载它」。

---

## 包索引

| 包 | 来源教程 | 一句话 | 自检 |
| --- | --- | --- | --- |
| [`ai-product-manager/`](ai-product-manager/) | [`AI/AI-Product/`](../AI/AI-Product/README.md) | 六步判断流水线：三层筛选 → 判据打分 → 单位经济 → 范围形态 → 红线核查 → 给结论 | `python3 skills/ai-product-manager/selftest.py` |
| [`vibe-knowledge-film/`](vibe-knowledge-film/) | [`AI/Knowledge-Film/`](../AI/Knowledge-Film/README.md) | 把抽象概念做成可复现的知识短片：十步施工图 + 逐帧渲染 + 声音（默认把字幕读出来配旁白） | `python3 skills/vibe-knowledge-film/selftest.py --verbose` |

### 声音的两条档位

`vibe-knowledge-film` 有两种声音形态，判据不同：

| 档位 | 声音 | 怎么出 |
| --- | --- | --- |
| **旁白档（默认）** | 字幕被读出来 + 事件音 +（可选）BGM | 默认就是它 |
| **原生片型档** | 只有事件音，无人声 | `--no-voice` |

旁白档不是给无声片加配音，是**换一套时间账**：语速按朗读算（4–6 字/秒），
停留由语音时长顶死（装不进就报错，不截断），画面必须与语音同步。
详见 [`skills/vibe-knowledge-film/references/voice.md`](vibe-knowledge-film/references/voice.md)。

---

## 怎么装

仓库是源，机器上是软链——编辑仓库即生效，仓库里不存运行时状态。

```bash
# 仓库根目录执行
ln -s "$(pwd)/skills/ai-product-manager"  ~/.agents/skills/ai-product-manager
ln -s "$(pwd)/skills/vibe-knowledge-film" ~/.agents/skills/vibe-knowledge-film
```

装完确认软链指向：

```bash
ls -la ~/.agents/skills/ai-product-manager ~/.agents/skills/vibe-knowledge-film
```

> **技能在下个会话生效**，不需要重启运行时。
> 下个会话用 `skill({ name: "<包名>" })` 验证能被识别。

---

## 依赖

两个包**只用标准库**，在仓库根用裸 `python3` 跑，不依赖 `Demos/` 的 uv 环境：

```bash
python3 skills/ai-product-manager/selftest.py
python3 skills/vibe-knowledge-film/selftest.py --verbose
```

`vibe-knowledge-film` 的渲染器另需系统装 **Chrome**（可选 `ffmpeg` 编码成片、
可选 `playwright` 作备选驱动）——那是渲染成片的外部依赖，跟包本身的结构无关。

---

## 新增一个技能包

放进这个目录之前先过一遍这张清单：

- [ ] 目录名 = frontmatter 的 `name`（Agent 按名字匹配，错了就永远触发不到）
- [ ] `description` 具体到**触发场景**，写清「什么时候用、什么时候不用」
- [ ] 带一份 README：怎么装、怎么用、和哪门教程对应
- [ ] 细节用 `references/` 分流，`SKILL.md` 正文控制在 400 行内（渐进式披露）
- [ ] 配 `selftest.py`：frontmatter、正文行数、references 齐全、相对链接、代码围栏、
      **口径与教程是否分叉**
- [ ] 只依赖标准库；需要第三方依赖时，在包内 README 写清依赖与安装方式
- [ ] 不把运行时状态（`.env`、渲染产物、日志）提交进仓库
