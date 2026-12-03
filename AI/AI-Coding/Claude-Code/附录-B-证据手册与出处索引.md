# 附录 B · 证据手册与出处索引

> 这套教程的信用全押在一件事上：**每条结论都能被追到来源，并被读者自己复核。**
> 这份附录就是那张追账表——判定规则、取证命令、按章的出处。

---

## 1. 四档置信度的判定规则

| 档 | 名称 | 什么算 | 什么不算 |
| --- | --- | --- | --- |
| **A** | 文档明示 | 官方文档某页原文直接写了 | 文档里的示例输出被当成"行为规范"（示例可能过期） |
| **B** | 契约可推 | 由公开类型声明、包清单、`--help` 输出可推出，且不需要知道内部实现 | "字段叫这个名字，所以肯定这么实现"——命名不等于实现 |
| **C** | 运行时观测 | 你自己跑出来的事件、退出码、字段 | "我跑过一次所以永远如此"——样本只有一 |
| **D** | 合理推测 | 以上都不够，只能推理 | 任何没写反证条件的 D 档 |

### 1.1 三个易错点

| 错法 | 为什么错 | 怎么改 |
| --- | --- | --- |
| 把"文档没提"当成"不存在" | 文档有取舍，未写的可能只是不重要 | 降为 D 档并写反证条件 |
| 把一次观测写成规律 | 一次运行不能覆盖分支 | 标 C，并写清观测条件（版本/平台/配置） |
| D 档不写反证 | 半年后无法判断是否过期 | 必须写"若观察到 X，则此条不成立" |

### 1.2 D 档的标准写法

```
结论：<一句话，可被证伪>
证据：<为什么只能推理>
等级：D
反证：若观察到 <具体现象>，则此条不成立
```

第 1 章那条被自己推翻的例子就是示范：原推测"工具执行隔离在独立进程，以便超时整体终止"，反证条件是"若超时后仍能读到该次执行的输出"。后来文档明说"Bash 每条命令跑在独立进程"，且"超时后命令被移到后台继续"——**反证条件成立，推测作废，改写为新结论。** 这就是置信度分档的用处。

---

## 2. 取证命令清单

| 命令 | 能证什么 | 前提 |
| --- | --- | --- |
| `npm pack @anthropic-ai/claude-code@<v> --dry-run --json` | 该版本主包发了哪些文件（形态考古） | 联网 |
| `npm view @anthropic-ai/claude-code@<v> optionalDependencies --json` | 是否已拆成平台原生包 | 联网 |
| `npm view @anthropic-ai/claude-code dist-tags --json` | latest / stable 是否同号 | 联网 |
| `tar -xzOf <tgz> package/sdk-tools.d.ts \| grep -c '^export interface .*Input'` | 公开工具契约的规模 | 已 `npm pack` |
| `claude --version`、`claude --help` | 本地安装的版本与 flag 面 | 已安装 |
| `claude -p "..." --output-format json` | 单次结果、成本、会话元数据 | 已登录，会计费 |
| `claude -p "..." --output-format stream-json --verbose` | 事件顺序（第 2 章九步表的事实版） | 同上 |
| `claude -p "..." --resume <session_id>` | 会话可被外部接续 | 同上 |
| `/status`（会话内） | 实际加载的配置来源 | 已安装 |
| `/context all`（会话内） | 上下文分项与 Memory files | 已安装 |
| `/rewind`（会话内） | 检查点与手工压缩动作 | 已安装 |
| `/mcp`（会话内） | MCP 服务器状态与工具名 | 已安装 |
| `claude --debug -p ...` | 钩子与工具的执行细节 | 已安装 |

> 三条使用纪律：**能离线不联网；能跑一次不跑十次；跑之前想清楚这次要证哪一句话。**

---

## 3. 按章的出处索引

| 章 | 关键结论 | 出处 | 等级 |
| --- | --- | --- | --- |
| 01 | 不开源、条款禁逆向、发布形态演变 | 包 `LICENSE.md`；`package.json`；Anthropic Commercial Terms D.4(b) | A |
| 02 | harness 定义、三段生命周期、JSONL 落盘 | `/en/how-claude-code-works`、`/en/settings`、`/en/permissions` | A |
| 03 | 工具清单与权限列、Glob/Grep 映射为 Bash、退出码语义 | `/en/tools-reference`、`/en/how-claude-code-works` | A |
| 04 | 规则语法、判定顺序、六种模式、受保护路径 | `/en/permissions`、`/en/permission-modes`、`/en/settings` | A |
| 05 | 记忆分层与拼接、自动压缩、`compact_boundary` | `/en/memory`、`/en/hooks`、`/en/sub-agents`、`/en/how-claude-code-works` | A |
| 06 | 事件全集、退出码三分语义、判决矩阵 | `/en/hooks` | A |
| 07 | 子代理 frontmatter、fresh 与 fork、并发与落盘 | `/en/sub-agents`、`/en/how-claude-code-works` | A |
| 08 | 命名空间、传输、工具搜索、OAuth 限制 | `/en/mcp`、`/en/permissions` | A |
| 09 | 六种扩展的加载时机、技能 frontmatter、插件命名空间 | `/en/features-overview`、`/en/skills`、`/en/output-styles` | A |
| 10 | 输出三档、事件流、接续 flag、`--bare` | `/en/headless`、`/en/cli-reference`、`/en/agent-sdk/overview` | A |
| 11 | statusline、OTel 指标与 span、预算、检查点 | `/en/statusline`、`/en/monitoring-usage`、`/en/costs`、`/en/checkpointing` | A |
| 12 | 三栏工程判断 | 前 11 章证据综合 | D |

> 引用形式统一写**站点路径**而不是带日期的完整 URL：文档站内容随版本更新，写死 URL 反而会误导。需要看原文时，拼上 `https://code.claude.com` 即可。

---

## 4. 出处形态说明（读文档前先知道这些）

| 事项 | 说明 |
| --- | --- |
| **站点迁移** | 文档已从 `docs.claude.com/en/docs/claude-code/*` 迁到 `code.claude.com/docs/en/*`；旧地址会重定向 |
| **`.md` 变体** | 每一页都有纯 Markdown 版本（在页面路径后加 `.md`），适合检索与引用 |
| **全量索引** | `https://code.claude.com/docs/llms.txt` 列出所有页面，是查"有没有这篇"的最快入口 |
| **内容随版本漂移** | 文档里常出现"requires Claude Code vX"这类版本门槛；引用前先核对版本 |
| **文档不是规范** | 文档描述的是"当前实现"，不是承诺；与实测冲突时，以实测为准并标 C |

---

## 5. 三条禁令

| 禁令 | 原因 |
| --- | --- |
| **不做逆向** | 发布物许可证 + 商业条款 D.4(b) 禁止 reverse engineer |
| **不提交第三方产物** | 版权与可维护性；需要时让读者自己取 |
| **不伪造命令输出** | 引用的输出要么来自文档原文，要么标注"示意"；这条一破，全书信用归零 |

---

## 6. 怎么用这份附录

- 想复核某章结论 → 查第 3 节，找到页面，再按第 2 节选一条命令
- 想更新全书 → 先按第 4 节核对版本门槛，再逐章改"证据与置信度"表
- 想判断"这条能不能信" → 回到第 1 节：它属于哪一档，反证条件是什么
