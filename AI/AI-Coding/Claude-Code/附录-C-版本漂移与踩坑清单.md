# 附录 C · 版本漂移与踩坑清单

> 这套教程锚定 **`@anthropic-ai/claude-code@2.1.335`**，核对时点 **2026-12**。
> 它迭代很快，所以这份附录有两个用途：**记录已经变了的东西**，以及**教你怎么自己更新这张表**。

---

## 1. 发布形态时间线（都能用 `npm pack --dry-run` 复核）

| 版本 | 主包关键文件 | 解包体积 | 结论 |
| --- | --- | --- | --- |
| `1.0.88` | `cli.js`（约 9.1 MB）、`sdk.mjs`（约 124 KB）、`vendor/ripgrep/*`、`yoga.wasm` | 约 78 MB | 自包含 Node 程序 + 内置搜索二进制 |
| `2.0.0` | `cli.js`（约 9.4 MB）、`sdk.mjs`（约 511 KB）、`sdk.d.ts`、`sdk-tools.d.ts` | 约 78 MB | 同形态；**类型契约显著变厚** |
| `2.1.100` | 仍带 `cli.js` | — | 压缩主程序还在 |
| **`2.1.335`** | `cli-wrapper.cjs`（约 10.7 KB）、`install.cjs`（约 14.4 KB）、`sdk-tools.d.ts`（约 182 KB）、`bin/claude.exe`（约 500 B）、8 个平台包 | 约 210 KB | **JS 主程序消失**；程序改为平台原生二进制 |

> 这一栏是第 1 章论点的直接来源：**"读打包产物"这条路不是被禁止了，是技术上先失效了。**

另：核对时 `dist-tags` 为 `latest=2.1.335`、`stable=2.1.332`、`next=2.1.335`。**latest 与 stable 不同号是常态**，写教程时应同时标出。

---

## 2. 工具面：从 17 个输入类型到 44 个

| 版本 | `sdk-tools.d.ts` 的 `XxxInput` 数量 | 新增方向 |
| --- | --- | --- |
| `2.0.0` | 17 | 文件、搜索、执行、Web、待办、子代理、MCP 资源 |
| `2.1.335` | 44 | 计划模式、任务系统、worktree、定时任务、监控、反馈、产物发布、跨会话消息 |

**踩坑**：工具名是权限规则的键。工具一改名或退场，写进去的规则会**静默失效**（不报错，只是不再匹配）。已知的形态变化：

| 变化 | 影响 | 来源 |
| --- | --- | --- |
| `TodoWrite` 默认被 `TaskCreate` / `TaskGet` / `TaskList` / `TaskUpdate` 取代 | 针对 `TodoWrite` 的规则可能不再命中 | tools reference |
| `TodoWrite` 可用 `CLAUDE_CODE_ENABLE_TASKS=0` 换回 | 旧规则要重新验证 | 同上 |
| `TaskOutput` 在 **v2.1.277 移除** | 背景任务输出改用 `Read` 读文件 | 同上 |
| `BashOutput` 在经典 17 工具集里很显眼，后来后台任务改为"文件路径 + 读取" | 依赖 `BashOutput` 的经验可能过时 | 同上 |

---

## 3. 权限与模式漂移

| 变化 | 说明 | 版本标注 |
| --- | --- | --- |
| 模式从 4 种扩到 6 种 | 新增 `auto`（分类器代判）与 `dontAsk`（该问就拒） | 文档当前态 |
| `auto` 成为交互会话的默认起始模式 | 影响"新会话为什么不再弹窗"的直觉 | v2.1.283+ |
| `permissions.defaultMode` 的 `auto`/`bypassPermissions` 不从项目/本地设置生效 | 写在仓库里以为团队生效，其实不生效 | `bypassPermissions` 自 v2.1.257 起 |
| 规则语法两种写法并存 | 文档同时出现 `Bash(ls:*)` 与 `Bash(ls *)`；**以当前文档示例为准**，别照抄老文章 | 当前态 |
| `Edit(*)` / `Write(*)` / `NotebookEdit(*)` 的语义变化 | v2.1.317 之前被当成 bare name；之后受工作目录限制 | v2.1.317 |
| 输入重定向 `< file` 的目标开始被检查 | 之前只看输出重定向 | v2.1.257+ |
| `tee` 目标开始被检查 | 之前可绕过工作目录 | v2.1.269+ |
| 新增 `permissions.blockReadsOutsideWorkingDirectories` / `blockWritesOutsideWorkingDirectories` | 从"允许清单"转向"封堵" | v2.1.257+ / v2.1.314+ |

---

## 4. Hooks 事件扩张

早期只有 `PreToolUse` / `PostToolUse` / `Notification` / `UserPromptSubmit` / `Stop` / `SubagentStop` 这一小撮。当前事件表已经扩到三十余个，其中包括：

| 新增事件 | 用途 | 备注 |
| --- | --- | --- |
| `PostCompact` | 压缩完成后 | 与 `PreCompact` 成对 |
| `PreModelSwitch` | 模型切换前，可阻断 | 顺序型事件 |
| `PostModelSwitch` | 模型切换后 | 异步型 |
| `PostToolUseFailure` | 工具失败后 | 与 `PostToolUse` 分开 |
| `PostToolBatch` | 一批并行工具调用全部完成后 | 批量视角 |
| `PermissionDenied` | auto 模式拒绝后 | 可用 `retry: true` 告知可重试 |
| `InstructionsLoaded` | CLAUDE.md / rules 加载时 | 可观测记忆加载 |
| `FileChanged` / `CwdChanged` / `DirectoryAdded` | 环境变化 | 反应式集成（如 direnv） |

**踩坑**：钩子的"能不能阻断"按事件不同而不同。同一个退出码 2，在某些事件是阻断，在某些事件只是报错——**写钩子前必须查"Exit code 2 behavior per event"。**

---

## 5. 版本门槛速查（写规则/写钩子前先对一眼）

| 能力 | 最低版本 |
| --- | --- |
| 并发子代理上限的环境变量 | v2.1.217+ |
| 子代理 `maxTurns` 的"部分结果"标记 | v2.1.246+ |
| `--restricted` 启动 | v2.1.248+ |
| 输入重定向目标检查、`blockReadsOutsideWorkingDirectories` | v2.1.257+ |
| `tee` 目标检查 | v2.1.269+ |
| `TaskOutput` 移除 | v2.1.277 |
| auto 模式成为交互会话默认起始模式 | v2.1.283+ |
| 后台命令时间限制（当前形态） | v2.1.285+ / v2.1.288 |
| 子代理 `autoCompactWindow` | v2.1.296+ |
| 子代理名字跨重启保留 | v2.1.299+ |
| `blockWritesOutsideWorkingDirectories` | v2.1.314+ |
| `Edit(*)` 等工作目录限制语义 | v2.1.317+ |

---

## 6. 文档站的坑

| 坑 | 说明 | 解法 |
| --- | --- | --- |
| 站点迁移 | 旧地址 `docs.claude.com/en/docs/claude-code/*` 已迁到 `code.claude.com/docs/en/*` | 用新域名；旧链接会重定向 |
| 版本提示散落各处 | 页面里常夹着"requires vX"，不读会以为所有版本都一样 | 引用前搜 `v2.1` |
| 页面改版 | 标题层级、锚点会变，深链可能失效 | 引用页面路径，别引用锚点 |
| 纯文本变体 | 每页有 `.md` 版本，适合检索 | 在路径后加 `.md` |
| 索引 | `llms.txt` 列出所有页面 | 查"有没有这篇"先用它 |

---

## 7. 怎么自己更新这张表

三步，每步都能独立做：

```bash
# 1. 看发布形态有没有变（主包文件清单是最敏感的信号）
npm pack @anthropic-ai/claude-code@latest --dry-run --json | jq '.[0].files[].path'

# 2. 看公开契约规模有没有变（工具面扩张 = 权限规则要复审）
npm pack @anthropic-ai/claude-code@latest --pack-destination /tmp >/dev/null
tar -xzOf /tmp/anthropic-ai-claude-code-*.tgz package/sdk-tools.d.ts \
  | grep -c '^export interface .*Input'

# 3. 看事件表有没有加（钩子事件 = 运维策略要复审）
curl -sL https://code.claude.com/docs/en/hooks.md | grep -E '^\| `[A-Z][A-Za-z]+` \|'
```

三条都变了，就说明该重读第 3、4、6 章；只变第 2 条，通常只需要更新第 3 章与本章第 2 节。

---

## 8. 一条经验

> **在这个产品上，"过时"不是慢慢发生的，是某次 `latest` 一升就发生的。**
> 所以本书所有事实都带版本锚点——**不是严谨癖，是唯一的止损方式。**
