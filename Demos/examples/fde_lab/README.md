# 栖桥客服 · 企业 AI FDE 交付实验

从一个模糊要求出发，给虚构 SaaS 客户交付能人工接管的工单处理助手。八张工单、两个租户、五份版本化文档，三种建议来源共用一个审核界面。模拟工单系统将回写持久化到本机 SQLite。[八周教程与作品集要求](../../../AI/FDE/README.md)

## 离线演示

准备 Python 3.13、uv 和能运行 Vite 8 的 Node.js（建议 22.12+）及 npm。第一次安装依赖需要网络或已有包缓存。依赖就绪后，默认演练不调用外部服务。

终端一从仓库根运行：

```bash
cd Demos
uv sync
cd examples
uv run --project .. python -m fde_lab
```

终端二从仓库根运行：

```bash
cd Demos/examples/fde_lab/frontend
npm ci
npm run dev
```

打开 [工单审核台](http://localhost:5173)。API 默认使用 [本机 8000 端口](http://localhost:8000/docs)。前端通过 VITE_API_BASE 读取 API 地址；允许的本地页面来源为 localhost 或 127.0.0.1 的 5173 端口。若 uv 在已同步环境中无法启动，可从 Demos/examples 直接运行 `../.venv/bin/python -m fde_lab`。

**第一次验收约十分钟。**

1. 以 Atlas 客服身份打开 A01。选择“标准模板”，生成建议，展开 AT-EXP-2 核对入口。采用到编辑区，改写为客服自己的措辞，保存编辑。刷新仍能看到已存文字。
2. 查看审核记录，然后点“确认并回写”。状态变为已回写，历史新增一次确认。切换出去再打开，已完成工单仍可查阅。
3. 打开 A03，选择“离线模拟”，生成建议应显示没有现行资料。填上需要专员核对的问题，点击“转人工处理”。检查原始问题与附言都在。
4. 切换 Birch 身份，打开 B01。此处导出方式是归档中心下载 ZIP。换回 Atlas，面板中只出现 Atlas 的工单与原文。
5. 做故障演练时使用仍待审核的 A02。先保存编辑，再勾选“模拟超时”并生成离线建议。界面显示请求编号；在 API 终端按该编号找到同一工单。需求发现、计时和录屏时使用新的演练库，以便重复操作。

默认库位于 Demos/examples/fde_lab/logs/workbench.sqlite3。在 API 终端按 Ctrl+C 停止进程，使用下列命令关闭助手并保留原库，随后刷新页面：

```bash
# 在 Demos/examples 下执行
FDE_ASSISTANT=0 uv run --project .. python -m fde_lab
```

打开 A02，核对原先保存的文字，人工回复或转人工。恢复时停止并按默认命令启动。若此前设置 FDE_DB，开关前后须传同一路径。第七周三轮试验使用三个新库，例如启动第一轮时在命令前设 `FDE_DB=fde_lab/logs/pilot-round-1.sqlite3`，后两轮分别换成 round-2、round-3；保留旧库便于复盘。

## 真实模型与评测

只在 Demos/.env 中填入 OpenAI 兼容服务的 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL。以真实模式生成时，会把当前虚构工单和命中的本租户现行原文发给该服务。从 Demos/examples 启动：

```bash
FDE_LIVE=1 uv run --project .. python -m fde_lab
```

刷新后选择“真实模型”，用 A02 生成草稿，打开两条引用逐句核对。凭据缺失、超时、服务出错或引用不合法时，界面给出转人工原因。当前检索与模型调用只使用本包的短文档，模型不直接访问数据库或触发回写。预算有限时先完成离线链路。用下面的命令分别执行自检与固定评测：

```bash
uv run --project .. python -m fde_lab.selftest
uv run --project .. python -m fde_lab.evaluate --mode template
uv run --project .. python -m fde_lab.evaluate --mode offline
# 下列命令会对命中现行资料的样本实际调用模型
uv run --project .. python -m fde_lab.evaluate --mode live
```

真实评测可追加 `--input-rate` 和 `--output-rate`，各接一个按合同填写的每百万 token 单价，两项使用同一币种。报告另记币种、计价日期和账单核对结果。命令输出样本量、平均耗时、计价参数与日志路径；每次单独保存到 fde_lab/logs/。逐例报告列出预期引用、正文、实际引用、失败归因、耗时、用量及估算费用。离线费用为 null；真实调用缺少用量或单价时总均值也为 null。此计时只覆盖生成函数。真实模型、模板及人工的完整操作耗时按第七章另测。

## 接口与现场材料

模拟身份由服务端将固定 Bearer 令牌映射至租户。令牌 demo-atlas、demo-birch 仅供本机角色扮演，前端可以切换。实际部署需替换为客户身份系统。使用 API 文档时也可从浏览器 Network 面板复制一次实验请求查看请求头。

| 接口 | 用途 | 验收行为 |
| --- | --- | --- |
| GET /tickets、GET /tickets/{id} | 列表和含审核历史的详情 | 按身份限制；越租户详情返回 404 |
| GET /documents | 人工查证和版本核对 | 能查看本租户历史资料；建议仅使用 current 文档 |
| POST /tickets/{id}/draft | 传 mode（template、offline、live），可选 timeout_demo | 返回 text、citations、reason、trace、ms；生成不修改工单 |
| POST /tickets/{id}/review | 传 action（save、confirm、handoff）、text、当前 revision、request_id | 保存、确认回写或转人工；同一请求可重试；不同内容或过期版本冲突返回 409 |

若现场发生 409，先复制本地编辑，重新打开工单核对历史与当前版本；仍待审才继续修改。所有写入都只发生在本地模拟系统。实验沿用客户提供的预分类，权限与退款单从服务端拦截确认；迁移到实际系统时需验证上游分类质量，以及远端 API 能否提供相同的幂等保证。

- 第一周使用[三份访谈节选](../../../AI/FDE/01-现场发现.md)与[工单及文档](materials/customer.json)划定范围。
- 第二至四周可先按接口表自行实现一个读取或审核动作，再与[服务端](backend/api.py)、[检索与模型调用](backend/assistant.py)、[Vue 审核台](frontend/src/App.vue)对照。
- 第五至七周用[黄金标签](materials/gold.json)、[评测报告说明](../../../AI/FDE/05-固定评测.md)和[交叉试验记录表](../../../AI/FDE/07-试点验收.md)留存证据。固定响应演练可验证集成与故障处理。模型质量和计费须填写真实运行条件。
- 第八周用[交接与录像脚本](../../../AI/FDE/08-交接与求职.md)完成个人演示、技术复盘和作品集签收。前端交付前在 frontend 目录执行 `npm run build`。
