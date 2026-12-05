# 用输入数据重做一镜

第一次导出请先走[对折练习](../../../AI/Knowledge-Film/README.md)。本实验的三个任务分别验证数字、程序状态和数学示意。所有命令从标示的目录执行，生成的工程都在忽略跟踪的 `sandbox/`，新一期用新目录名。

## 两期门店收入

从仓库根进入 `Demos/examples`，执行以下命令。依赖装在 `Demos/`，生成工程只用 Python 标准库。

```bash
uv run --project .. python -m film_lab finance revenue-spring
uv run --project .. python -m film_lab finance revenue-summer --period 2
uv run --project .. python -m film_lab trace accumulator --values 2 5 1
```

[输入台账](periods.json)是同一门店、相邻两期、同一单位的虚构教学数据。春季从 80 升至 100 万元，夏季从 100 降至 90 万元。纵轴固定为 0–200 万元。柱子的中间高度是插值画面，字幕和标签引用实际观测值。迁移到财报时，先记录报告主体、报告期、币种、计量单位和表格页码，再把同口径数据送入模板。

返回仓库根，先定位关键帧。未安装浏览器驱动时仍可直接用浏览器打开工程下的 `film/index.html?t=15`。

```bash
cd ../..
filmtools=skills/vibe-knowledge-film/scripts
python3 "$filmtools/check_film.py" sandbox/revenue-spring
python3 "$filmtools/render_film.py" sandbox/revenue-spring --stills 15
python3 "$filmtools/render_film.py" sandbox/revenue-summer --stills 15
python3 "$filmtools/render_film.py" sandbox/accumulator --stills 8 11 14 20
```

| 读者核对 | 春季 | 夏季 |
| --- | --- | --- |
| 15 秒时的柱顶 | 80、100 | 100、90 |
| 屏上差额 | +20 万元 | −10 万元 |
| 同一时刻的字幕和待配音台词 | 净增加 20 万元 | 净减少 10 万元 |
| 核对来源 | 工程内 plan/facts.csv | 下一期自己的 plan/facts.csv |

配音稿直接取该期施工图。在 macOS 上可为每一期分别运行 `python3 "$filmtools/voice.py" sandbox/revenue-spring --tts say`（夏季换目录），生成后核对 `out/voice/manifest.json` 里的实际文本和时长。要换内容，先复制输入文件，编辑后用 `--input 路径 --period 1` 和新的工程名。去掉 current、把单位改成元、把正文录音延长到超过停留时间，分别应停在输入校验、单位校验、旁白对齐。前两项修正数据重建工程，第三项调整台词或停留时间后重新配音。

## 看得见的程序执行

画面左侧的加法对应右侧执行后的累加器。输入 2、5、1 时，8 秒看到 0 + 2 → 2，11 秒看到 2 + 5 → 7，14 秒看到 7 + 1 → 8，20 秒高亮返回行。换成 `--values 0 3 0`，三个结果应为 0、3、3。验收时遮住字幕，仅根据当前行和右侧状态说明发生了哪次赋值。

## 傅里叶毕业片的第三镜

用浏览器打开[同题关键镜头](fourier/film/index.html)，拖动时间条。镜内 0、1.6、3.2 秒对应全片 7.8、9.4、11.0 秒（末端是下一镜切入前的姿态）。开头三条路径重合为合成波，结尾自上而下为 220、550、1210 Hz。横轴均为 10 毫秒，周期数分别为 2.2、5.5、12.1；同一纵轴上振幅为 1、0.5、0.25。任选一个横坐标，三条分量的纵向偏移相加等于开始时合成波的偏移。独立完成第四镜，把频率映射到横坐标、幅度映射到柱高，再对回[毕业分镜](../../../AI/Knowledge-Film/附录-D-毕业作品分镜表.md)。

如需精确对帧，先在仓库根运行 `python3 scripts/new_sandbox.py fourier-shot --from Demos/examples/film_lab/fourier`，再运行 `python3 skills/vibe-knowledge-film/scripts/render_film.py sandbox/fourier-shot --stills 0 1.6 3.2`。这是单镜练习，静帧即可验收。

### 把同一个收入镜头搬到 Remotion

在你已有的 Remotion + TypeScript 工程中，将 [IncomeBar.tsx](IncomeBar.tsx) 复制进 src，在该工程的入口导入它导出的 Root 并传给 registerRoot。使用项目已安装的 CLI，运行 `npx remotion still src/index.ts IncomeBar spring.png --frame=30`；入口文件名不同就替换路径。75 帧的合成先留 15 帧空白，本期柱在随后 30 帧内长到目标高度。截全局第 30 帧时，镜内刚好过去 15 帧，本期柱高 100 像素；截第 45 帧时柱高 200 像素。独立练习时将 80、100 换成 100、90，对照 Canvas 夏季版。该组件复现的是柱形生长镜头。
