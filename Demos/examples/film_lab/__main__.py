"""把两期同口径数据或一次程序执行写成可检查、可逐帧定位的教学工程。"""
from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXAMPLE = ROOT / "skills/vibe-knowledge-film/assets/example-project/film"


def finance(row: dict) -> tuple[str, list[str], list[str], dict]:
    for key in ("period", "previous", "current", "unit", "source"):
        if key not in row or row[key] in ("", None):
            raise ValueError(f"输入缺少 {key}")
    if row["unit"] != "万元":
        raise ValueError("单位必须为万元；先按同一口径换算两期")
    a, b = row["previous"], row["current"]
    if any(type(v) is not int or not 0 <= v <= 200 for v in (a, b)):
        raise ValueError("本练习固定纵轴为零至二百万元，输入须为范围内整数")
    change = "增加" if b >= a else "减少"
    texts = [
        f'{row["period"]}收入对照',
        "两根柱子代表同一家门店相邻两期收入",
        f"上期门店收入合计为{a}万元，先定下基准",
        f"本期同一口径下的收入合计为{b}万元",
        f"两期相减，本期收入净{change}了{abs(b-a)}万元",
        "比较两期时，两根柱子共用同一把尺",
        f'{row["period"]}收入对照',
    ]
    notes = ["", "", "", "", "", "纵轴 0–200 万元", row["source"]]
    return "finance", texts, notes, row


def trace(values: list[int]) -> tuple[str, list[str], list[str], dict]:
    if len(values) != 3 or any(type(v) is not int or not 0 <= v <= 9 for v in values):
        raise ValueError("本练习输入三个个位非负整数")
    total = 0
    steps = []
    for value in values:
        before = total
        total += value
        steps.append({"value": value, "before": before, "after": total})
    texts = ["累加器怎样记住结果", "从零开始，把每次更新的结果存进总数"]
    texts.extend(f"取出数字{step['value']}，总数从{step['before']}更新为{step['after']}" for step in steps)
    texts.extend(["遍历结束以后，返回累加器的最终结果", "累加器怎样记住结果"])
    notes = ["", "", "", "", "", f"返回值 {total}", "输入数组 · 逐步执行记录"]
    return "trace", texts, notes, {"values": values, "steps": steps}


def encode(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def build(folder: Path, case: str, texts: list[str], notes: list[str], data: dict) -> None:
    """时间轴与字幕从同一组镜头产生，旁白直接读课程渲染器的字幕输入。"""
    film = folder / "film"
    plan = folder / "plan"
    film.mkdir()
    plan.mkdir()
    starts = [1.5, 4.5, 7.5, 10.5, 13.5, 18.6, 21.6]
    holds = [3.0] * 7
    if case == "finance":
        starts = [1.5, 4.5, 7.6, 11.4, 14.9, 20.5, 23.7]
        holds = [3.0, 3.1, 3.8, 3.5, 3.5, 3.2, 3.0]
    duration = round(starts[-1] + holds[-1], 1)
    cues = []
    scenes = []
    for i, (start, text, note) in enumerate(zip(starts, texts, notes, strict=True)):
        kind = "title" if i == 0 else "closing" if i == 6 else "line"
        cues.append(dict(t=start, hold=holds[i], text=text, kind=kind, note=note))
        scenes.append(dict(t0=0 if i == 0 else start,
                           t1=starts[i+1] if i < 6 else duration, name=text, fn="drawLesson"))
    (plan / "subtitles.json").write_text(encode({"cues": cues}))
    (plan / "timeline.json").write_text(encode({"scenes": scenes}))
    board = ["| 镜 | 字幕 | 画法 | 屏上是什么 | 它在干什么 | 小字 | 观众明白了什么 | 声音 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    actions = (["出现共用坐标轴", "标出两期柱位", "上期柱长到目标", "本期柱长到目标",
                "显示带符号的差额", "保持两柱供复核", "收回图表"]
               if case == "finance" else
               ["出现标题", "高亮初始化行", "读入首项并更新", "读入次项并更新",
                "读入末项并更新", "高亮返回行", "收回状态表"])
    for i, cue in enumerate(cues):
        style = "不画" if i in (0, 6) else "对照比较" if case == "finance" else "时间推进"
        sound = "rise" if i == 3 else ""
        board.append(f"| {i+1} | {cue['text']} | {style} | "
                     f"{'收入柱图' if case == 'finance' else '代码与累加器'} | {actions[i]} | "
                     f"{cue['note']} | {cue['text']} | {sound} |")
    (plan / "storyboard.md").write_text("\n".join(board) + "\n")
    with (plan / "facts.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["事实", "上屏的值", "类型", "出处", "上屏？"])
        if case == "finance":
            facts = [("上期收入", data["previous"]), ("本期收入", data["current"]),
                     ("差额绝对值", abs(data["current"]-data["previous"])),
                     ("坐标轴起点", 0), ("坐标轴终点", 200)]
        else:
            facts = [(f"第{i+1}步 {key}", value) for i, step in enumerate(data["steps"])
                     for key, value in step.items()]
        for name, value in facts:
            writer.writerow([name, value, "示意", data.get("source", "运行输入数组所得的累加轨迹"), "是"])
    html = (EXAMPLE / "index.html").read_text()
    (film / "index.html").write_text(re.sub(r"<title>.*?</title>", "<title>动画专题实验</title>", html))
    source = (EXAMPLE / "film.js").read_text()
    source = re.sub(r"DUR: [\d.]+", f"DUR: {duration}", source, count=1)
    for key, rows in [("SUBS", cues), ("SCENES", scenes)]:
        source, count = re.subn(rf"const {key} = \[.*?\];",
                                lambda _: f"const {key} = {encode(rows)};", source, count=1, flags=re.S)
        if not count:
            raise ValueError(f"教学引擎缺少 {key}")
    (film / "film.js").write_text(source)
    (film / "scenes.js").write_text("const lesson = " + encode(data) + ";\n" +
                                    (HERE / f"{case}.js").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["finance", "trace"])
    parser.add_argument("name", help="新建的 sandbox 子目录名")
    parser.add_argument("--input", type=Path, default=HERE / "periods.json")
    parser.add_argument("--period", type=int, choices=[1, 2], default=1)
    parser.add_argument("--values", type=int, nargs=3, default=[2, 5, 1])
    args = parser.parse_args()
    sandbox = ROOT / "sandbox"
    target = sandbox / args.name
    if not args.name or Path(args.name).name != args.name or target.exists():
        parser.error("请为本次输入选用新的单级试玩目录名")
    try:
        case = (finance(json.loads(args.input.read_text())[args.period-1])
                if args.case == "finance" else trace(args.values))
        with tempfile.TemporaryDirectory(dir=sandbox) as work:
            project = Path(work) / "project"
            project.mkdir()
            build(project, *case)
            project.rename(target)
    except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
        parser.error(str(exc))
    print(target)


if __name__ == "__main__":
    main()
