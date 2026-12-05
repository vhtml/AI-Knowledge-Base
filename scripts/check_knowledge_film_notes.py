#!/usr/bin/env python3
"""校验知识动画教程（`AI/Knowledge-Film/`）笔记的结构与口径。

这个脚本解决什么问题：`AI/Knowledge-Film/` 这套教程是**手工维护的长文档**，
最容易坏在三处——链接指向了不存在的文件、表格列数错位、代码围栏没闭合；
这套教程还多一类更容易坏的：**同一个口径散落在十几章里各自复述**。
停留 3–5 秒、句长 24 字、语速 4.4–7 字/秒、片名卡在片长 5%–30%、
"不画"约五分之一、卡点命中率 75%——这些数字在正文、附录、模板里反复出现，
改一处漏一处，读者就会读到两套互相打架的规矩，而且肉眼看一遍极难发现。

所以除了结构检查，这里还把"口径"钉成一张契约表：
哪些文件必须出现哪个说法，哪些旧说法一次都不许再出现。
改口径时同步改这张表和正文，是唯一能让十几章保持一致的办法。

附录-E 那份实战作业单多查一层：它有结构件（总览、提交物、止损点…），
每一步必须写全六件套，模型块必须写全五项，
总览表的十行还要和正文的十步对得上——它是读者唯一的动手入口，分叉了读者就走不下去。

它是纯只读检查：不联网、不调模型、不写任何文件，只用标准库。

用法：
    python3 scripts/check_knowledge_film_notes.py              # 在仓库根目录执行
    python3 scripts/check_knowledge_film_notes.py --verbose    # 逐项列出检查项

退出码 0 表示全部通过，1 表示有检查项失败。
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

# 被校验的教程：十二章 + 四份附录 + 索引。
# 新增章节时同步改这里——这是校验器与文档之间的唯一契约。
NOTES_DIR = Path("AI") / "Knowledge-Film"

CHAPTER_FILES = (
    "01-片型解剖.md",
    "02-形象优先.md",
    "03-事实表与出处.md",
    "04-文案即字幕.md",
    "05-分镜表.md",
    "06-两套外观.md",
    "07-渲染引擎.md",
    "08-时间轴与卡点.md",
    "09-声音.md",
    "10-工程管线.md",
    "11-终检门槛.md",
    "12-工具对照与选型.md",
)

APPENDIX_FILES = (
    "附录-A-术语表.md",
    "附录-B-模板库.md",
    "附录-C-踩坑清单.md",
    "附录-D-毕业作品分镜表.md",
    "附录-E-实战作业单.md",
)

# 实战作业单：把十二章串成十步，从选题走到渲出成片。
HOMEWORK_FILE = "附录-E-实战作业单.md"

INDEX_FILE = "README.md"

# 每章必须有的结构件。少一件，读者就会在某处找不到东西。
# 标题允许带序号（"## 7. 自查"），所以比对的是标题里含不含这个词。
REQUIRED_MARKERS = (
    "> **这篇要回答**",
    "和附录-D 施工图的对应",
    "**一句话**",
)

# 口径契约：说法 → 必须出现在哪些文件里。
# 这些是整套教程反复引用的硬约束，分散在正文、模板和终检清单里。
CANON_RULES = (
    ("字幕停留", "3–5 秒", ("01-片型解剖.md", "04-文案即字幕.md", "11-终检门槛.md")),
    ("句长上限", "24 字", ("04-文案即字幕.md", "11-终检门槛.md")),
    ("语速区间", "4.4–7 字/秒", ("01-片型解剖.md", "04-文案即字幕.md", "08-时间轴与卡点.md")),
    ("片名卡位置", "5%–30%", ("01-片型解剖.md", "04-文案即字幕.md", "08-时间轴与卡点.md", "11-终检门槛.md")),
    ("不画比例", "五分之一", ("02-形象优先.md", "05-分镜表.md")),
    ("卡点命中率", "75%", ("08-时间轴与卡点.md", "README.md")),
    ("八道门槛", "八道", ("11-终检门槛.md", "附录-A-术语表.md")),
    # 作业单必须用与教程一致的原话，否则读者照着做会踩到另一套数字。
    ("句长上限", "24 字", (HOMEWORK_FILE,)),
    ("字幕停留", "3–5 秒", (HOMEWORK_FILE,)),
    ("卡点命中率", "75%", (HOMEWORK_FILE,)),
    ("片名卡位置", "5%–30%", (HOMEWORK_FILE,)),
    ("不画比例", "五分之一", (HOMEWORK_FILE,)),
    ("画幅", "1920×1080", (HOMEWORK_FILE,)),
    ("帧率", "30fps", (HOMEWORK_FILE,)),
    # 旁白档：语速口径换了（朗读 4–6 字/秒，不是扫读的 4.4–7），
    # 这个数字散落在 09 与附录-A/01 三处，改一处不改另两处就会分叉。
    ("旁白档语速", "4–6 字/秒", ("01-片型解剖.md", "09-声音.md", "附录-A-术语表.md")),
    ("旁白档", "旁白档", ("01-片型解剖.md", "09-声音.md", "附录-A-术语表.md", "README.md")),
    # 事件音配方：四个事件名的参数与随机种子是代码的一部分（mix.py 的 EVENT_SOURCES），
    # 教程漏写一条，读者照着做的声音就跟成片对不上。
    ("事件音配方", "520Hz", ("09-声音.md",)),
    ("事件音种子", "seed=42", ("09-声音.md",)),
)

# 旧说法：改口径时留下的残渣。出现一次就说明有一处没跟着改。
FORBIDDEN_PHRASES = (
    ("6–24 秒", "片名卡按片长 5%–30%，不按固定秒数"),
    ("5%–50%", "片名卡口径是 5%–30%"),
    ("30–60 句", "2–5 分钟按每句 3.5 秒估约 30–85 句"),
    ("语速 5–7", "语速口径是 4.4–7 字/秒"),
    ("4.5–7 字/秒", "语速口径是 4.4–7 字/秒"),
    ("第 10 章的检查", "并行一致性由第 11 章终检查"),
    ("第 7 章的检查", "场景铺满由第 11 章终检查"),
    ("骨架的九步", "骨架是十步"),
    ("\ufffd", "编码损坏后的替换字符"),
    # 单遍 loudnorm 对 TTS 人声只落到 -18.7 LUFS 且不报错——命令本身不能留在模板里，
    # 照抄的人会得到一条比目标低 4 dB 的成片。
    ("loudnorm=I=-14", "响度要用量→增益→限幅的迭代链，单遍 loudnorm 静默失准"),
)

PLACEHOLDER_MARKERS = ("TODO", "待补", "待填", "FIXME", "XXX")
HEADING_PATTERN = re.compile(r"^#{2,4}\s+(.+?)\s*$", re.MULTILINE)
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
CHAPTER_REF_PATTERN = re.compile(r"第\s*(\d+)\s*章")
CUE_ROW_PATTERN = re.compile(
    r"^\|\s*(\d+)\s*\|\s*([\d.]+)s\s*\|\s*([\d.]+)s\s*\|\s*([\d.]+)s\s*\|",
    re.MULTILINE,
)

# 作业单的步骤标题：### 3.3 第 3 步 · 字幕稿
HOMEWORK_STEP_PATTERN = re.compile(r"^###\s*3\.\d+\s*第\s*(\d+)\s*步\s*·\s*(.+)$", re.MULTILINE)
# 作业总览表的首列（步号）
HOMEWORK_OVERVIEW_PATTERN = re.compile(r"^\|\s*(\d+)\s*\|", re.MULTILINE)
# 模板编号（附录-B 的 B1–B10）
HOMEWORK_TEMPLATE_PATTERN = re.compile(r"\bB(\d{1,2})\b")

# 作业单的结构件：缺一件，读者就会在某一步上不知道该做什么。
HOMEWORK_MARKERS = (
    "作业总览",
    "提交物",
    "交给模型",
    "怎么验收",
    "止损点",
    "附录-D",
    "附录-B",
)

# 每一步固定六件套，顺序不拘，但一样都不能少。
STEP_LABELS = ("**输入**", "**做法**", "**交付物**", "**验收判据**", "**交给模型**", "**止损点**")

# 「交给模型」块的固定五项：做什么、怎么给、最容易犯、怎么验收、不过怎么办。
MODEL_LABELS = ("**做什么**", "**怎么给**", "**模型最容易犯**", "**怎么验收**", "**不过怎么办**")

EXPECTED_STEPS = 10


@dataclass
class Report:
    """一次校验的结论。"""

    name: str
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def repo_root() -> Path:
    """定位仓库根目录：从本文件向上找带 AGENTS.md 的目录。"""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "AGENTS.md").is_file():
            return candidate
    return Path(__file__).resolve().parents[1]


def notes_dir() -> Path:
    """被校验的教程目录。"""
    return repo_root() / NOTES_DIR


def check_files_exist() -> Report:
    """十二章 + 四附录 + 索引都在。"""
    report = Report("文件齐全")
    base = notes_dir()
    for name in (*CHAPTER_FILES, *APPENDIX_FILES, INDEX_FILE):
        if not (base / name).is_file():
            report.problems.append(f"缺少文件：{name}")
    return report


def check_chapter_structure() -> Report:
    """每章标题带序号，且三件结构件齐全。"""
    report = Report("章节结构")
    base = notes_dir()
    for name in CHAPTER_FILES:
        path = base / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        number = name[:2]
        if not text.startswith(f"# {number} · "):
            report.problems.append(f"{name} 的首行标题应是 `# {number} · 标题`")
        for marker in REQUIRED_MARKERS:
            if marker not in text:
                report.problems.append(f"{name} 缺少「{marker}」")
    return report


def check_code_fences() -> Report:
    """代码围栏成对——没闭合会让后面整段被当成代码。"""
    report = Report("代码围栏")
    for path in sorted(notes_dir().glob("*.md")):
        fences = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip().startswith("```")]
        if len(fences) % 2 != 0:
            report.problems.append(f"{path.name} 的代码围栏数量为奇数（{len(fences)}）")
    return report


def check_relative_links() -> Report:
    """所有相对链接都指向真实存在的文件。"""
    report = Report("相对链接")
    base = notes_dir()
    for path in sorted(base.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for raw in LINK_PATTERN.findall(text):
            if raw.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = unquote(raw.split("#", 1)[0]).strip()
            if not target:
                continue
            if not (path.parent / target).exists():
                report.problems.append(f"{path.name} 指向不存在的目标：{raw}")
    return report


def check_index_covers_all() -> Report:
    """索引把十二章和四份附录都列进去了。"""
    report = Report("索引覆盖")
    index = notes_dir() / INDEX_FILE
    if not index.is_file():
        report.problems.append("缺少 README.md")
        return report
    decoded = unquote(index.read_text(encoding="utf-8"))
    for name in (*CHAPTER_FILES, *APPENDIX_FILES):
        if name not in decoded:
            report.problems.append(f"README.md 没有列出 {name}")
    return report


def check_no_placeholder_left() -> Report:
    """不留 TODO / 待补 这类占位，也不留编码损坏的替换字符。"""
    report = Report("无占位与乱码")
    for path in sorted(notes_dir().glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for marker in PLACEHOLDER_MARKERS:
            if marker in text:
                report.problems.append(f"{path.name} 残留占位符：{marker}")
        for number, line in enumerate(text.splitlines(), 1):
            if "\ufffd" in line:
                report.problems.append(f"{path.name} 第 {number} 行有编码损坏的替换字符")
    return report


def check_canon() -> Report:
    """口径契约：该出现的说法在、旧说法一次都不出现。"""
    report = Report("口径一致")
    base = notes_dir()
    for label, phrase, names in CANON_RULES:
        for name in names:
            path = base / name
            if path.is_file() and phrase not in path.read_text(encoding="utf-8"):
                report.problems.append(f"{name} 缺少{label}「{phrase}」")
    for path in sorted(base.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for phrase, reason in FORBIDDEN_PHRASES:
            if phrase in text:
                report.problems.append(f"{path.name} 残留旧口径「{phrase}」（{reason}）")
    return report


def check_chapter_refs() -> Report:
    """跨章引用都落在 1–12 之内。"""
    report = Report("章节引用")
    for path in sorted(notes_dir().glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for raw in CHAPTER_REF_PATTERN.findall(text):
            number = int(raw)
            if not 1 <= number <= len(CHAPTER_FILES):
                report.problems.append(f"{path.name} 引用了不存在的第 {number} 章")
    return report


def split_cells(line: str) -> list[str]:
    """拆一行表格的单元格。

    要同时躲开两种情况：单元格里的转义竖线 ``\\|``，以及行内代码里的竖线
    （`` `|error` `` 这种）。所以不能直接 str.split("|")。
    """
    cells: list[str] = []
    current: list[str] = []
    in_code = False
    escaped = False
    for char in line.strip():
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            current.append(char)
            escaped = True
        elif char == "`":
            in_code = not in_code
            current.append(char)
        elif char == "|" and not in_code:
            cells.append("".join(current))
            current = []
        else:
            current.append(char)
    cells.append("".join(current))
    if cells and not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return cells


def _table_problems(name: str, block: list[tuple[int, str]]) -> list[str]:
    """检查一段连续表格行的列数是否自洽。"""
    problems: list[str] = []
    widths = {number: len(split_cells(line)) for number, line in block}
    if len(set(widths.values())) > 1:
        detail = "、".join(f"第 {number} 行 {width} 列" for number, width in widths.items())
        problems.append(f"{name} 的表格列数不一致：{detail}")
    if len(block) >= 2:
        separator = split_cells(block[1][1])
        if not all(set(cell.strip()) <= set("-: ") and "-" in cell for cell in separator):
            problems.append(f"{name} 第 {block[1][0]} 行不是表格分隔行")
    return problems


def check_table_integrity() -> Report:
    """每张表的列数一致，且第二行是分隔行。"""
    report = Report("表格完整性")
    for path in sorted(notes_dir().glob("*.md")):
        in_fence = False
        block: list[tuple[int, str]] = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                if block:
                    report.problems.extend(_table_problems(path.name, block))
                    block = []
                continue
            if in_fence:
                continue
            if line.strip().startswith("|"):
                block.append((number, line))
            elif block:
                report.problems.extend(_table_problems(path.name, block))
                block = []
        if block:
            report.problems.extend(_table_problems(path.name, block))
    return report


def check_capstone_timeline() -> Report:
    """附录-D 的时间轴自洽：停留 = 止 − 起，单调不重叠，且铺满片长。

    附录-D 自称"唯一真相"——渲染代码要和它逐字一致。
    所以这张表自己先不能算错：一道减法错了，后面所有对照都会跟着错。
    """
    report = Report("毕业作品时间轴")
    path = notes_dir() / "附录-D-毕业作品分镜表.md"
    if not path.is_file():
        report.problems.append("缺少附录-D")
        return report
    text = path.read_text(encoding="utf-8")
    total_match = re.search(r"片长：([\d.]+) 秒", text)
    if not total_match:
        report.problems.append("附录-D 顶部缺少「片长：X 秒」")
        return report
    total = float(total_match.group(1))

    rows = CUE_ROW_PATTERN.findall(text)
    if not rows:
        report.problems.append("附录-D 找不到时间轴表")
        return report

    previous_end = 0.0
    for shot, start, end, hold in rows:
        start_f, end_f, hold_f = float(start), float(end), float(hold)
        if abs((end_f - start_f) - hold_f) > 0.001:
            report.problems.append(
                f"第 {shot} 镜停留对不上：{end_f} − {start_f} ≠ {hold_f}"
            )
        if start_f < previous_end - 1e-9:
            report.problems.append(f"第 {shot} 镜与前一句重叠（{start_f} < {previous_end}）")
        previous_end = end_f

    if abs(previous_end - total) > 0.001:
        report.problems.append(f"时间轴结束于 {previous_end}s，与片长 {total}s 不一致")
    return report


def homework_steps(text: str) -> list[tuple[int, str, str]]:
    """切出作业单的步骤：返回（步号，标题，该步正文）。"""
    matches = list(HOMEWORK_STEP_PATTERN.finditer(text))
    steps: list[tuple[int, str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        steps.append((int(match.group(1)), match.group(2).strip(), text[match.start():end]))
    return steps


def check_homework_structure() -> Report:
    """作业单结构：结构件齐全、十步、每步六件套、模型块五项。

    这份作业单是读者唯一的动手入口，缺一段就等于那一步没法做。
    """
    report = Report("作业单结构")
    path = notes_dir() / HOMEWORK_FILE
    if not path.is_file():
        report.problems.append("缺少实战作业单")
        return report
    text = path.read_text(encoding="utf-8")
    for marker in HOMEWORK_MARKERS:
        if marker not in text:
            report.problems.append(f"作业单缺少「{marker}」")
    steps = homework_steps(text)
    if len(steps) != EXPECTED_STEPS:
        report.problems.append(f"作业单有 {len(steps)} 个步骤，应为 {EXPECTED_STEPS} 个")
    for number, title, body in steps:
        for label in STEP_LABELS:
            if label not in body:
                report.problems.append(f"作业单第 {number} 步（{title}）缺少「{label}」")
        for label in MODEL_LABELS:
            if label not in body:
                report.problems.append(f"作业单第 {number} 步（{title}）的模型块缺少「{label}」")
    return report


def check_homework_steps() -> Report:
    """作业总览表的行，必须和正文的步骤一一对上。

    总览写十步、正文只有八步，是这类长文档最容易出的分叉。
    """
    report = Report("作业单步骤对账")
    path = notes_dir() / HOMEWORK_FILE
    if not path.is_file():
        report.problems.append("缺少实战作业单")
        return report
    text = path.read_text(encoding="utf-8")
    start = text.find("## 1. 作业总览")
    end = text.find("## 2.", start)
    overview = text[start:end] if start >= 0 and end > start else ""
    rows = [int(number) for number in HOMEWORK_OVERVIEW_PATTERN.findall(overview)]
    steps = [number for number, _, _ in homework_steps(text)]
    if rows != steps:
        report.problems.append(f"作业总览表是 {rows}，正文步骤是 {steps}，两边对不上")
    return report


def check_homework_templates() -> Report:
    """作业单引用的模板编号，必须在附录-B 里真实存在。

    模板改名或删除后，作业单还在指它，读者就会扑空。
    """
    report = Report("作业单模板引用")
    path = notes_dir() / HOMEWORK_FILE
    appendix_b = notes_dir() / "附录-B-模板库.md"
    if not path.is_file() or not appendix_b.is_file():
        report.problems.append("缺少实战作业单或附录-B")
        return report
    text = path.read_text(encoding="utf-8")
    templates = appendix_b.read_text(encoding="utf-8")
    for number in sorted({int(raw) for raw in HOMEWORK_TEMPLATE_PATTERN.findall(text)}):
        if not re.search(rf"^##\s*B{number}\s*·", templates, re.MULTILINE):
            report.problems.append(f"作业单引用了不存在的模板 B{number}")
    return report


def check_sample_duration() -> Report:
    """样例 README 的每一处时长都应与实际场景末尾和配置一致。"""
    report = Report("对折样例时长")
    package = repo_root() / "skills/vibe-knowledge-film"
    example = package / "assets/example-project"
    try:
        end = float(json.loads((example / "plan/timeline.json").read_text())["scenes"][-1]["t1"])
        config = (example / "film/film.js").read_text()
        match = re.search(r"\bDUR:\s*([\d.]+)", config)
        mentions = re.findall(r"([\d.]+) 秒(?:的完整样例工程|样例)", (package / "README.md").read_text())
        if not match or not mentions or any(float(v) != end for v in [match[1], *mentions]):
            report.problems.append(f"说明 {mentions}、CONFIG.DUR、末镜终点 {end} 应相同")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        report.problems.append(f"无法读取对折样例：{exc}")
    return report


CHECKS = (
    check_files_exist,
    check_chapter_structure,
    check_code_fences,
    check_relative_links,
    check_index_covers_all,
    check_no_placeholder_left,
    check_canon,
    check_chapter_refs,
    check_table_integrity,
    check_capstone_timeline,
    check_homework_structure,
    check_homework_steps,
    check_homework_templates,
    check_sample_duration,
)


def run(verbose: bool = False) -> int:
    """跑完全部检查项，返回退出码。"""
    reports = [check() for check in CHECKS]
    failures = 0
    for report in reports:
        if report.passed:
            if verbose:
                print(f"  ✓ {report.name}")
        else:
            failures += 1
            print(f"  ✗ {report.name} —— {'；'.join(report.problems)}")

    print()
    if failures:
        print(f"笔记校验未通过：{failures}/{len(reports)} 项失败")
        return 1
    print(f"笔记校验通过：{len(reports)}/{len(reports)} 项")
    return 0


def main(argv: list[str]) -> int:
    """命令行入口，返回进程退出码。"""
    if "-h" in argv[1:] or "--help" in argv[1:]:
        print(__doc__)
        return 0
    print(f"教程笔记结构校验 · {NOTES_DIR}")
    return run(verbose="--verbose" in argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
