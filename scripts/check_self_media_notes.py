#!/usr/bin/env python3
"""校验自媒体教程（`Business/Self-Media/`）笔记的结构完整性。

这个脚本解决什么问题：`Business/Self-Media/` 这套教程是**手工维护的长文档**，
最容易坏在五处——链接指向了不存在的文件、表格列数错位、代码围栏没闭合、
占位符忘了删、**渠道章漏了九个维度中的某一个**。

最后一项是这套教程独有的：九个渠道章必须用同样的结构回答同样的九个问题
（适合人群 / 内容定位 / 选题方法 / 账号搭建 / 内容制作 / 发布节奏 /
冷启动运营 / 数据复盘 / 变现路径）。少一个，读者就会以为这个渠道
"没有这一面"，而实际上只是写漏了。肉眼看一遍很难发现，所以值得单独查一道。

它是纯只读检查：不联网、不调模型、不写任何文件，只用标准库。

用法：
    python3 scripts/check_self_media_notes.py              # 在仓库根目录执行
    python3 scripts/check_self_media_notes.py --verbose    # 逐项列出检查项

退出码 0 表示全部通过，1 表示有检查项失败。
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

# 被校验的教程：十九章 + 四份附录 + 索引。
# 新增章节时同步改这里——这是校验器与文档之间的唯一契约。
NOTES_DIR = Path("Business") / "Self-Media"

CHAPTER_FILES = (
    "01-全景：九个平台一张图.md",
    "02-定位：你是谁、给谁看、说什么.md",
    "03-平台选择：打分表决定先做哪一个.md",
    "04-选题：找到一百个能写的题.md",
    "05-账号搭建：把号装修成想关注的样子.md",
    "06-内容制作：把想法变成成品.md",
    "07-发布与冷启动：发出去只是开始.md",
    "08-数据复盘：让数据告诉你下一步做什么.md",
    "09-变现路径：钱从哪来、按什么顺序来.md",
    "10-知乎.md",
    "11-微信公众号.md",
    "12-小红书.md",
    "13-抖音.md",
    "14-视频号.md",
    "15-B站.md",
    "16-YouTube.md",
    "17-X（Twitter）.md",
    "18-Substack.md",
    "19-七天起步行动安排.md",
)

APPENDIX_FILES = (
    "附录-A-术语表.md",
    "附录-B-模板库.md",
    "附录-C-避坑清单.md",
    "附录-D-平台门槛与入口速查.md",
)

# 渠道章：每一章都必须用同样的九个维度回答同样的九个问题。
CHANNEL_FILES = (
    "10-知乎.md",
    "11-微信公众号.md",
    "12-小红书.md",
    "13-抖音.md",
    "14-视频号.md",
    "15-B站.md",
    "16-YouTube.md",
    "17-X（Twitter）.md",
    "18-Substack.md",
)

# 渠道章里必须出现的九个小节名，顺序与章节正文一致。
CHANNEL_SECTIONS = (
    "适合人群",
    "内容定位",
    "选题方法",
    "账号搭建",
    "内容制作",
    "发布节奏",
    "冷启动运营",
    "数据复盘",
    "变现路径",
)

INDEX_FILE = "README.md"

# 每章必须有的结构件。少了任何一件，读者都会在某处找不到东西。
# 标题允许带序号（"## 9. 本章练习"），所以比对的是"标题里含不含这个词"。
REQUIRED_SECTIONS = (
    "> **这篇要回答**",
    "本章练习",
    "本章要点",
    "一句话结论",
)

# 渠道章额外必须有的结构件：事实小节 + 两个字面串。
# 平台门槛几月一变，所以每个渠道章都要标核实日期、都要说清"以后台为准"。
FACT_SECTION = "平台事实与时点"
FACT_STAMPS = ("核实于 2026-12", "以后台为准")

HEADING_PATTERN = re.compile(r"^#{2,4}\s+(.+?)\s*$", re.MULTILINE)
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
PLACEHOLDER_MARKERS = ("TODO", "待补", "待填", "FIXME", "XXX")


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
    """十九章 + 四附录 + 索引都在。"""
    report = Report("文件齐全")
    base = notes_dir()
    for name in (*CHAPTER_FILES, *APPENDIX_FILES, INDEX_FILE):
        if not (base / name).is_file():
            report.problems.append(f"缺少文件：{name}")
    return report


def check_chapter_structure() -> Report:
    """每章都有固定的四件结构件；渠道章还要齐九个维度。"""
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
        headings = [h.lstrip("0123456789. 、") for h in HEADING_PATTERN.findall(text)]
        for section in REQUIRED_SECTIONS:
            if section.startswith(">"):
                if section not in text:
                    report.problems.append(f"{name} 缺少「{section}」")
            elif not any(section in heading for heading in headings):
                report.problems.append(f"{name} 缺少「{section}」小节")
        if name in CHANNEL_FILES:
            positions = []
            for section in CHANNEL_SECTIONS:
                matches = [i for i, heading in enumerate(headings) if section in heading]
                if not matches:
                    report.problems.append(f"{name}（渠道章）缺少「{section}」小节")
                    positions.append(-1)
                else:
                    positions.append(matches[0])
            # 九个维度必须按固定顺序出现：读者是横着看目录的，顺序乱了就成了拼盘。
            ordered = [p for p in positions if p >= 0]
            if ordered != sorted(ordered):
                report.problems.append(f"{name}（渠道章）的九个维度小节顺序不对，应为：{'、'.join(CHANNEL_SECTIONS)}")
            if not any(FACT_SECTION in heading for heading in headings):
                report.problems.append(f"{name}（渠道章）缺少「{FACT_SECTION}」小节")
            for stamp in FACT_STAMPS:
                if stamp not in text:
                    report.problems.append(f"{name}（渠道章）缺少字面串「{stamp}」")
    return report


def check_code_fences() -> Report:
    """代码围栏成对。

    围栏没闭合会让后面的内容整段被当成代码渲染——这是最隐蔽也最致命的排版错误。
    """
    report = Report("代码围栏")
    base = notes_dir()
    for path in sorted(base.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        fences = [line for line in text.splitlines() if line.strip().startswith("```")]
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
    """索引把十九章和四份附录都列进去了。"""
    report = Report("索引覆盖")
    index = notes_dir() / INDEX_FILE
    if not index.is_file():
        report.problems.append("缺少 README.md")
        return report
    text = index.read_text(encoding="utf-8")
    # README 里链接目标可能写成 %20 编码，文件名本身却是空格——两边都要试。
    decoded = unquote(text)
    for name in (*CHAPTER_FILES, *APPENDIX_FILES):
        if name not in text and name not in decoded:
            report.problems.append(f"README.md 没有列出 {name}")
    return report


def check_no_placeholder_left() -> Report:
    """不留 TODO / 待补 这类占位。"""
    report = Report("无占位符")
    base = notes_dir()
    for path in sorted(base.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for marker in PLACEHOLDER_MARKERS:
            if marker in text:
                report.problems.append(f"{path.name} 残留占位符：{marker}")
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
    """每张表的列数一致，且第二行是分隔行。

    笔记里的表是主要信息载体，列数错位比少写一句话更难读，
    而且渲染出来很难一眼看出问题在哪，所以值得单独查一道。
    """
    report = Report("表格完整性")
    base = notes_dir()
    for path in sorted(base.glob("*.md")):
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


CHECKS = (
    check_files_exist,
    check_chapter_structure,
    check_code_fences,
    check_relative_links,
    check_index_covers_all,
    check_no_placeholder_left,
    check_table_integrity,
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
