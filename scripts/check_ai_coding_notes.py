#!/usr/bin/env python3
"""校验 Claude Code 架构分析教程（`AI/AI-Coding/Claude-Code/`）的结构与口径。

这个脚本解决什么问题：这套教程是**手工维护的十二章长文档**，而它写的对象
没有公开源码，所有结论只能靠文档、类型契约与运行时观测三层取证。这带来两类
比普通笔记更容易坏的问题：

一是结构——链接指向不存在的文件、表格列数错位、代码围栏没闭合、索引漏章；
二是口径——同一套置信度、版本锚点、术语散落在十二章与三份附录里各自复述，
改一处漏一处，读者就会读到两套互相打架的规矩。更严重的是"读过源码"这类
说法：它不只是写错，而是把整套取证方法的信用一次性赔掉。

所以这里把结构与口径都钉成数据表：哪些文件必须齐全、每章必须有哪四个结构件、
证据表至少几行、每个置信度词元必须出现在哪些文件、哪些表述一次都不许出现。
改教程时同步改这几张表，是让十几章不跑偏的唯一办法。

它是纯只读检查：不联网、不调模型、不写任何文件，只用标准库。

用法：
    python3 scripts/check_ai_coding_notes.py              # 在仓库根目录执行
    python3 scripts/check_ai_coding_notes.py --verbose    # 逐项列出检查项

退出码 0 表示全部通过，1 表示有检查项失败。
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

# 被校验的教程：十二章 + 三份附录 + 索引。
# 新增章节时同步改这里——这是校验器与文档之间的唯一契约。
NOTES_DIR = Path("AI") / "AI-Coding" / "Claude-Code"

CHAPTER_FILES = (
    "01-分析一个没有源码的产品.md",
    "02-总图-一次工具调用的生命周期.md",
    "03-工具面-工具粒度就是权限粒度.md",
    "04-权限引擎-规则绑到工具与参数.md",
    "05-上下文工程-从CLAUDE.md到compact边界.md",
    "06-Hooks-把扩展点做成进程协议.md",
    "07-子代理-上下文隔离不是能力扩展.md",
    "08-MCP-外部工具进同一个权限面.md",
    "09-配置即程序-技能命令样式与插件.md",
    "10-协议层-从命令行到可编排接口.md",
    "11-可观测与企业落地.md",
    "12-设计对照-值得抄的与别抄的.md",
)

APPENDIX_FILES = (
    "附录-A-术语表.md",
    "附录-B-证据手册与出处索引.md",
    "附录-C-版本漂移与踩坑清单.md",
)

INDEX_FILE = "README.md"

# 每章必须有的结构件。少一件，读者就会在某处找不到东西。
# 仓库既有教程（`AI/Agent/` 等）的章节统一用编号标题，所以标题只比对"标题名"，
# 允许前面带 `9. ` 这样的序号；正文里的标记仍要求字面出现。
REQUIRED_MARKERS = ("> **这篇要回答**",)

# 三个必须是二级标题的结构件（序号可有可无）。
REQUIRED_HEADINGS = ("证据与置信度", "自己验一遍", "一句话")

EVIDENCE_HEADING = "证据与置信度"
REPRO_HEADING = "自己验一遍"
MIN_EVIDENCE_ROWS = 3


def heading_re(name: str) -> re.Pattern[str]:
    """匹配一个二级标题：`## 9. 证据与置信度` 与 `## 证据与置信度` 都算。"""
    return re.compile(rf"^##\s+(?:\d+\.\s*)?{re.escape(name)}\s*$")

# 口径契约：说法 → 必须出现在哪些文件里。
# 这些是整套教程反复引用的硬约束，分散在正文、术语表与证据手册里。
CANON_RULES = (
    ("版本锚点", "2.1.335", (INDEX_FILE, "附录-C-版本漂移与踩坑清单.md")),
    ("十二章口径", "十二章", (INDEX_FILE, "附录-A-术语表.md")),
    ("置信度档位", "文档明示", ("01-分析一个没有源码的产品.md", "附录-A-术语表.md", "附录-B-证据手册与出处索引.md")),
    ("置信度档位", "契约可推", ("01-分析一个没有源码的产品.md", "附录-A-术语表.md", "附录-B-证据手册与出处索引.md")),
    ("置信度档位", "运行时观测", ("01-分析一个没有源码的产品.md", "附录-A-术语表.md", "附录-B-证据手册与出处索引.md")),
    ("置信度档位", "合理推测", ("01-分析一个没有源码的产品.md", "附录-A-术语表.md", "附录-B-证据手册与出处索引.md")),
    ("核心术语", "权限模式", ("附录-A-术语表.md",)),
    ("核心术语", "规则模式", ("附录-A-术语表.md",)),
    ("核心术语", "钩子事件", ("附录-A-术语表.md",)),
    ("核心术语", "压缩边界", ("附录-A-术语表.md",)),
    ("核心术语", "子代理", ("附录-A-术语表.md",)),
)

# 禁用表述：出现一次就说明取证口径被写崩了，不只是措辞问题。
FORBIDDEN_PHRASES = (
    ("Claude Code 是开源软件", "它没有公开源码，教程的前提就是『不开源』"),
    ("源码可以在 GitHub 上读到", "公开仓库只有 issue 与文档，没有可读源码"),
    ("通过反编译还原了源码", "教程不做反编译，结论来自文档、契约与观测"),
    ("我读过 cli.js", "没有可读的 cli.js，应改写为可观察行为"),
)

CONFIDENCE_TOKEN = re.compile(r"\b[ABCD]\b")
BACKTICK_SPAN = re.compile(r"`[^`\n]+`")
FENCE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
EXTERNAL_PREFIXES = ("http://", "https://")
IGNORED_PREFIXES = ("mailto:", "#", "//", "data:", "tel:")
SEPARATOR_CHARS = set("-: ")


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


def read_text(path: Path) -> str | None:
    """按 UTF-8 读一个笔记文件；读不了返回 None，让调用方报具体文件。"""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def all_note_files() -> list[Path]:
    """教程目录下的全部 Markdown 文件。"""
    return sorted(notes_dir().glob("*.md"))


def extract_section(text: str, heading: str) -> str | None:
    """取该二级标题到下一个 `## ` 之间的正文；找不到标题返回 None。"""
    pattern = heading_re(heading)
    lines = text.splitlines()
    start: int | None = None
    for index, line in enumerate(lines):
        if pattern.match(line.strip()):
            start = index
            break
    if start is None:
        return None
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    return "\n".join(lines[start + 1 : end])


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


def is_separator_row(line: str) -> bool:
    """这一行是不是表格的 `---` 分隔行。"""
    cells = [cell.strip() for cell in split_cells(line)]
    return bool(cells) and all(cell and set(cell) <= SEPARATOR_CHARS and "-" in cell for cell in cells)


def table_blocks(text: str) -> list[list[tuple[int, str]]]:
    """把正文里的连续表格行切成块；代码围栏里的竖线不算表格。"""
    blocks: list[list[tuple[int, str]]] = []
    block: list[tuple[int, str]] = []
    in_fence = False
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            if block:
                blocks.append(block)
                block = []
            continue
        if in_fence:
            continue
        if line.strip().startswith("|"):
            block.append((number, line))
        elif block:
            blocks.append(block)
            block = []
    if block:
        blocks.append(block)
    return blocks


def check_files_exist() -> Report:
    """十二章 + 三附录 + 索引都在。"""
    report = Report("文件齐全")
    base = notes_dir()
    if not base.is_dir():
        report.problems.append(f"教程目录不存在：{NOTES_DIR}")
        return report
    for name in (*CHAPTER_FILES, *APPENDIX_FILES, INDEX_FILE):
        if not (base / name).is_file():
            report.problems.append(f"缺少文件：{name}")
    return report


def check_chapter_structure() -> Report:
    """每章的四件结构件齐全。"""
    report = Report("章节结构")
    base = notes_dir()
    for name in CHAPTER_FILES:
        path = base / name
        if not path.is_file():
            continue
        text = read_text(path)
        if text is None:
            report.problems.append(f"{name} 无法按 UTF-8 读取")
            continue
        for marker in REQUIRED_MARKERS:
            if marker not in text:
                report.problems.append(f"{name} 缺少「{marker}」")
        for heading in REQUIRED_HEADINGS:
            if not any(heading_re(heading).match(line.strip()) for line in text.splitlines()):
                report.problems.append(f"{name} 缺少小节「## {heading}」（序号可有可无）")
    return report


def check_evidence_tables() -> Report:
    """每章「证据与置信度」里有一张合格表格。

    合格 = 至少 3 行数据行，且每行都标注了 A/B/C/D 档位。
    一张只罗列结论、不标档位的表，等于把"证据"两个字写成了装饰。
    """
    report = Report("证据表合格")
    base = notes_dir()
    for name in CHAPTER_FILES:
        path = base / name
        if not path.is_file():
            continue
        text = read_text(path)
        if text is None:
            report.problems.append(f"{name} 无法按 UTF-8 读取")
            continue
        section = extract_section(text, EVIDENCE_HEADING)
        if section is None:
            report.problems.append(f"{name} 找不到「{EVIDENCE_HEADING}」小节")
            continue
        blocks = table_blocks(section)
        if not blocks:
            report.problems.append(f"{name} 的「证据与置信度」小节没有表格")
            continue

        qualified = False
        details: list[str] = []
        for block in blocks:
            data_rows = [
                (offset, line)
                for offset, (_, line) in enumerate(block)
                if offset > 0 and not is_separator_row(line)
            ]
            unmarked = [offset for offset, line in data_rows if not CONFIDENCE_TOKEN.search(line)]
            if len(data_rows) >= MIN_EVIDENCE_ROWS and not unmarked:
                qualified = True
                break
            detail = f"{len(data_rows)} 行数据行"
            if unmarked:
                detail += f"、第 {'、'.join(str(i) for i in unmarked)} 行数据行没有 A/B/C/D"
            details.append(detail)
        if not qualified:
            report.problems.append(
                f"{name} 的证据表不合格：{'；'.join(details)}"
                f"（要求至少 {MIN_EVIDENCE_ROWS} 行数据行且每行含 A/B/C/D）"
            )
    return report


def has_command_evidence(body: str) -> bool:
    """这一段里给没给可复核的东西。

    行内反引号（`/status` 这类）算；一个带实际命令的代码围栏也算。
    全是注释的围栏不算——"自己验一遍"不该只有说明文字。
    """
    if BACKTICK_SPAN.search(body):
        return True
    for block in FENCE_BLOCK.findall(body):
        if any(line.strip() and not line.strip().startswith("#") for line in block.splitlines()):
            return True
    return False


def check_reproducible() -> Report:
    """每章「自己验一遍」至少给一条可跑的命令或可核对的引用。"""
    report = Report("可复现")
    base = notes_dir()
    for name in CHAPTER_FILES:
        path = base / name
        if not path.is_file():
            continue
        text = read_text(path)
        if text is None:
            report.problems.append(f"{name} 无法按 UTF-8 读取")
            continue
        body = extract_section(text, REPRO_HEADING)
        if body is None:
            report.problems.append(f"{name} 缺少「## {REPRO_HEADING}」小节")
        elif not has_command_evidence(body):
            report.problems.append(f"{name} 的「自己验一遍」里没有可复核的命令或路径")
    return report


def check_relative_links() -> Report:
    """相对链接指向真实存在的 `.md` 文件；外链只查形态，不联网。"""
    report = Report("相对链接")
    base = notes_dir()
    for path in all_note_files():
        text = read_text(path)
        if text is None:
            report.problems.append(f"{path.name} 无法按 UTF-8 读取")
            continue
        for raw in LINK_PATTERN.findall(text):
            target_raw = raw.strip()
            if target_raw.startswith(EXTERNAL_PREFIXES):
                parsed = urlparse(target_raw)
                if not parsed.netloc or any(char.isspace() for char in target_raw):
                    report.problems.append(f"{path.name} 的外链形态不合法：{raw}")
                continue
            if target_raw.startswith(IGNORED_PREFIXES):
                continue
            target = unquote(target_raw.split("#", 1)[0].split("?", 1)[0]).strip()
            if not target or not target.lower().endswith(".md") or target.startswith("/"):
                continue
            if not (path.parent / target).exists():
                report.problems.append(f"{path.name} 指向不存在的文件：{raw}")
    return report


def check_index_covers_all() -> Report:
    """`README.md` 至少链到 12 章 + 3 附录各一次，且不链到不存在的章节文件。

    正文里对附录的交叉引用是正常的，所以只要求"至少一次"，不禁止重复。
    """
    report = Report("索引覆盖")
    index = notes_dir() / INDEX_FILE
    if not index.is_file():
        report.problems.append("缺少 README.md")
        return report
    text = read_text(index)
    if text is None:
        report.problems.append("README.md 无法按 UTF-8 读取")
        return report

    base = notes_dir()
    expected = {name: str((base / name).resolve()) for name in (*CHAPTER_FILES, *APPENDIX_FILES)}
    counts = {name: 0 for name in expected}

    for raw in LINK_PATTERN.findall(text):
        target_raw = raw.strip()
        if target_raw.startswith(EXTERNAL_PREFIXES) or target_raw.startswith(IGNORED_PREFIXES):
            continue
        target = unquote(target_raw.split("#", 1)[0].split("?", 1)[0]).strip()
        while target.startswith("./"):
            target = target[2:]
        if not target or target.startswith("/"):
            continue
        resolved = str((index.parent / target).resolve())
        matched = next((name for name, path in expected.items() if path == resolved), None)
        if matched:
            counts[matched] += 1
        elif "/" not in target and target.lower().endswith(".md") and target != INDEX_FILE:
            report.problems.append(f"README.md 链接到不存在的章节文件：{raw}")

    for name in (*CHAPTER_FILES, *APPENDIX_FILES):
        if counts[name] == 0:
            report.problems.append(f"README.md 没有链接到 {name}")
    return report


def check_canon() -> Report:
    """口径契约：该出现的说法在、旧说法一次都不出现。"""
    report = Report("口径一致")
    base = notes_dir()
    for label, phrase, names in CANON_RULES:
        for name in names:
            path = base / name
            if not path.is_file():
                continue
            text = read_text(path)
            if text is None:
                report.problems.append(f"{name} 无法按 UTF-8 读取")
                continue
            if phrase not in text:
                report.problems.append(f"{name} 缺少{label}「{phrase}」")
    for path in all_note_files():
        text = read_text(path)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for phrase, reason in FORBIDDEN_PHRASES:
                if phrase in line:
                    report.problems.append(
                        f"{path.name}:{number} 出现禁用表述「{phrase}」（{reason}）"
                    )
    return report


def check_table_columns() -> Report:
    """每张表每行的单元格数与表头一致；分隔行跳过。"""
    report = Report("表格列数")
    for path in all_note_files():
        text = read_text(path)
        if text is None:
            continue
        for block in table_blocks(text):
            header_number, header = block[0]
            width = len(split_cells(header))
            for number, line in block[1:]:
                if is_separator_row(line):
                    continue
                cells = len(split_cells(line))
                if cells != width:
                    report.problems.append(
                        f"{path.name} 第 {number} 行有 {cells} 列，"
                        f"与表头（第 {header_number} 行，{width} 列）不一致"
                    )
    return report


def check_code_fences() -> Report:
    """代码围栏成对——没闭合会让后面的内容整段被当成代码。"""
    report = Report("代码围栏")
    for path in all_note_files():
        text = read_text(path)
        if text is None:
            continue
        fences = [line for line in text.splitlines() if line.strip().startswith("```")]
        if len(fences) % 2 != 0:
            report.problems.append(f"{path.name} 的代码围栏数量为奇数（{len(fences)} 个）")
    return report


CHECKS = (
    check_files_exist,
    check_index_covers_all,
    check_chapter_structure,
    check_evidence_tables,
    check_reproducible,
    check_relative_links,
    check_table_columns,
    check_code_fences,
    check_canon,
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
            print(f"  ✗ {report.name}")
            for problem in report.problems:
                print(f"      · {problem}")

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
