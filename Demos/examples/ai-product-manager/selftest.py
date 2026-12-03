#!/usr/bin/env python3
"""校验 AI 产品经理 Skill 包（`Demos/examples/ai-product-manager/`）的结构完整性。

这个脚本解决什么问题：Skill 包会被 Agent 按 frontmatter 和相对链接加载，
所以坏了不会报错，只会**静默失效**——链接指向不存在的文件，Agent 读不到；
口径和教程分叉，Agent 按旧口径打分；围栏没闭合，后半篇被当成代码块。

这些错误肉眼看一遍很难发现，但会让这个包在最需要它的时候不工作。

它是纯只读检查：不联网、不调模型、不写任何文件，只用标准库。

用法：
    python3 Demos/examples/ai-product-manager/selftest.py              # 在仓库根目录执行
    python3 Demos/examples/ai-product-manager/selftest.py --verbose    # 逐项列出检查项

退出码 0 表示全部通过，1 表示有检查项失败。
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Skill 包的位置：相对本文件定位，这样在任意目录下执行都能跑。
SKILL_DIR = Path(__file__).resolve().parent
SKILL_MD = SKILL_DIR / "SKILL.md"
REFERENCES_DIR = SKILL_DIR / "references"

# 必有的 references。少一个，SKILL.md 里的引用就会指向空气。
REQUIRED_REFERENCES = (
    "scoring.md",
    "economics.md",
    "evaluation.md",
    "compliance.md",
    "deliverables.md",
)

# SKILL.md 正文预算。超过 500 行就说明该把细节分流到 references 里——
# 渐进式披露失效的信号就是正文越写越长。
MAX_BODY_LINES = 400

# 口径单一来源：这些数字必须与 `AI/AI-Product/03-场景筛选.md` 一致。
# 分叉意味着 Agent 按旧口径打分，这是最隐蔽的一种错误。
CANONICAL_TOKENS = (
    ("30×确定性", "确定性权重 30"),
    ("25×容错", "容错权重 25"),
    ("20×语料", "语料权重 20"),
    ("25×交互杠杆", "交互杠杆权重 25"),
    ("build 1.2", "档位系数 build 1.2"),
    ("pilot 1.0", "档位系数 pilot 1.0"),
    ("reject 0.5", "档位系数 reject 0.5"),
)

# 阈值与其它必须出现的口径。
CANONICAL_MARKERS = (
    ("40", "reject/pilot 阈值 40"),
    ("70", "build 阈值 70"),
    ("不确定性预算", "不确定性预算机制"),
    ("维护", "维护成本"),
    ("R3 决策替代", "风险分级 R3"),
    ("C_support", "人工支持成本进公式"),
)

FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
FENCE_PATTERN = re.compile(r"^```", re.MULTILINE)


@dataclass
class Report:
    """一次校验的结论。"""

    name: str
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_frontmatter(report: Report) -> str:
    """校验 frontmatter：存在、含 name 与 description、name 与目录名一致。"""
    if not SKILL_MD.exists():
        report.problems.append(f"缺少 {SKILL_MD.name}")
        return ""

    text = read_text(SKILL_MD)
    match = FRONTMATTER_PATTERN.match(text)
    if not match:
        report.problems.append("SKILL.md 缺少合法的 frontmatter（--- 包裹）")
        return ""

    block = match.group(1)
    name_match = re.search(r"^name:\s*(.+?)\s*$", block, re.MULTILINE)
    desc_match = re.search(r"^description:\s*(.+?)\s*$", block, re.MULTILINE)

    if not name_match:
        report.problems.append("frontmatter 缺少 name")
    else:
        name = name_match.group(1).strip()
        if name != SKILL_DIR.name:
            report.problems.append(
                f"frontmatter name（{name}）与目录名（{SKILL_DIR.name}）不一致"
            )

    if not desc_match:
        report.problems.append("frontmatter 缺少 description")
    else:
        desc = desc_match.group(1).strip()
        if len(desc) < 50:
            report.problems.append(
                f"description 过短（{len(desc)} 字），触发描述需要具体到场景"
            )
        report.notes.append(f"description 长度 {len(desc)} 字")

    return text


def check_body_length(report: Report, text: str) -> None:
    """正文行数：超过预算说明该分流细节，而不是继续往正文里塞。"""
    body_lines = text.count("\n") + 1
    report.notes.append(f"SKILL.md 共 {body_lines} 行（预算 {MAX_BODY_LINES}）")
    if body_lines > MAX_BODY_LINES:
        report.problems.append(
            f"SKILL.md 正文 {body_lines} 行，超过 {MAX_BODY_LINES} 行预算，"
            "细节应分流到 references/"
        )


def check_references(report: Report) -> None:
    """references 齐全，且 SKILL.md 里引用到的都真实存在。"""
    if not REFERENCES_DIR.is_dir():
        report.problems.append("缺少 references/ 目录")
        return

    present = {p.name for p in REFERENCES_DIR.glob("*.md")}
    for name in REQUIRED_REFERENCES:
        if name not in present:
            report.problems.append(f"缺少 references/{name}")

    extra = present - set(REQUIRED_REFERENCES)
    if extra:
        report.notes.append(f"references 额外文件：{', '.join(sorted(extra))}")


def check_links(report: Report) -> None:
    """相对链接必须指向真实文件——链接失效是 Skill 最常见的静默故障。"""
    for md in [SKILL_MD, *sorted(REFERENCES_DIR.glob("*.md"))]:
        text = read_text(md)
        for target in LINK_PATTERN.findall(text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            # 去掉锚点与查询串
            clean = target.split("#")[0].split("?")[0]
            if not clean:
                continue
            resolved = (md.parent / clean).resolve()
            if not resolved.exists():
                report.problems.append(
                    f"{md.name} 的链接指向不存在的文件：{target}"
                )


def check_fences(report: Report) -> None:
    """代码围栏必须成对闭合，否则后半篇会被当成代码块。"""
    for md in [SKILL_MD, *sorted(REFERENCES_DIR.glob("*.md"))]:
        text = read_text(md)
        count = len(FENCE_PATTERN.findall(text))
        if count % 2 != 0:
            report.problems.append(
                f"{md.name} 的代码围栏未闭合（共 {count} 个 ```）"
            )


def check_canonical(report: Report, text: str) -> None:
    """口径必须与教程一致：权重、阈值、档位系数。"""
    for token, label in CANONICAL_TOKENS:
        if token not in text:
            report.problems.append(f"SKILL.md 缺少口径：{label}（应出现「{token}」）")

    for token, label in CANONICAL_MARKERS:
        if token not in text:
            report.problems.append(f"SKILL.md 缺少口径：{label}")


def check_no_placeholders(report: Report) -> None:
    """占位符忘了删：Skill 会被 Agent 当成真内容执行，比空着更危险。"""
    markers = ("TODO", "FIXME", "XXX", "待填", "待补")
    for md in [SKILL_MD, *sorted(REFERENCES_DIR.glob("*.md"))]:
        text = read_text(md)
        for marker in markers:
            if marker in text:
                report.problems.append(
                    f"{md.name} 里还留着占位符「{marker}」"
                )


def main() -> int:
    verbose = "--verbose" in sys.argv

    reports = [
        Report("frontmatter"),
        Report("正文预算"),
        Report("references 齐全"),
        Report("相对链接"),
        Report("代码围栏"),
        Report("口径一致"),
        Report("无占位符"),
    ]

    text = check_frontmatter(reports[0])
    check_body_length(reports[1], text)
    check_references(reports[2])
    check_links(reports[3])
    check_fences(reports[4])
    check_canonical(reports[5], text)
    check_no_placeholders(reports[6])

    print("AI 产品经理 Skill · 结构自检")
    for report in reports:
        mark = "✓" if report.passed else "✗"
        print(f"  {mark} {report.name}")
        if verbose or not report.passed:
            for problem in report.problems:
                print(f"      - {problem}")
            for note in report.notes:
                print(f"      · {note}")

    passed = sum(1 for r in reports if r.passed)
    if passed == len(reports):
        print(f"\n自检通过：{passed}/{len(reports)} 项")
        return 0

    print(f"\n自检未通过：{passed}/{len(reports)} 项")
    return 1


if __name__ == "__main__":
    sys.exit(main())
