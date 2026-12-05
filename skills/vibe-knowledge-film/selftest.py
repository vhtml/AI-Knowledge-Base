#!/usr/bin/env python3
"""校验 Vibe 知识动画 Skill 包（`skills/vibe-knowledge-film/`）的结构与口径。

这个脚本解决什么问题：Skill 包会被 Agent 按 frontmatter 与相对链接加载，
所以坏了不会报错，只会**静默失效**——链接指向不存在的文件，Agent 读不到；
口径和教程分叉，Agent 按旧阈值做检查；围栏没闭合，后半篇被当成代码块。
这些错误肉眼看一遍很难发现，却会让这个包在最需要它的时候不工作。

它只读不写、纯标准库、不联网；只会调用包内两个脚本的 `--help` 与检查动作
（都不产生文件），用来确认"脚本能跑"这条硬要求。

用法：
    python3 skills/vibe-knowledge-film/selftest.py            # 在仓库根目录执行
    python3 skills/vibe-knowledge-film/selftest.py --verbose  # 逐项列出检查项

退出码 0 表示全部通过，1 表示有检查项失败。
"""
from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

def _find_repo_root(start: Path) -> Path:
    """向上找仓库根：认 AGENTS.md。

    为什么不用固定层数：这个包的目录深度会变（挪出 `Demos/`、放进 `skills/`），
    写死 `parents[N]` 一旦深度变了，口径核对会静默退化成「跳过」而不是报错——
    教程文件全部读不到，自检照样显示通过，最重要的那道口径检查就没了。
    """
    for candidate in (start, *start.parents):
        if (candidate / "AGENTS.md").is_file():
            return candidate
    raise RuntimeError("找不到仓库根：向上没有 AGENTS.md")


SKILL_DIR = Path(__file__).resolve().parent
REPO_ROOT = _find_repo_root(SKILL_DIR)
TUTORIAL_DIR = REPO_ROOT / "AI" / "Knowledge-Film"

SKILL_MD = SKILL_DIR / "SKILL.md"
REFERENCES_DIR = SKILL_DIR / "references"
SCRIPTS_DIR = SKILL_DIR / "scripts"
EXAMPLE_PROJECT = SKILL_DIR / "assets" / "example-project"

# 必有的 references。少一个，SKILL.md 里的引用就指向空气。
REQUIRED_REFERENCES = (
    "editorial.md",
    "topic.md",
    "facts.md",
    "subtitle.md",
    "storyboard.md",
    "look.md",
    "render.md",
    "review.md",
    "voice.md",
)

# 必有的脚本与自检入口。
REQUIRED_SCRIPTS = ("check_film.py", "render_film.py", "voice.py", "mix.py")

# SKILL.md 正文预算。超过 400 行就说明该把细节分流到 references 里——
# 渐进式披露失效的信号就是正文越写越长。
MAX_BODY_LINES = 400

# 口径单一来源：这些说法必须与《Vibe 知识动画》教程一致。
# 左边是 Skill 里必须出现的说法，右边是教程里它必须出现的文件。
# 教程改了而 Skill 没改（或反过来），这一项就会红。
CANONICAL_TOKENS = (
    ("24 字", "附录-B-模板库.md", "字幕句长上限"),
    ("3–5 秒", "附录-B-模板库.md", "正文停留区间"),
    ("4.4–7 字/秒", "附录-E-实战作业单.md", "语速区间"),
    ("五分之一", "02-形象优先.md", "不画占比的经验值"),
    ("5%–30%", "附录-C-踩坑清单.md", "片名卡位置区间"),
    ("1920×1080", "附录-B-模板库.md", "成片画幅"),
    ("30fps", "附录-B-模板库.md", "成片帧率"),
    ("yuv420p", "附录-C-踩坑清单.md", "成片像素格式"),
    ("纯函数", "07-渲染引擎.md", "画面是时间的纯函数"),
    ("双向核对", "03-事实表与出处.md", "事实表两个方向都查"),
    ("未验事项", "附录-E-实战作业单.md", "交片必填项"),
    ("旁白档", "09-声音.md", "旁白档这个档位"),
    ("4–6 字/秒", "09-声音.md", "旁白档的朗读语速区间"),
    ("事件音", "09-声音.md", "事件音这一层"),
    ("MiniMax", "09-声音.md", "旁白默认声线来源"),
    ("edge-tts", "09-声音.md", "旁白的第二档声线来源"),
    ("seed=42", "09-声音.md", "事件音的随机种子（不钉死就不可复现）"),
    ("520Hz", "09-声音.md", "split 事件的合成频率"),
)

FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
FENCE_PATTERN = re.compile(r"^```", re.MULTILINE)
PLACEHOLDERS = ("TODO", "FIXME", "XXX", "待填", "待补")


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


def package_text() -> str:
    """包内全部可读文档拼起来——口径检查看的是整个包，不只是正文。"""
    parts: list[str] = []
    for path in [SKILL_MD, *sorted(REFERENCES_DIR.glob("*.md")), *sorted(SCRIPTS_DIR.glob("*.py"))]:
        if path.exists():
            parts.append(read_text(path))
    return "\n".join(parts)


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
    """references 齐全，且只允许一层深。"""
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

    nested = [p.relative_to(SKILL_DIR).as_posix() for p in REFERENCES_DIR.rglob("*") if p.is_dir()]
    if nested:
        report.problems.append("references 只允许一层深，多了子目录：" + "、".join(nested))


def check_navigation(report: Report) -> None:
    """SKILL.md 必须直接引用每一份 reference——嵌套会让模型读不到。"""
    if not SKILL_MD.exists():
        return
    text = read_text(SKILL_MD)
    for name in REQUIRED_REFERENCES:
        if f"references/{name}" not in text:
            report.problems.append(f"SKILL.md 没有直接引用 references/{name}")


def check_links(report: Report) -> None:
    """相对链接必须指向真实文件——链接失效是 Skill 最常见的静默故障。"""
    targets = [SKILL_MD, *sorted(REFERENCES_DIR.glob("*.md"))]
    for md in targets:
        if not md.exists():
            continue
        for target in LINK_PATTERN.findall(read_text(md)):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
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
    targets = [SKILL_MD, *sorted(REFERENCES_DIR.glob("*.md"))]
    for md in targets:
        if not md.exists():
            continue
        count = len(FENCE_PATTERN.findall(read_text(md)))
        if count % 2 != 0:
            report.problems.append(
                f"{md.name} 的代码围栏未闭合（共 {count} 个 ```）"
            )


def check_canonical(report: Report) -> None:
    """口径必须与教程一致：阈值、规则、必填项一个都不能分叉。"""
    package = package_text()
    for token, tutorial_file, label in CANONICAL_TOKENS:
        if token not in package:
            report.problems.append(f"包里缺少口径：{label}（应出现「{token}」）")

        tutorial_path = TUTORIAL_DIR / tutorial_file
        if not tutorial_path.exists():
            report.notes.append(f"教程文件缺失，跳过核对：{tutorial_file}")
            continue
        if token not in read_text(tutorial_path):
            report.problems.append(
                f"教程里已找不到「{token}」（{label}），口径可能分叉了，请同步两边"
            )


def check_no_placeholders(report: Report) -> None:
    """占位符忘了删：Skill 会被 Agent 当成真内容执行，比空着更危险。"""
    targets = [SKILL_MD, *sorted(REFERENCES_DIR.glob("*.md")), *sorted(SCRIPTS_DIR.glob("*.py"))]
    for path in targets:
        if not path.exists():
            continue
        for marker in PLACEHOLDERS:
            if marker in read_text(path):
                report.problems.append(f"{path.name} 里还留着占位符「{marker}」")


def check_package_layout(report: Report) -> None:
    """包该有的文件都在：README（AGENTS.md 要求）、两个脚本、样例工程。"""
    if not (SKILL_DIR / "README.md").is_file():
        report.problems.append("缺少 README.md（AGENTS.md 要求包内写清怎么装、怎么用）")
    for name in REQUIRED_SCRIPTS:
        if not (SCRIPTS_DIR / name).is_file():
            report.problems.append(f"缺少 scripts/{name}")
    if not EXAMPLE_PROJECT.is_dir():
        report.problems.append("缺少 assets/example-project/（样例工程兼脚本 fixture）")


def run_script(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def check_scripts_run(report: Report) -> None:
    """脚本必须真的跑过：--help 能用，检查器对样例工程全绿。"""
    for name in REQUIRED_SCRIPTS:
        script = SCRIPTS_DIR / name
        if not script.is_file():
            continue
        result = run_script([str(script), "--help"])
        if result.returncode != 0:
            report.problems.append(f"scripts/{name} --help 退出码 {result.returncode}，脚本跑不起来")

    checker = SCRIPTS_DIR / "check_film.py"
    if checker.is_file() and EXAMPLE_PROJECT.is_dir():
        result = run_script([str(checker), str(EXAMPLE_PROJECT)])
        if result.returncode != 0:
            detail = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""
            report.problems.append(
                f"check_film.py 对样例工程没通过（退出码 {result.returncode}）：{detail}"
            )


def check_voice_backends(report: Report) -> None:
    """旁白的后端要接全：文档里列了几条，脚本就得真有几条。

    为什么不靠人看：`--tts` 的取值写错一个，Agent 会照着文档拼出
    一个跑不通的命令，而报错要等到真跑那一行才出现。
    """
    script = SCRIPTS_DIR / "voice.py"
    if not script.is_file():
        return
    result = run_script([str(script), "--help"])
    if result.returncode != 0:
        return
    help_text = result.stdout
    for backend in ("minimax", "edge", "say", "file", "api"):
        if backend not in help_text:
            report.problems.append(
                f"voice.py --help 里没有 {backend} 后端；文档列了它，脚本却没接上"
            )
    for flag in ("--speed", "--edge-rate", "--say-rate", "--list-voices"):
        if flag not in help_text:
            report.problems.append(f"voice.py --help 里没有 {flag}")


def main() -> int:
    verbose = "--verbose" in sys.argv

    reports = [
        Report("frontmatter"),
        Report("正文预算"),
        Report("references 齐全"),
        Report("导航直达"),
        Report("相对链接"),
        Report("代码围栏"),
        Report("包结构"),
        Report("口径一致"),
        Report("无占位符"),
        Report("脚本可跑"),
        Report("旁白后端接全"),
    ]

    text = check_frontmatter(reports[0])
    check_body_length(reports[1], text)
    check_references(reports[2])
    check_navigation(reports[3])
    check_links(reports[4])
    check_fences(reports[5])
    check_package_layout(reports[6])
    check_canonical(reports[7])
    check_no_placeholders(reports[8])
    check_scripts_run(reports[9])
    check_voice_backends(reports[10])

    print("Vibe 知识动画 Skill · 结构自检")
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
