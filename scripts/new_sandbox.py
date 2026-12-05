#!/usr/bin/env python3
"""在试玩区开一个临时示例工程。

这个脚本解决什么问题：示例工程是**用来改的**——改文案、换外观、试渲染。
可它一旦被改脏，就不能再当教学样例交出去；而渲染产物（帧序列、mp4、
语音中间件）又动辄几十兆，进不了版本库。

所以约定：**原件留在技能包里，试玩在仓库根的 `sandbox/`**。
这里把样例工程复制一份到试玩区，让你随便改、随便渲——
`sandbox/` 整个目录被 git 忽略，脏了也不影响仓库。

它只读技能包里的样例工程、只写 `sandbox/`，是纯只读检查 + 一次复制。
纯标准库，不依赖 `Demos/` 的环境。

用法：
    python3 scripts/new_sandbox.py 我的第一条片子
    python3 scripts/new_sandbox.py 我的第一条片子 --from 别的工程目录

退出码 0 表示开好了，1 表示失败。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# 仓库根：这个脚本在 scripts/ 下，往上一级就是。
REPO_ROOT = Path(__file__).resolve().parents[1]
SANDBOX_DIR = REPO_ROOT / "sandbox"
# 默认的样例工程：技能包里那份教学用的原件。
DEFAULT_SOURCE = REPO_ROOT / "skills" / "vibe-knowledge-film" / "assets" / "example-project"


def main() -> int:
    parser = argparse.ArgumentParser(description="在 sandbox/ 里开一个临时示例工程。")
    parser.add_argument("name", help="试玩工程的名字（会在 sandbox/ 下建同名目录）")
    parser.add_argument("--from", dest="source", default=None,
                        help="源工程目录（默认取技能包里的样例工程）")
    args = parser.parse_args()

    source = Path(args.source).expanduser() if args.source else DEFAULT_SOURCE
    source = source.resolve()
    if not source.is_dir():
        print(f"✗ 源工程不存在：{source}", file=sys.stderr)
        return 1

    if not SANDBOX_DIR.is_dir():
        print(f"✗ 试玩区不存在：{SANDBOX_DIR}", file=sys.stderr)
        return 1

    target = SANDBOX_DIR / args.name
    if target.exists():
        print(f"✗ {target} 已经存在了——换一个名字，别覆盖旧工程", file=sys.stderr)
        return 1

    # 只复制工程本身，不带上渲染产物：原件是干净的，试玩区从干净状态开始。
    shutil.copytree(
        source,
        target,
        ignore=shutil.ignore_patterns("out", "__pycache__", ".DS_Store"),
    )

    print(f"✓ 试玩工程：{target}")
    print()
    print("接着这么用：")
    print(f"  cd {target.relative_to(REPO_ROOT)}")
    print("  python3 ../../skills/vibe-knowledge-film/scripts/check_film.py .")
    print("  python3 ../../skills/vibe-knowledge-film/scripts/render_film.py . --jobs 4")
    print()
    print(f"（{SANDBOX_DIR.relative_to(REPO_ROOT)}/ 整个目录被 git 忽略，改脏了也不影响仓库）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
