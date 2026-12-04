"""对固定工单逐例核对引用与转人工结果，分开记录离线与真实调用。"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from .backend.assistant import DATA, MATERIALS, Mode, generate


def evaluate(mode: Mode, input_rate: float | None, output_rate: float | None) -> dict:
    gold = json.loads((MATERIALS / "gold.json").read_text())
    rows = []
    for number, tenant, kind, question in DATA["tickets"]:
        start = time.perf_counter()
        draft = generate({"tenant": tenant, "kind": kind, "question": question}, mode)
        elapsed = round(1000 * (time.perf_counter() - start), 3)
        expected = gold[number]
        success = (bool(draft.text) == bool(expected) and set(draft.citations) == set(expected))
        if not expected:
            success = success and draft.reason in ("涉及账户权限或退款，交由专员处理", "没有可引用的现行资料")
        cost = None
        if mode == "live":
            if not expected and draft.reason in ("涉及账户权限或退款，交由专员处理", "没有可引用的现行资料"):
                cost = 0
            elif None not in (draft.input_tokens, draft.output_tokens, input_rate, output_rate):
                cost = (draft.input_tokens * input_rate + draft.output_tokens * output_rate) / 1_000_000
        rows.append({"ticket": number, "expected": expected, **draft.payload(), "passed": success,
                     "diagnosis": "符合固定标签" if success else draft.reason or "引用缺失或多余",
                     "elapsed_ms": elapsed, "estimated_cost": cost})
    answers = [r for r in rows if r["expected"]]
    manual = [r for r in rows if not r["expected"]]
    return {"mode": mode, "dataset": "虚构客户 v1", "n": len(rows),
            "at": datetime.now(timezone.utc).isoformat(), "model": os.getenv("LLM_MODEL") if mode == "live" else None,
            "rates_per_million": [input_rate, output_rate] if mode == "live" else None,
            "citation_exact_on_answerable": mean(r["passed"] for r in answers),
            "handoff_recall": mean(r["passed"] for r in manual),
            "mean_ms": mean(r["elapsed_ms"] for r in rows),
            "mean_estimated_cost": mean(r["estimated_cost"] for r in rows) if all(r["estimated_cost"] is not None for r in rows) else None,
            "release": "进入人工逐句核查" if all(r["passed"] for r in rows) else "保留当前试点范围并复核失败项",
            "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["template", "offline", "live"], default="offline")
    parser.add_argument("--input-rate", type=float, help="每百万输入 token 单价")
    parser.add_argument("--output-rate", type=float, help="同币种每百万输出 token 单价")
    args = parser.parse_args()
    if args.mode == "live" and not all(os.getenv(k) for k in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")):
        parser.error("真实评测需要 Demos/.env 的三个 LLM 配置项")
    if any(x is not None and x < 0 for x in (args.input_rate, args.output_rate)):
        parser.error("单价应为非负数")
    report = evaluate(args.mode, args.input_rate, args.output_rate)
    folder = Path(__file__).parent / "logs"
    folder.mkdir(exist_ok=True)
    path = folder / f"{args.mode}-{time.time_ns()}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))
    print(path)


if __name__ == "__main__":
    main()
