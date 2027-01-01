#!/usr/bin/env python3
"""Generate the suite report without inventing missing experiment results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CAPABILITIES = [
    "Capacity scaling",
    "Distractor robustness",
    "Transfer",
    "Composition",
    "Continual revision",
    "Adaptive compute",
]


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for run in args.run:
        runs.append({"run": str(run), "config": read(run / "config.json"), "metrics": read(run / "metrics.json")})

    blocked = any(item["metrics"].get("status") == "BLOCKED" for item in runs)
    verdict = "BLOCKED" if blocked or not runs else "NOT SUPPORTED"
    payload = {
        "benchmark_version": "ghost-paradigm-1",
        "verdict": verdict,
        "runs": runs,
        "capabilities": [
            {"capability": capability, "verdict": "BLOCKED" if verdict == "BLOCKED" else "NOT SUPPORTED"}
            for capability in CAPABILITIES
        ],
        "gates": [
            {"gate": number, "verdict": verdict}
            for number in range(1, 6)
        ],
    }
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# LANA-GHOST benchmark report",
        "",
        f"Verdict: {verdict}",
        "",
        "No capability is marked supported without a completed, validated run.",
        "",
        "| Capability | Verdict |",
        "| --- | --- |",
    ]
    lines.extend(f"| {capability} | {verdict} |" for capability in CAPABILITIES)
    lines.extend([
        "",
        "| Gate | Verdict |",
        "| --- | --- |",
    ])
    lines.extend(f"| {number} | {verdict} |" for number in range(1, 6))
    lines.extend([
        "",
        "Meaning: the report distinguishes missing execution evidence from a failed hypothesis.",
    ])
    (args.output_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
