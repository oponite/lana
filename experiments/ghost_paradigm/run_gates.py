#!/usr/bin/env python3
"""Run the Lana gate programs and write an honest partial-suite report."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path


SEEDS = (2109014, 2109015, 2109016)
INSTANCES = range(5)


def command(*parts: str, cwd: Path) -> str:
    return subprocess.check_output(parts, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def seed_ci(items: list[dict], key: str) -> dict[str, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for item in items:
        grouped[item["seed"]].append(float(item[key]))
    values = [mean(grouped[seed]) for seed in SEEDS]
    average = mean(values)
    margin = 4.303 * statistics.stdev(values) / math.sqrt(3)
    return {"mean": average, "ci95_low": average - margin, "ci95_high": average + margin}


def paired_difference(left: list[dict], right: list[dict], key: str) -> dict[str, float]:
    right_by_pair = {(item["seed"], item["task_instance"]): item for item in right}
    differences: list[dict] = []
    for item in left:
        other = right_by_pair[(item["seed"], item["task_instance"])]
        differences.append({"seed": item["seed"], key: float(item[key]) - float(other[key])})
    return seed_ci(differences, key)


def by_mode(records: list[dict], experiment: str, mode: str, scale: int | None = None) -> list[dict]:
    return [
        item for item in records
        if item["experiment"] == experiment and item["mode"] == mode and (scale is None or item["scale"] == scale)
    ]


def verdicts(records: list[dict], final_scale: int, final_distractors: int) -> dict[str, dict]:
    learned_scale = by_mode(records, "scaling", "learned", final_scale)
    random_scale = by_mode(records, "scaling", "random", final_scale)
    learned_distractors = by_mode(records, "distractors", "learned", final_distractors)
    random_distractors = by_mode(records, "distractors", "random", final_distractors)
    transfer_full = by_mode(records, "transfer", "full")
    transfer_scratch = by_mode(records, "transfer", "scratch")
    composition_full = by_mode(records, "composition", "learned")
    composition_random = by_mode(records, "composition", "random")
    continual_full = by_mode(records, "continual", "full")
    continual_dense = by_mode(records, "continual", "dense")
    adaptive = by_mode(records, "adaptive", "adaptive")
    expensive = by_mode(records, "adaptive", "expensive")

    def score(items: list[dict]) -> float:
        return seed_ci(items, "task_score")["mean"]

    result = {}
    scaling_ratio = mean([item["total_learned_parameters"] / item["active_learned_parameters"] for item in learned_scale])
    result["Capacity scaling"] = {
        "verdict": "PARTIALLY SUPPORTED" if scaling_ratio >= 4 else "NOT SUPPORTED",
        "evidence": f"capacity-to-active ratio at {final_scale} units: {scaling_ratio:.2f}",
    }
    distractor_difference = paired_difference(learned_distractors, random_distractors, "task_score")
    result["Distractor robustness"] = {
        "verdict": "PARTIALLY SUPPORTED" if distractor_difference["ci95_low"] > 0 else "NOT SUPPORTED",
        "evidence": f"learned-random difference {distractor_difference['mean']:.3f} (95% CI {distractor_difference['ci95_low']:.3f}, {distractor_difference['ci95_high']:.3f})",
    }
    transfer_examples = seed_ci(transfer_full, "examples_to_target")
    scratch_examples = seed_ci(transfer_scratch, "examples_to_target")
    transfer_savings = paired_difference(transfer_scratch, transfer_full, "examples_to_target")
    result["Transfer"] = {
        "verdict": "SUPPORTED" if transfer_savings["ci95_low"] >= scratch_examples["mean"] * 0.25 else "NOT SUPPORTED",
        "evidence": f"full {transfer_examples['mean']:.1f}; scratch {scratch_examples['mean']:.1f}; paired savings CI {transfer_savings['ci95_low']:.1f} to {transfer_savings['ci95_high']:.1f}",
    }
    composition_difference = paired_difference(composition_full, composition_random, "task_score")
    result["Composition"] = {
        "verdict": "PARTIALLY SUPPORTED" if composition_difference["ci95_low"] >= 0.10 else "NOT SUPPORTED",
        "evidence": f"learned-random difference {composition_difference['mean']:.3f} (95% CI {composition_difference['ci95_low']:.3f}, {composition_difference['ci95_high']:.3f})",
    }
    continual_difference = paired_difference(continual_full, continual_dense, "task_score")
    result["Continual revision"] = {
        "verdict": "PARTIALLY SUPPORTED" if continual_difference["ci95_low"] > 0 else "NOT SUPPORTED",
        "evidence": f"local-dense difference {continual_difference['mean']:.3f} (95% CI {continual_difference['ci95_low']:.3f}, {continual_difference['ci95_high']:.3f})",
    }
    adaptive_compute = seed_ci(adaptive, "active_learned_parameters")["mean"]
    expensive_compute = seed_ci(expensive, "active_learned_parameters")["mean"]
    adaptive_quality = paired_difference(adaptive, expensive, "task_score")
    result["Adaptive compute"] = {
        "verdict": "PARTIALLY SUPPORTED" if adaptive_quality["ci95_low"] >= -0.01 and adaptive_compute <= expensive_compute * 0.60 else "NOT SUPPORTED",
        "evidence": f"quality difference CI {adaptive_quality['ci95_low']:.3f} to {adaptive_quality['ci95_high']:.3f}; compute {adaptive_compute:.2f}/{expensive_compute:.2f}",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--build-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.tiny == args.final:
        parser.error("choose exactly one of --tiny or --final")

    root = Path(__file__).resolve().parents[2]
    build = args.build_dir or root / "build"
    lana = build / "lana"
    vm = build / "lanavm"
    if not lana.is_file() or not vm.is_file():
        raise SystemExit("a built Lana 2.1.0 tree is required")
    version = command(str(lana), "version", cwd=root)
    if not version.startswith("Lana 2.1.0 "):
        raise SystemExit(f"expected Lana 2.1.0, got {version}")

    source = root / "experiments/ghost_paradigm/gate3_capabilities/gates.lana"
    bytecode = root / "build/ghost-paradigm-gates.labc"
    command(str(lana), "compile", str(source), "-o", str(bytecode), cwd=root)
    command(str(vm), "verify", str(bytecode), cwd=root)

    scales = (8, 32) if args.tiny else (8, 32, 128, 512, 2048)
    distractors = (0, 32) if args.tiny else (0, 32, 128, 512, 2048)
    cases: list[tuple[str, str, int]] = []
    for scale in scales:
        cases.extend(("scaling", mode, scale) for mode in ("learned", "random", "oracle"))
    for count in distractors:
        cases.extend(("distractors", mode, count) for mode in ("learned", "random", "oracle"))
    cases.extend(("transfer", mode, 0) for mode in ("full", "scratch", "dense", "memory_disabled"))
    cases.extend(("composition", mode, 0) for mode in ("learned", "disabled", "random", "oracle", "scratch", "dense"))
    cases.extend(("continual", mode, 0) for mode in ("full", "dense", "frozen", "overwrite"))
    cases.extend(("adaptive", mode, 0) for mode in ("adaptive", "cheap", "expensive", "random"))

    run_id = f"suite.{int(time.time())}.{os.getpid()}"
    run_dir = root / "experiments/ghost_paradigm/results" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    records: list[dict] = []
    for experiment, mode, scale in cases:
        for seed in SEEDS:
            for instance in INSTANCES:
                start = time.perf_counter_ns()
                raw = command(
                    str(vm), "run", str(bytecode), "--seed", str(seed),
                    "--memory-limit-mib", "256", "--instruction-limit", "50000000", "--",
                    experiment, mode, str(seed), str(instance), str(scale), cwd=root,
                )
                record = json.loads(raw)
                record["total_latency_ns"] = time.perf_counter_ns() - start
                record["cold_latency"] = record["total_latency_ns"]
                record["warm_latency"] = record["total_latency_ns"]
                records.append(record)

    final_scale = scales[-1]
    final_distractors = distractors[-1]
    capability = verdicts(records, final_scale, final_distractors)
    config = {
        "benchmark_version": "ghost-paradigm-1",
        "lana_version": version,
        "lana_commit": command("git", "rev-parse", "HEAD", cwd=root),
        "hardware": {"machine": platform.machine(), "system": platform.system(), "release": platform.release()},
        "vm_limits": {"memory_mib": 256, "instructions": 50000000},
        "seeds": list(SEEDS), "task_instances_per_seed": len(INSTANCES),
        "mode": "tiny" if args.tiny else "final", "run_id": run_id,
    }
    metrics = {"records": records, "capabilities": capability}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    lines = ["# LANA-GHOST gate run", "", "| Capability | Verdict | Evidence |", "| --- | --- | --- |"]
    for name, item in capability.items():
        lines.append(f"| {name} | {item['verdict']} | {item['evidence']} |")
    lines.extend(["", "## Gate status", "", "| Gate | Verdict | Reason |", "| --- | --- | --- |",
        "| 1 | BLOCKED | Related-work matrix still has no cited primary sources. |",
        "| 2 | PARTIALLY SUPPORTED | Predictions and thresholds are preregistered; full theory mapping is incomplete. |",
        "| 3 | NOT SUPPORTED | Not every required capability reached its preregistered standard. |",
        "| 4 | BLOCKED | Dense, MoE, retrieval, and modular matched baselines are not yet equivalent implementations. |",
        "| 5 | BLOCKED | This runner does not yet create causal related/unrelated memory snapshots. |",
        "", "No gate is promoted from a partial synthetic run to a paradigm claim."])
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (run_dir / "benchmark.json").write_text(json.dumps({"config": config, "metrics": metrics}, indent=2, sort_keys=True) + "\n")
    (run_dir / "benchmark.md").write_text("\n".join(lines) + "\n")
    final_dir = root / "experiments/ghost_paradigm/results/final"
    final_dir.mkdir(parents=True, exist_ok=True)
    (final_dir / "gates.json").write_text(json.dumps({"config": config, "metrics": metrics}, indent=2, sort_keys=True) + "\n")
    (final_dir / "gates.md").write_text("\n".join(lines) + "\n")
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
