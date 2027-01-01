#!/usr/bin/env python3
"""Small dependency-free validator for GHOST result contracts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


REQUIRED_CONFIG = {
    "benchmark_version",
    "lana_version",
    "lana_commit",
    "hardware",
    "vm_limits",
    "seed",
    "task_instance",
    "train_manifest_hash",
    "validation_manifest_hash",
    "test_manifest_hash",
    "route_mode",
    "composition_mode",
}

REQUIRED_RESOURCE = {
    "total_learned_parameters",
    "total_serialized_learned_state_bytes",
    "resident_learned_parameters",
    "resident_learned_state_bytes",
    "active_learned_parameters",
    "active_learned_state_bytes",
    "peak_RSS",
}

REQUIRED_SUITE_CONFIG = {
    "benchmark_version",
    "lana_commit",
    "hardware",
    "vm_limits",
    "seeds",
    "task_instances_per_seed",
    "status",
}


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate(config: dict, metrics: dict) -> list[str]:
    errors = []
    if config.get("status") == "blocked" and metrics.get("status") == "BLOCKED":
        errors.extend(
            f"suite config missing {key}"
            for key in sorted(REQUIRED_SUITE_CONFIG - config.keys())
        )
        if not config.get("block_reason"):
            errors.append("blocked suite result needs block_reason")
        return errors
    errors.extend(f"config missing {key}" for key in sorted(REQUIRED_CONFIG - config.keys()))
    errors.extend(
        f"metrics missing {key}" for key in sorted(REQUIRED_RESOURCE - metrics.keys())
    )
    if config.get("route_mode") == "learned":
        if config.get("oracle_identity_supplied", False):
            errors.append("learned route cannot receive oracle identity")
        if config.get("hard_wired_mapping", False):
            errors.append("learned route cannot use a hard-wired mapping")
    if config.get("composition_mode") == "learned":
        if config.get("withheld_chain_supplied", False):
            errors.append("learned composition cannot receive the withheld chain")
    if metrics.get("active_learned_parameters", 0) > metrics.get(
        "total_learned_parameters", 0
    ):
        errors.append("active parameters exceed total parameters")
    if metrics.get("resident_learned_parameters", 0) > metrics.get(
        "total_learned_parameters", 0
    ):
        errors.append("resident parameters exceed total parameters")
    for key in REQUIRED_RESOURCE:
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            errors.append(f"metrics {key} must be a finite non-negative number")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    args = parser.parse_args()
    errors = validate(load(args.config), load(args.metrics))
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("OK: result contract is valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
