#!/usr/bin/env python3
"""Deterministic manifest and learned-state accounting helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def stable_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_manifest(path: Path, *, seed: int, task_instance: int, rows: list[dict]) -> str:
    payload = {
        "seed": seed,
        "task_instance": task_instance,
        "row_count": len(rows),
        "rows": rows,
    }
    digest = stable_hash(payload)
    payload["manifest_hash"] = digest
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return digest


def tensor_payload_bytes(tensors: list[dict]) -> int:
    total = 0
    for tensor in tensors:
        elements = 1
        for dimension in tensor["shape"]:
            elements *= dimension
        total += elements * tensor["dtype_bytes"]
    return total


def learned_state_record(*, tensors: list[dict], resident: list[str], active: list[str]) -> dict:
    by_name = {tensor["name"]: tensor for tensor in tensors}

    def size(names: list[str]) -> int:
        return tensor_payload_bytes([by_name[name] for name in names])

    return {
        "total_serialized_learned_state_bytes": tensor_payload_bytes(tensors),
        "resident_learned_state_bytes": size(resident),
        "active_learned_state_bytes": size(active),
        "total_learned_parameters": sum(
            tensor_payload_bytes([tensor]) // tensor["dtype_bytes"] for tensor in tensors
        ),
        "resident_learned_parameters": sum(
            tensor_payload_bytes([by_name[name]]) // by_name[name]["dtype_bytes"]
            for name in resident
        ),
        "active_learned_parameters": sum(
            tensor_payload_bytes([by_name[name]]) // by_name[name]["dtype_bytes"]
            for name in active
        ),
    }


if __name__ == "__main__":
    example = [
        {"name": "w", "shape": [2, 3], "dtype_bytes": 8},
        {"name": "b", "shape": [2], "dtype_bytes": 8},
    ]
    result = learned_state_record(tensors=example, resident=["w"], active=["b"])
    assert result["total_serialized_learned_state_bytes"] == 64
    assert result["resident_learned_state_bytes"] == 48
    assert result["active_learned_state_bytes"] == 16
    print("OK: learned-state accounting self-check")
