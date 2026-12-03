#!/usr/bin/env python3
"""Native finite Information reload, sampling, immutability, and publication."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

cli, source = sys.argv[1:]
reader = str(Path(source).with_name("dataset_values_reader.lana"))


def files(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(path).rglob("*") if p.is_file()}


with tempfile.TemporaryDirectory(prefix="lana-dataset-values-") as directory:
    store = Path(directory) / "store"

    def run(mode, error=None, program=source):
        result = subprocess.run([cli, "run", program, "--seed", "42", "--", str(store), mode],
                                env=dict(os.environ), capture_output=True, text=True, timeout=60)
        output = result.stdout + result.stderr
        if error:
            assert result.returncode and error in output, (mode, output)
            return None
        assert result.returncode == 0, (mode, output)
        return result.stdout

    assert "DATASET_VALUES_WRITTEN" in run("write")
    original = files(store)
    first = run("read")
    second = run("read")
    assert first == second, "same seed must replay the same native sample sequence"
    draws = json.loads(first.splitlines()[0])
    assert len(draws) == 128 and set(draws) == {10, 20}
    assert json.loads(run("read", program=reader)) == draws
    run("sample_possibility", "LANA_ERR_UNSUPPORTED_OPERATION", program=reader)
    assert files(store) == original, "read and sample must not change store files"
    for mode, error in [
        ("wrong_type", "LANA_ERR_TYPE"), ("corrupt", "LANA_ERR_CORRUPTION"),
        ("resolve", "LANA_ERR_UNRESOLVED_VALUE"),
        ("sample_possibility", "LANA_ERR_UNSUPPORTED_OPERATION"),
        ("independent", "LANA_ERR_UNSUPPORTED_OPERATION"),
        ("separate_load", "LANA_ERR_UNSUPPORTED_OPERATION"),
        ("mutate", "LANA_ERR_UNSUPPORTED_OPERATION"),
        ("mutate_array", "LANA_ERR_UNSUPPORTED_OPERATION"),
        ("mutate_row", "LANA_ERR_UNSUPPORTED_OPERATION"),
        ("mutate_nested", "LANA_ERR_UNSUPPORTED_OPERATION"),
    ]:
        run(mode, error)
        assert files(store) == original, mode
    run("publish")
    assert files(store) != original, "explicit output publication must write"
    after_publish = files(store)
    run("retry_publish")
    assert files(store) == after_publish, "cross-process identical publication retry must not write"
    assert run("read") == first, "source law and seeded draws survive output publication"
    assert files(store) == after_publish
    print(f"128 native draws: 10={draws.count(10)}, 20={draws.count(20)}")
print("DATASET_VALUES_PASS")
