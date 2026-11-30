"""Queued device work under the memory limit (tests/regression/gc_queued_device_pass.lana): a long
chain with no outside effect queues more than the limit, and a refused allocation finishes the
queued work and retries. Metal only; elsewhere the program has no device to queue on."""
import pathlib
import subprocess
import sys
from gpu import GPU

CLI = sys.argv[1]
if not GPU:
    print("QUEUED_PRESSURE_SKIP (no Metal)")
    sys.exit(0)
source = pathlib.Path(__file__).resolve().parent / "regression/gc_queued_device_pass.lana"
result = subprocess.run([CLI, "run", str(source), "--memory-limit-mib", "128"],
                        capture_output=True, text=True, timeout=300)
assert result.returncode == 0, result.stderr[-800:]
assert result.stdout.splitlines() == [str(1024 * 1024 * 201), "GC_QUEUED_DEVICE_PASS"], result.stdout
print("QUEUED_PRESSURE_PASS")
