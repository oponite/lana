"""Device totals in `lana run --stats` (D044): exact counts for a small program, zero without a
device, and identical program output with and without --stats.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-device-stats-"))


def run(source, stats=True):
    path = WORK / "program.lana"
    path.write_text(source)
    result = subprocess.run([CLI, "run", str(path), *(["--stats"] if stats else [])],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    found = re.search(r"LANAVM_STATS (\{.*\})", result.stderr)
    return result.stdout, json.loads(found.group(1))["device"] if found else None


# Without a device, every total is zero.
cpu_out, cpu = run('let x = tensor([[1, 2], [3, 4]], dtype: "f32");\nprint(x + x);\n')
assert cpu == {"dispatches": 0, "uploads": 0, "upload_bytes": 0, "reads": 0, "waits": 0}, cpu

if sys.platform == "darwin":
    source = (
        'let token = grant(capability("gpu"), "use");\n'
        'let x = to_device(tensor([[1, 2, 3], [4, 5, 6]], dtype: "f32"), "metal", token);\n'  # 1 upload, 24 bytes
        "let y = x + x;\n"  # 1 dispatch
        "let z = sum(y, 0);\n"  # 1 dispatch, queued with the first (D046)
        "print(to_cpu(y));\n"  # 6 reads; one wait for both dispatches
        "print(y[1, 2]);\n"  # 1 read
        "print(to_cpu(x));\n"  # 6 reads: an uploaded tensor keeps no CPU copy (D045)
        "print(to_cpu(z));\n"  # 3 reads
    )
    out, device = run(source)
    assert device == {"dispatches": 2, "uploads": 1, "upload_bytes": 24, "reads": 16, "waits": 1}, device
    plain, none = run(source, stats=False)
    assert none is None and plain == out, "--stats changed the program output"
    print(f"device stats: {device}")
print("DEVICE_STATS_PASS")
