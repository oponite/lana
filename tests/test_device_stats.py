"""Device totals in `lana run --stats` (D044) and tensor cache totals (D047): exact counts for small
programs, zero without a device or cache, and identical program output with and without --stats.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from gpu import GPU

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-device-stats-"))


def run(source, stats=True):
    path = WORK / "program.lana"
    path.write_text(source)
    result = subprocess.run([CLI, "run", str(path), *(["--stats"] if stats else [])],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    found = re.search(r"LANAVM_STATS (\{.*\})", result.stderr)
    stats = json.loads(found.group(1)) if found else None
    return result.stdout, stats and stats["device"], stats and stats["cache"]


# Without a device, every total is zero.
cpu_out, cpu, no_cache = run('let x = tensor([[1, 2], [3, 4]], dtype: "f32");\nprint(x + x);\n')
assert cpu == {"dispatches": 0, "uploads": 0, "upload_bytes": 0, "reads": 0, "waits": 0}, cpu
assert no_cache == {"hits": 0, "misses": 0, "bytes_loaded": 0, "evictions": 0}, no_cache

# A CPU cache with room for two 16-byte entries: A and B miss, A hits, C misses and removes B.
weights = WORK / "w.bin"
weights.write_bytes(bytes(range(64)))
source = (
    'let token = grant(capability("gpu"), "use");\n'
    'let c = tensor_cache(32, "cpu", token);\n'
    f'let w = {json.dumps(str(weights))};\n'
    'let a = cache_get(c, w, "u32", [4], 0);\n'
    'let b = cache_get(c, w, "u32", [4], 16);\n'
    'let a2 = cache_get(c, w, "u32", [4], 0);\n'
    'let d = cache_get(c, w, "u32", [4], 32);\n'
    'print(d[0]);\n'
)
out, _, cache = run(source)
assert cache == {"hits": 1, "misses": 3, "bytes_loaded": 48, "evictions": 1}, cache
plain, _, none = run(source, stats=False)
assert none is None and plain == out, "--stats changed the program output"
print(f"cache stats: {cache}")

if GPU:
    source = (
        'let token = grant(capability("gpu"), "use");\n'
        'let x = to_device(tensor([[1, 2, 3], [4, 5, 6]], dtype: "f32"), "gpu", token);\n'  # 1 upload, 24 bytes
        "let y = x + x;\n"  # 1 dispatch
        "let z = sum(y, 0);\n"  # 1 dispatch, queued with the first (D046)
        "print(to_cpu(y));\n"  # 6 reads; at most one wait for both dispatches
        "print(y[1, 2]);\n"  # 1 read
        "print(to_cpu(x));\n"  # 6 reads: an uploaded tensor keeps no CPU copy (D045)
        "print(to_cpu(z));\n"  # 3 reads
    )
    out, device, _ = run(source)
    # A wait counts only when the device has not finished yet: at most one, none on a fast device.
    waits = device.pop("waits")
    assert device == {"dispatches": 2, "uploads": 1, "upload_bytes": 24, "reads": 16} and waits <= 1, (device, waits)
    plain, none, _ = run(source, stats=False)
    assert none is None and plain == out, "--stats changed the program output"
    print(f"device stats: {device}")
print("DEVICE_STATS_PASS")
