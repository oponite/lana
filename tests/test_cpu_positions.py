"""CPU positions for device rope and attention (D054), macOS only.

rope and attention on Metal take positions on the CPU or on the device, with identical results. With
CPU positions, nothing is read back from the device (`--stats` device reads 0), where device
positions are read back by the host checks. Attention is checked in its single form and in both
block forms: blocks read in place (every block but the last a multiple of 256 rows) and blocks joined
first. Positions on another device than the CPU or the operand's are refused.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from gpu import BACKEND, GPU

if not GPU:
    print("CPU_POSITIONS_SKIP: Metal only")
    sys.exit(0)

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-cpu-positions-"))
T, H, KV, D = 3, 4, 2, 64
# Keys: one in-place pair of blocks (256 + 4 rows) and one joined pair (5 + 4 rows).
q = [[[((t * 7 + h * 3 + d) % 11 - 5) / 8 for d in range(D)] for h in range(H)] for t in range(T)]


def rows(n, seed):
    return [[[((r * 5 + h * 13 + d + seed) % 9 - 4) / 16 for d in range(D)] for h in range(KV)] for r in range(n)]


(WORK / "data.json").write_text(json.dumps({"q": q, "a": rows(256, 1), "b": rows(4, 2), "c": rows(5, 3)}))
PRELUDE = f"""let token = grant(capability("gpu"), "use");
fn dev(t, token) {{ return to_device(t, "gpu", token); }}
let d = result_value(json_parse(read_text({json.dumps(str(WORK / "data.json"))})));
let q = dev(tensor(d["q"], dtype: "f32"), token);
let a = dev(cast(tensor(d["a"], dtype: "f32"), "f16"), token);
let b = dev(cast(tensor(d["b"], dtype: "f32"), "f16"), token);
let c = dev(cast(tensor(d["c"], dtype: "f32"), "f16"), token);
let host = tensor([258, 259, 7], dtype: "f32");
let short = tensor([1, 6, 8], dtype: "f32");
let tiny = tensor([0, 3, 4], dtype: "f32");
"""
# Each line computes one result: `p` indexes the in-place blocks (260 keys), `ps` the joined
# blocks (9 keys), `pt` the single form (5 keys).
OPS = [
    "rope(q, p, 10000)",
    "attention(q, c, c, pt)",
    "attention(q, [a, b], [a, b], p)",
    "attention(q, [c, b], [c, b], ps)",
]


def program(where, printing):
    source = PRELUDE
    if where == "cpu":
        source += "let p = host;\nlet ps = short;\nlet pt = tiny;\n"
    else:
        source += "let p = dev(host, token);\nlet ps = dev(short, token);\nlet pt = dev(tiny, token);\n"
    for i, op in enumerate(OPS):
        source += f"let r{i} = {op};\n"
        source += f"print(to_cpu(r{i}));\n" if printing else ""
    return source


def run(source):
    path = WORK / "program.lana"
    path.write_text(source)
    result = subprocess.run([CLI, "run", str(path), "--stats"], capture_output=True, text=True, timeout=120)
    stats = re.search(r"LANAVM_STATS (\{.*\})", result.stderr)
    return result, json.loads(stats.group(1))["device"] if stats else None


cpu, _ = run(program("cpu", True))
assert cpu.returncode == 0, cpu.stderr[-2000:]
device, _ = run(program(BACKEND, True))
assert device.returncode == 0, device.stderr[-2000:]
assert cpu.stdout.splitlines() == device.stdout.splitlines(), "CPU and device positions differ"
assert len(cpu.stdout.splitlines()) == len(OPS)
silent, stats = run(program("cpu", False))
assert silent.returncode == 0, silent.stderr[-2000:]
assert stats["reads"] == 0, stats
_, device_stats = run(program(BACKEND, False))
assert device_stats["reads"] > 0, device_stats  # the host checks read device positions back

# Device positions with CPU operands are refused, as is a non-f32 host positions tensor.
FAILURES = [
    ('rope(to_cpu(q), dev(host, token), 10000)', "LANA_ERR_INVALID_PARAMETERS"),
    ('attention(to_cpu(q), to_cpu(c), to_cpu(c), dev(tiny, token))', "LANA_ERR_INVALID_PARAMETERS"),
    ('attention(q, [a, b], [a, b], cast(host, "f64"))', "LANA_ERR_TYPE"),
    ('attention(q, [a, b], [a, b], tensor([[258, 259, 7]], dtype: "f32"))', "LANA_ERR_INVALID_PARAMETERS"),
]
for expression, error in FAILURES:
    result, _ = run(PRELUDE + f"let r = {expression};\nprint(shape(r));\n")
    assert result.returncode != 0 and error in result.stderr, (expression, result.stdout, result.stderr[-400:])
print(f"CPU_POSITIONS_PASS: {len(OPS)} operations identical with CPU or device positions, 0 host reads")
