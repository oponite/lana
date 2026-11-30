"""Device views stay on the device (D053), macOS only.

Each device operation runs on views of a Metal tensor (an indexed row, a slice, a transpose) and on
contiguous Metal tensors holding the same values. A view is first copied on the device into a
contiguous tensor, so both give bit-identical results; and with nothing printed, the views cost no
host reads (`--stats` device reads 0), where before D053 each view element was read on the host.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from gpu import GPU

if not GPU:
    print("DEVICE_VIEWS_SKIP: Metal only")
    sys.exit(0)

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-device-views-"))

# Distinct values, exact in f32 and f16.
X = [[[(a * 48 + b * 8 + c - 90) / 64 for c in range(8)] for b in range(6)] for a in range(4)]
B = [[((r * 3 + c) % 7 - 3) / 8 for c in range(5)] for r in range(8)]
W = [1 + i / 8 for i in range(8)]
(WORK / "data.json").write_text(json.dumps({"x": X, "b": B, "w": W}))
PRELUDE = f"""let token = grant(capability("gpu"), "use");
fn dev(t, token) {{ return to_device(t, "gpu", token); }}
let d = result_value(json_parse(read_text({json.dumps(str(WORK / "data.json"))})));
let xc = tensor(d["x"], dtype: "f32");
let x = dev(xc, token);
let b = dev(tensor(d["b"], dtype: "f32"), token);
let w = dev(tensor(d["w"], dtype: "f32"), token);
let ids = dev(tensor([1, 0, -1], dtype: "f32"), token);
"""
# name -> (view on the device, the same values built on the CPU and uploaded contiguous)
VIEWS = {
    "row": ("x[1]", "dev(reshape(xc[1], [6, 8]), token)"),
    "slice": ("x[1:3, 2:5]", "dev(reshape(xc[1:3, 2:5], [2, 3, 8]), token)"),
    "transpose": ("transpose(x[2])", "dev(reshape(transpose(xc[2]), [8, 6]), token)"),
}
# Every view holds 48 elements. The row view is [6, 8]; the transpose is [8, 6].
OPS = {
    "reshape": "reshape(v, [48])",
    "concat": "concat(v, v, 0)",
    "gather": "gather(v, ids, 0)",
    "exp": "exp(v)",
    "sum": "sum(v, 0)",
    "softmax": "softmax(v, -1)",
    "cast": 'cast(v, "f16")',
    "silu_mul": "silu_mul(v, v)",
    "topk": "topk(v, 3)[0]",
}
EXTRA = {
    "row": {"rms_norm": "rms_norm(v, w, 0.000001)", "matmul": "matmul(v, b)"},
    "slice": {},
    "transpose": {"matmul": "matmul(v, m6)"},
}


def program(kind, mode):
    """mode "view" or "contiguous" prints every result; "silent" runs the views and prints nothing."""
    view, contiguous = VIEWS[kind]
    source = PRELUDE + 'let m6 = dev(tensor([[1, 0], [0, 1], [1, 1], [2, 0], [0, 2], [1, 2]], dtype: "f32"), token);\n'
    source += f"let v = {contiguous if mode == 'contiguous' else view};\n"
    ops = {**OPS, **EXTRA[kind]}
    names = sorted(ops)
    for i, name in enumerate(names):
        source += f"let r{i} = {ops[name]};\n"
        if mode != "silent":
            source += f"print(to_cpu(r{i}));\n"
    return source, names


def run(source):
    path = WORK / "program.lana"
    path.write_text(source)
    result = subprocess.run([CLI, "run", str(path), "--stats"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    stats = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))["device"]
    return result.stdout.splitlines(), stats


for kind in VIEWS:
    on_views, names = program(kind, "view")
    on_copies, _ = program(kind, "contiguous")
    silent, _ = program(kind, "silent")
    got, _ = run(on_views)
    want, _ = run(on_copies)
    for name, a, b in zip(names, got, want):
        assert a == b, (kind, name, a, b)
    assert len(got) == len(names), (kind, got)
    _, stats = run(silent)
    assert stats["reads"] == 0, (kind, stats)
    print(f"device views {kind}: {len(names)} operations identical to contiguous inputs, 0 host reads")
print("DEVICE_VIEWS_PASS")
