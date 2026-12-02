"""RMSNorm, per-head q/k norm and SiLU composed in Lana source on Metal, and the rms_norm and
silu_mul built-ins (D046) on Metal and on the CPU, checked against numpy f64.

numpy is a test-only reference dependency; the check skips without it or without macOS.
Each bound is built from the frozen per-operation bounds of the GPU kernels, exp 2 ulp and
sqrt 0.5 ulp in f32 (u = 2**-24); the derivation is beside each check.
"""
import json
import pathlib
import subprocess
import sys
import tempfile
from gpu import BACKEND, GPU

try:
    import numpy as np
except ImportError:
    np = None

if not GPU or np is None:
    print("METAL_RMSNORM_SILU_SKIP: requires macOS Metal and numpy")
    sys.exit(0)

T, K, H = 3, 2048, 768
HEADS, KV_HEADS, D = 32, 4, 128
U = 2.0**-24
TINY = 2 * float(np.finfo(np.float32).tiny)

# Inputs come from an integer formula that Lana and numpy evaluate identically in f64.
# Large literals would exceed the compiler's 256-register limit for main.
GENERATOR = """fn table(rows, cols, salt, scale, shift) {
    let out = [];
    let i = 0;
    while (i < rows) {
        let row = [];
        let j = 0;
        while (j < cols) {
            let a = (i * cols + j + salt) * 7919;
            array_push(row, (a - floor(a / 10007) * 10007) / 10007 * scale + shift);
            j = j + 1;
        }
        array_push(out, row);
        i = i + 1;
    }
    return out;
}
"""


def table(rows, cols, salt, scale, shift):
    a = (np.arange(rows * cols, dtype=np.float64).reshape(rows, cols) + salt) * 7919
    return (a - np.floor(a / 10007) * 10007) / 10007 * scale + shift


# name: (rows, cols, salt, scale, shift, dtype); a weight (name ending in w) is the single row of a 1 x n table.
inputs = {
    "x": (T, K, 1, 18, -9, "f32"),
    "w": (1, K, 2, 1, 0.5, "f16"),
    "gate": (T, H, 3, 40, -20, "f32"),
    "up": (T, H, 4, 4, -2, "f32"),
    "q": (T, HEADS * D, 5, 16, -8, "f32"),
    "k": (T, KV_HEADS * D, 6, 30, -15, "f32"),
    "qw": (1, D, 7, 2, 0.25, "f16"),
    "kw": (1, D, 8, 1, 0.5, "f16"),
}
program = GENERATOR + 'let token = grant(capability("gpu"), "use");\n'
values = []
for name, (rows, cols, salt, scale, shift, dtype) in inputs.items():
    a = table(rows, cols, salt, scale, shift)
    index = "[0]" if name.endswith("w") else ""
    values.append((a[0] if index else a).astype(np.float16 if dtype == "f16" else np.float32))
    program += (
        f"let {name} = to_device(tensor(table({rows}, {cols}, {salt}, {scale}, {shift}){index}, "
        f'dtype: "{dtype}"), "gpu", token);\n'
    )
x, w, gate, up, q, k, qw, kw = values
for name, (*_, dtype) in inputs.items():
    program += f'print(to_cpu(cast({name}, "f32")));\n' if dtype == "f16" else f"print(to_cpu({name}));\n"
program += (
    f"let rms = sqrt(reshape(mean(x * x, -1), [{T}, 1]) + 0.000001);\n"
    'print(to_cpu(x / rms * cast(w, "f32")));\n'
    "print(to_cpu(gate / (1 + exp(0 - gate)) * up));\n"
)
# Per-head q/k norm: the same RMSNorm over each 128-wide head.
for name, heads in [("q", HEADS), ("k", KV_HEADS)]:
    program += (
        f"let {name}h = reshape({name}, [{T}, {heads}, {D}]);\n"
        f"let {name}r = sqrt(reshape(mean({name}h * {name}h, -1), [{T}, {heads}, 1]) + 0.000001);\n"
        f'print(to_cpu({name}h / {name}r * cast({name}w, "f32")));\n'
    )
# The built-ins on Metal, then on the CPU from host copies of the same inputs.
for place in ["", "to_cpu"]:
    program += (
        f"print(to_cpu(rms_norm({place}(x), {place}(w), 0.000001)));\n"
        f"print(to_cpu(silu_mul({place}(gate), {place}(up))));\n"
        f"print(to_cpu(rms_norm(reshape({place}(q), [{T}, {HEADS}, {D}]), {place}(qw), 0.000001)));\n"
        f"print(to_cpu(rms_norm(reshape({place}(k), [{T}, {KV_HEADS}, {D}]), {place}(kw), 0.000001)));\n"
    )
with tempfile.TemporaryDirectory(prefix="lana-rmsnorm-silu-") as directory:
    source = pathlib.Path(directory) / "rmsnorm_silu.lana"
    source.write_text(program)
    result = subprocess.run([sys.argv[1], "run", str(source)], capture_output=True, text=True, timeout=120)
assert result.returncode == 0, result.stderr
lines = result.stdout.strip().splitlines()
assert len(lines) == len(inputs) + 12, result.stdout[:200]
# Twelve printed digits recover each f32 exactly.
printed = [np.array(json.loads(line), dtype=np.float64).astype(np.float32) for line in lines]
for name, ours, theirs in zip(inputs, values, printed):
    assert np.array_equal(ours.astype(np.float32), theirs), f"input {name} differs from numpy"
normed, mlp, q_normed, k_normed = (a.astype(np.float64) for a in printed[len(inputs):len(inputs) + 4])
builtins = [a.astype(np.float64) for a in printed[len(inputs) + 4:]]

# f64 references on the identical inputs; the source scalar 0.000001 is rounded to f32 first.
x64, w64, g64, u64 = (a.astype(np.float64) for a in (x, w, gate, up))
eps = float(np.float32(0.000001))
reference = x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps) * w64
silu_reference = g64 / (1 + np.exp(-g64)) * u64


def head_norm(a, heads, weight):
    a = a.astype(np.float64).reshape(T, heads, D)
    return a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + eps) * weight.astype(np.float64)

checks = [
    # square u, mean (K+2)u, + eps u, sqrt halves then u, divide u, multiply u, one spare u.
    ("rmsnorm", normed, reference, (K / 2 + 6) * U),
    # exp 2 ulp (4u), 1 + e u, divide u, multiply u, one spare u.
    ("silu*up", mlp, silu_reference, 8 * U),
    # The RMSNorm bound with K = 128, the head width.
    ("q norm", q_normed, head_norm(q, HEADS, qw), (D / 2 + 6) * U),
    ("k norm", k_normed, head_norm(k, KV_HEADS, kw), (D / 2 + 6) * U),
]
for offset, device in [(0, BACKEND), (4, "cpu")]:
    checks += [
        (f"rms_norm {device}", builtins[offset], reference, (K / 2 + 6) * U),
        (f"silu_mul {device}", builtins[offset + 1], silu_reference, 8 * U),
        (f"rms_norm q heads {device}", builtins[offset + 2].reshape(T, HEADS * D).reshape(T, HEADS, D),
         head_norm(q, HEADS, qw), (D / 2 + 6) * U),
        (f"rms_norm k heads {device}", builtins[offset + 3].reshape(T, KV_HEADS, D),
         head_norm(k, KV_HEADS, kw), (D / 2 + 6) * U),
    ]
for name, actual, expected, relative in checks:
    assert actual.shape == expected.shape, (name, actual.shape)
    bound = relative * np.abs(expected) + TINY
    ratio = np.abs(actual - expected) / bound
    worst = int(np.argmax(ratio))
    assert ratio.max() <= 1, (name, worst, actual.flat[worst], expected.flat[worst])
    print(f"{name}: worst error {ratio.max():.2e} of the bound")
print("METAL_RMSNORM_SILU_PASS")
