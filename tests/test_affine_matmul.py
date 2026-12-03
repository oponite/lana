"""affine_matmul (D052) against an independent numpy decode, plus its error contract.

Weights are written as raw bytes in MLX's layout and read back with `read_tensor` and, on Metal,
`cache_get`, so the bf16 read path is checked too. When `mlx` imports, the same bytes are also
checked against `mx.quantized_matmul` on weights from `mx.quantize`, which is how Accelana stores
its models.

numpy is a test-only reference dependency; the reference check skips without it.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from gpu import BACKEND, GPU

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-affine-"))


def run(source):
    path = WORK / "program.lana"
    path.write_text(source)
    return subprocess.run([CLI, "run", str(path)], capture_output=True, text=True, timeout=120)


# Error contract: dtypes, then shapes and devices, then slots, as for gptq_matmul.
PRELUDE = """let x = zeros([1, 64], "f32");
let w = reshape(tensor([0, 0, 0, 0, 0, 0, 0, 0], dtype: "u32"), [1, 8]);
let s = tensor([[1]], dtype: "bf16");
let b = tensor([[0]], dtype: "bf16");
let ws = reshape(w, [1, 1, 8]);
let ss = reshape(s, [1, 1, 1]);
let bs = reshape(b, [1, 1, 1]);
"""
SLOTS = 'tensor({}, dtype: "f32")'
FAILURES = [
    ('affine_matmul(cast(x, "f64"), w, s, b)', "LANA_ERR_TYPE"),
    ('affine_matmul(x, zeros([1, 8], "f32"), s, b)', "LANA_ERR_TYPE"),
    ('affine_matmul(x, w, cast(s, "f16"), b)', "LANA_ERR_TYPE"),
    ('affine_matmul(x, w, s, cast(b, "f32"))', "LANA_ERR_TYPE"),
    ('affine_matmul(zeros([1, 32], "f32"), w, s, b)', "LANA_ERR_INVALID_PARAMETERS"),
    ('affine_matmul(x, w, s, tensor([[0, 0]], dtype: "bf16"))', "LANA_ERR_INVALID_PARAMETERS"),
    ("affine_matmul(x, reshape(w, [8, 1]), s, b)", "LANA_ERR_INVALID_PARAMETERS"),
    (f"affine_matmul(x, w, s, b, {SLOTS.format('[[0]]')})", "LANA_ERR_INVALID_PARAMETERS"),
    (f"affine_matmul(x, ws, ss, bs, {SLOTS.format('[[0.5]]')})", "LANA_ERR_INVALID_PARAMETERS"),
    (f"affine_matmul(x, ws, ss, bs, {SLOTS.format('[[1]]')})", "LANA_ERR_KEY"),
    (f"affine_matmul(x, [w], [s], [b, b], {SLOTS.format('[[0]]')})", "LANA_ERR_INVALID_PARAMETERS"),
    (f"affine_matmul(x, [w], [s], [], {SLOTS.format('[[0]]')})", "LANA_ERR_INVALID_PARAMETERS"),
]
if GPU:
    FAILURES.append(
        ('affine_matmul(to_device(x, "gpu", grant(capability("gpu"), "use")), w, s, b)', "LANA_ERR_INVALID_PARAMETERS")
    )
for expression, error in FAILURES:
    result = run(PRELUDE + f"print({expression});\n")
    assert result.returncode != 0 and error in result.stderr, (expression, result.stderr[-300:])
result = run(PRELUDE + "print(affine_matmul(x, w, s));\n")
assert result.returncode != 0 and "affine_matmul expects" in result.stderr, result.stderr[-300:]

try:
    import numpy as np
except ImportError:
    print("AFFINE_MATMUL_SKIP: numpy reference requires numpy")
    sys.exit(0)

T, N, M, E = 3, 2048, 40, 3
rng = np.random.default_rng(52)


def bf16_bits(values):
    """Round float32 values to bf16 (nearest even) and return the 16-bit patterns."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_value(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


x = rng.normal(0, 4, (T, N)).astype(np.float32)
words = rng.integers(0, 2**32, (E, M, N // 8), dtype=np.uint64).astype(np.uint32)
words[:, 0, :] = 0  # every nibble 0: weight = bias
words[:, 1, :] = 0xFFFFFFFF  # every nibble 15: weight = 15 * scale + bias
scales = bf16_bits(rng.normal(0, 1, (E, M, N // 64)) * 10.0 ** rng.uniform(-3, 0, (E, M, N // 64)))
biases = bf16_bits(rng.normal(0, 1, (E, M, N // 64)) * 10.0 ** rng.uniform(-3, 0, (E, M, N // 64)))
slots = np.array([[2, 0], [2, 2], [1, 0]])
x3 = rng.normal(0, 4, (T, 2, N)).astype(np.float32)

# One file, each expert's w, scales, and biases adjacent, as Accelana stores them.
weights_path = WORK / "weights.bin"
offsets = []
with open(weights_path, "wb") as f:
    for e in range(E):
        entry = []
        for array in (words[e], scales[e], biases[e]):
            entry.append(f.tell())
            f.write(array.astype(array.dtype.newbyteorder("<")).tobytes())
        offsets.append(entry)
    # The stacked form's [E, ...] tensors follow (u32 tensors cannot be joined in Lana).
    stacked_offsets = []
    for array in (words, scales, biases):
        stacked_offsets.append(f.tell())
        f.write(array.astype(array.dtype.newbyteorder("<")).tobytes())


def decode(w, s, b):
    """Independent decode: W[o, i] = s[o, i // 64] * nibble + b[o, i // 64], i = 8r + j."""
    shifts = 4 * np.arange(8, dtype=np.uint32)
    nibbles = ((w[:, :, None] >> shifts) & 15).reshape(w.shape[0], -1).astype(np.float64)
    return nibbles * np.repeat(bf16_value(s), 64, axis=1) + np.repeat(bf16_value(b), 64, axis=1)


READS = "".join(
    f'let w{e} = read_tensor(path, "u32", [{M}, {N // 8}], {offsets[e][0]});\n'
    f'let s{e} = read_tensor(path, "bf16", [{M}, {N // 64}], {offsets[e][1]});\n'
    f'let b{e} = read_tensor(path, "bf16", [{M}, {N // 64}], {offsets[e][2]});\n'
    for e in range(E)
)
(WORK / "data.json").write_text(json.dumps({"x": x.tolist(), "x3": x3.tolist(), "slots": slots.tolist()}))
HEAD = (
    f'let d = result_value(json_parse(read_text("{WORK / "data.json"}")));\n'
    f'let path = "{weights_path}";\n'
    'let x = tensor(d["x"], dtype: "f32");\n'
    'let x3 = tensor(d["x3"], dtype: "f32");\n'
    'let slots = tensor(d["slots"], dtype: "f32");\n'
)
LISTS = "[w0, w1, w2], [s0, s1, s2], [b0, b1, b2]"
STACK = f'let ws = read_tensor(path, "u32", [{E}, {M}, {N // 8}], {stacked_offsets[0]});\n' \
        f'let ss = read_tensor(path, "bf16", [{E}, {M}, {N // 64}], {stacked_offsets[1]});\n' \
        f'let bs = read_tensor(path, "bf16", [{E}, {M}, {N // 64}], {stacked_offsets[2]});\n'
result = run(
    HEAD + READS + STACK +
    'print(dtype(s0));\n'
    'print(affine_matmul(x, w0, s0, b0));\n'
    'print(affine_matmul(x, ws, ss, bs, slots));\n'
    f'print(affine_matmul(x, {LISTS}, slots));\n'
    'print(affine_matmul(x3, ws, ss, bs, slots));\n'
)
assert result.returncode == 0, result.stderr
lines = result.stdout.splitlines()
assert lines[0] == "bf16", lines[0]
dense, stacked, listed, per_slot = (np.array(json.loads(line), dtype=np.float64) for line in lines[1:])
assert np.array_equal(stacked, listed), "array form differs from the stacked form"

metal = []
if GPU:
    # cache_get reads bf16 straight into device memory; the array form reads an expert at once.
    GETS = "".join(
        f'let m{e} = cache_get(cache, path, ["u32", "bf16", "bf16"], '
        f'[[{M}, {N // 8}], [{M}, {N // 64}], [{M}, {N // 64}]], {offsets[e]});\n'
        for e in range(E)
    )
    result = run(
        HEAD +
        'let token = grant(capability("gpu"), "use");\n'
        'let cache = tensor_cache(100000000, "gpu", token);\n' + GETS +
        'let gx = to_device(x, "gpu", token);\n'
        'let gslots = to_device(slots, "gpu", token);\n'
        'let y = affine_matmul(gx, m0[0], m0[1], m0[2]);\n'
        'print(device(y));\n'
        'print(to_cpu(y));\n'
        'print(to_cpu(affine_matmul(to_device(x[1:2], "gpu", token), m0[0], m0[1], m0[2])));\n'
        'print(to_cpu(affine_matmul(gx, [m0[0], m1[0], m2[0]], [m0[1], m1[1], m2[1]], '
        '[m0[2], m1[2], m2[2]], gslots)));\n'
        'print(to_cpu(affine_matmul(to_device(x3, "gpu", token), [m0[0], m1[0], m2[0]], '
        '[m0[1], m1[1], m2[1]], [m0[2], m1[2], m2[2]], gslots)));\n'
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == BACKEND, lines[0]
    metal = [np.array(json.loads(line), dtype=np.float64) for line in lines[1:]]
    # Row independence (D046): one row alone is that row of the three-row call, bit for bit.
    assert np.array_equal(metal[1], metal[0][1:2]), "one-row result differs"
    # D046: affine_matmul queues like other tensor operations; 20 calls, then one read, wait once.
    path = WORK / "program.lana"
    path.write_text(
        HEAD + READS +
        'let token = grant(capability("gpu"), "use");\n'
        'let w = to_device(w0, "gpu", token);\nlet s = to_device(s0, "gpu", token);\n'
        'let b = to_device(b0, "gpu", token);\nlet gx = to_device(x, "gpu", token);\n'
        'let i = 0;\nlet y = gx;\n'
        'while (i < 20) { y = affine_matmul(gx, w, s, b); i = i + 1; }\n'
        'print(shape(to_cpu(y)));\n'
    )
    result = subprocess.run([CLI, "run", str(path), "--stats"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    totals = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))["device"]
    # At most one wait for all 20: a wait counts only when the device has not finished yet.
    assert totals["dispatches"] == 20 and totals["waits"] <= 1, totals

x64, x3_64 = x.astype(np.float64), x3.astype(np.float64)
W = [decode(words[e], scales[e], biases[e]) for e in range(E)]
dense_ref, dense_terms = x64 @ W[0].T, np.abs(x64) @ np.abs(W[0]).T
expert_ref = np.stack([np.stack([x64[t] @ W[e].T for e in slots[t]]) for t in range(T)])
expert_terms = np.stack([np.stack([np.abs(x64[t]) @ np.abs(W[e]).T for e in slots[t]]) for t in range(T)])
per_slot_ref = np.stack([np.stack([x3_64[t, j] @ W[e].T for j, e in enumerate(slots[t])]) for t in range(T)])
per_slot_terms = np.stack([np.stack([np.abs(x3_64[t, j]) @ np.abs(W[e]).T for j, e in enumerate(slots[t])])
                           for t in range(T)])
U = 2.0**-24
checks = [
    # The CPU sums in f64 and rounds once to f32; a decoded weight s * q + b may round in f64.
    ("dense", dense, dense_ref, U * np.abs(dense_ref) + 2.0**-50 * dense_terms + 2.0**-149),
    ("experts", stacked, expert_ref, U * np.abs(expert_ref) + 2.0**-50 * expert_terms + 2.0**-149),
    ("per-slot", per_slot, per_slot_ref, U * np.abs(per_slot_ref) + 2.0**-50 * per_slot_terms + 2.0**-149),
]
if metal:
    # Metal sums in f32 per group as scale * sum(x q) + bias * sum(x): the frozen sum bound.
    tiny = 2 * float(np.finfo(np.float32).tiny)
    checks += [
        (BACKEND, metal[0], dense_ref, (N + 4) * U * dense_terms + tiny),
        ("metal experts", metal[2], expert_ref, (N + 4) * U * expert_terms + tiny),
        ("metal per-slot", metal[3], per_slot_ref, (N + 4) * U * per_slot_terms + tiny),
    ]
for name, actual, reference, bound in checks:
    assert actual.shape == reference.shape, (name, actual.shape)
    excess = np.abs(actual - reference) - bound
    assert (excess <= 0).all(), (name, float(excess.max()))

try:
    import mlx.core as mx
except ImportError:
    print("AFFINE_MATMUL_PASS (mlx cross-check skipped: mlx not installed)")
    sys.exit(0)

# MLX cross-check: Lana reads mx.quantize's bytes and matches mx.quantized_matmul.
dense_w = mx.array(rng.normal(0, 0.05, (M, N)).astype(np.float32)).astype(mx.bfloat16)
wq, sq, bq = mx.quantize(dense_w, group_size=64, bits=4)
expected = np.array(mx.quantized_matmul(mx.array(x), wq, sq, bq, transpose=True, group_size=64, bits=4)
                    .astype(mx.float32), dtype=np.float64)
mlx_path = WORK / "mlx.bin"
mlx_offsets = []
with open(mlx_path, "wb") as f:
    for array in (np.array(wq), np.array(sq.view(mx.uint16)), np.array(bq.view(mx.uint16))):
        mlx_offsets.append(f.tell())
        f.write(array.tobytes())
result = run(
    HEAD +
    f'let w = read_tensor("{mlx_path}", "u32", [{M}, {N // 8}], {mlx_offsets[0]});\n'
    f'let s = read_tensor("{mlx_path}", "bf16", [{M}, {N // 64}], {mlx_offsets[1]});\n'
    f'let b = read_tensor("{mlx_path}", "bf16", [{M}, {N // 64}], {mlx_offsets[2]});\n'
    'print(affine_matmul(x, w, s, b));\n'
)
assert result.returncode == 0, result.stderr
actual = np.array(json.loads(result.stdout), dtype=np.float64)
W = decode(np.array(wq), np.array(sq.view(mx.uint16)), np.array(bq.view(mx.uint16)))
terms = np.abs(x.astype(np.float64)) @ np.abs(W).T
# MLX accumulates in f32 in its own order: the frozen f32 sum bound on both sides.
bound = 2 * (N + 4) * U * terms + 2 * float(np.finfo(np.float32).tiny)
excess = np.abs(actual - expected) - bound
assert (excess <= 0).all(), ("mlx", float(excess.max()), float(np.abs(actual - expected).max()))
print("AFFINE_MATMUL_PASS (mlx cross-check passed)")
