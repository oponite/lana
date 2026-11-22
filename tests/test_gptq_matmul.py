"""gptq_matmul (D039) against an independent numpy decode, plus its error contract.

Also checks the f16-weight matmul used by the router and lm_head, `matmul(x, transpose(w))`.

numpy is a test-only reference dependency; the reference check skips without it.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-gptq-"))


def run(source):
    path = WORK / "program.lana"
    path.write_text(source)
    return subprocess.run([CLI, "run", str(path)], capture_output=True, text=True, timeout=120)


# Error contract. Checks run in order: dtypes, then shapes and devices, then slots.
PRELUDE = """let x = zeros([1, 128], "f32");
let q = tensor([[0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0]], dtype: "u32");
let s = tensor([[1]], dtype: "f16");
let qs = reshape(q, [1, 16, 1]);
let ss = reshape(s, [1, 1, 1]);
"""
SLOTS = 'tensor({}, dtype: "f32")'
FAILURES = [
    ('gptq_matmul(cast(x, "f64"), q, s)', "LANA_ERR_TYPE"),
    ('gptq_matmul(x, zeros([16, 1], "f32"), s)', "LANA_ERR_TYPE"),
    ('gptq_matmul(x, q, cast(s, "f32"))', "LANA_ERR_TYPE"),
    ("gptq_matmul(x, qs, ss, tensor([[0]]))", "LANA_ERR_TYPE"),
    ('gptq_matmul(cast(x, "f64"), q, tensor([[1, 1]], dtype: "f16"))', "LANA_ERR_TYPE"),
    (f"gptq_matmul(x, q, s, {SLOTS.format('[[0]]')})", "LANA_ERR_INVALID_PARAMETERS"),
    ('gptq_matmul(zeros([1, 64], "f32"), q, s)', "LANA_ERR_INVALID_PARAMETERS"),
    ("gptq_matmul(x, reshape(q, [8, 2]), s)", "LANA_ERR_INVALID_PARAMETERS"),
    ('gptq_matmul(x, q, tensor([[1, 1]], dtype: "f16"))', "LANA_ERR_INVALID_PARAMETERS"),
    (f"gptq_matmul(x, qs, ss, {SLOTS.format('[[0], [0]]')})", "LANA_ERR_INVALID_PARAMETERS"),
    (f'gptq_matmul(zeros([1, 64], "f32"), qs, ss, {SLOTS.format("[[5]]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f"gptq_matmul(x, qs, ss, {SLOTS.format('[[0.5]]')})", "LANA_ERR_INVALID_PARAMETERS"),
    (f"gptq_matmul(x, qs, ss, {SLOTS.format('[[1]]')})", "LANA_ERR_KEY"),
    (f"gptq_matmul(x, qs, ss, {SLOTS.format('[[-1]]')})", "LANA_ERR_KEY"),
    (f"gptq_matmul(x, qs, ss, {SLOTS.format('[[1, 0.5]]')})", "LANA_ERR_KEY"),
    (f"gptq_matmul(x, qs, ss, {SLOTS.format('[[0.5, 1]]')})", "LANA_ERR_INVALID_PARAMETERS"),
    # D043 per-slot input [T, k, n]: only with slots, and k must match.
    ('gptq_matmul(zeros([1, 1, 128], "f32"), q, s)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'gptq_matmul(zeros([1, 2, 128], "f32"), qs, ss, {SLOTS.format("[[0]]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'gptq_matmul(zeros([2, 1, 128], "f32"), qs, ss, {SLOTS.format("[[0]]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'gptq_matmul(zeros([1, 1, 64], "f32"), qs, ss, {SLOTS.format("[[0]]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'gptq_matmul(zeros([1, 1, 1, 128], "f32"), qs, ss, {SLOTS.format("[[0]]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'gptq_matmul(zeros([1, 1, 128], "f32"), qs, ss, {SLOTS.format("[[1]]")})', "LANA_ERR_KEY"),
]
if sys.platform == "darwin":
    FAILURES.append(
        ('gptq_matmul(to_device(x, "metal", grant(capability("gpu"), "use")), q, s)', "LANA_ERR_INVALID_PARAMETERS")
    )
for expression, error in FAILURES:
    result = run(PRELUDE + f"print({expression});\n")
    assert result.returncode != 0 and error in result.stderr, (expression, result.stderr[-300:])
result = run(PRELUDE + "print(gptq_matmul(x, q));\n")
assert result.returncode != 0 and "gptq_matmul expects" in result.stderr, result.stderr[-300:]

# Empty input width: every output is zero.
result = run(
    'let q = reshape(tensor([], dtype: "u32"), [0, 3]);\n'
    'let s = reshape(tensor([], dtype: "f16"), [0, 3]);\n'
    'print(gptq_matmul(zeros([2, 0], "f32"), q, s));\n'
)
assert result.returncode == 0 and result.stdout.strip() == "[[0, 0, 0], [0, 0, 0]]", result

# No selected experts (k = 0): an empty [T, 0, m] result on both devices.
EMPTY = PRELUDE + 'let none = reshape(tensor([], dtype: "f32"), [2, 0]);\nlet x2 = zeros([2, 0, 128], "f32");\n'
program = EMPTY + "print(shape(gptq_matmul(x2, qs, ss, none)));\n"
if sys.platform == "darwin":
    program += ('let token = grant(capability("gpu"), "use");\n'
                'print(shape(gptq_matmul(to_device(x2, "metal", token), to_device(qs, "metal", token), '
                'to_device(ss, "metal", token), to_device(none, "metal", token))));\n')
result = run(program)
assert result.returncode == 0 and set(result.stdout.split("\n")[:-1]) == {"[2, 0, 1]"}, (result.stdout, result.stderr)

try:
    import numpy as np
except ImportError:
    print("GPTQ_MATMUL_SKIP: numpy reference requires numpy")
    sys.exit(0)

T, N, M, E = 3, 2048, 40, 3
rng = np.random.default_rng(39)
x = rng.normal(0, 4, (T, N)).astype(np.float32)
qweight = rng.integers(0, 2**32, (E, N // 8, M), dtype=np.uint64)
qweight[:, 0, :] = 0  # every nibble 0: weight -8 * scale
qweight[:, 1, :] = 0xFFFFFFFF  # every nibble 15: weight 7 * scale
qweight[:, :, 0] = 0x88888888  # every nibble 8: weight 0
scales = (rng.normal(0, 1, (E, N // 128, M)) * 10.0 ** rng.uniform(-3, 1, (E, N // 128, M))).astype(np.float16)
slots = np.array([[2, 0], [2, 2], [1, 0]])
# D043 per-slot input: row [t, j] has its own input, as in the expert down projection.
x3 = rng.normal(0, 4, (T, 2, N)).astype(np.float32)
# Router-shaped f16 weight [128, N], stored as [out, in] like PyTorch Linear.
router = (rng.normal(0, 0.05, (128, N))).astype(np.float16)


def decode(words, group_scales):
    """Independent GPTQ decode: W[i, o] = scale[i // 128, o] * (nibble - 8), row i = 8r + j."""
    shifts = (4 * np.arange(8, dtype=np.uint64))[None, :, None]
    nibbles = ((words[:, None, :] >> shifts) & 15).reshape(-1, words.shape[1]).astype(np.float64)
    return (nibbles - 8) * np.repeat(group_scales.astype(np.float64), 128, axis=0)


data = {
    "x": x.tolist(),
    "q0": qweight[0].tolist(),
    "s0": scales[0].astype(np.float64).tolist(),
    "qs": qweight.tolist(),
    "ss": scales.astype(np.float64).tolist(),
    "slots": slots.tolist(),
    "x3": x3.tolist(),
    "router": router.astype(np.float64).tolist(),
}
(WORK / "data.json").write_text(json.dumps(data))
result = run(
    f'let d = result_value(json_parse(read_text("{WORK / "data.json"}")));\n'
    'let x = tensor(d["x"], dtype: "f32");\n'
    'print(gptq_matmul(x, tensor(d["q0"], dtype: "u32"), tensor(d["s0"], dtype: "f16")));\n'
    'print(gptq_matmul(x, tensor(d["qs"], dtype: "u32"), tensor(d["ss"], dtype: "f16"), '
    'tensor(d["slots"], dtype: "f32")));\n'
    'print(matmul(x, transpose(tensor(d["router"], dtype: "f16"))));\n'
    'print(gptq_matmul(tensor(d["x3"], dtype: "f32"), tensor(d["qs"], dtype: "u32"), '
    'tensor(d["ss"], dtype: "f16"), tensor(d["slots"], dtype: "f32")));\n'
)
assert result.returncode == 0, result.stderr
dense, experts, routed, per_slot = (np.array(json.loads(line), dtype=np.float64) for line in result.stdout.splitlines())
metal = []
if sys.platform == "darwin":
    result = run(
        f'let d = result_value(json_parse(read_text("{WORK / "data.json"}")));\n'
        'let token = grant(capability("gpu"), "use");\n'
        'let x = tensor(d["x"], dtype: "f32");\n'
        'let q = to_device(tensor(d["q0"], dtype: "u32"), "metal", token);\n'
        'let s = to_device(tensor(d["s0"], dtype: "f16"), "metal", token);\n'
        'let y = gptq_matmul(to_device(x, "metal", token), q, s);\n'
        'print(device(y));\n'
        'print(to_cpu(y));\n'
        'print(to_cpu(gptq_matmul(to_device(x[1:2], "metal", token), q, s)));\n'
        'let qs = to_device(tensor(d["qs"], dtype: "u32"), "metal", token);\n'
        'let ss = to_device(tensor(d["ss"], dtype: "f16"), "metal", token);\n'
        'let slots = to_device(tensor(d["slots"], dtype: "f32"), "metal", token);\n'
        'print(to_cpu(gptq_matmul(to_device(x, "metal", token), qs, ss, slots)));\n'
        'let w = to_device(tensor(d["router"], dtype: "f16"), "metal", token);\n'
        'print(to_cpu(matmul(to_device(x, "metal", token), transpose(w))));\n'
        'let y3 = gptq_matmul(to_device(tensor(d["x3"], dtype: "f32"), "metal", token), qs, ss, slots);\n'
        'print(device(y3));\nprint(to_cpu(y3));\n'
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "metal" and lines[5] == "metal", (lines[0], lines[5])
    metal = [np.array(json.loads(line), dtype=np.float64) for line in lines[1:5] + lines[6:]]

x64 = x.astype(np.float64)
weights = [decode(qweight[e], scales[e]) for e in range(E)]
dense_ref = x64 @ weights[0]
expert_ref = np.stack([np.stack([x64[t] @ weights[e] for e in slots[t]]) for t in range(T)])
U = 2.0**-24
dense_terms = np.abs(x64) @ np.abs(weights[0])
router_ref = x64 @ router.astype(np.float64).T
router_terms = np.abs(x64) @ np.abs(router.astype(np.float64)).T
x3_64 = x3.astype(np.float64)
per_slot_ref = np.stack([np.stack([x3_64[t, j] @ weights[e] for j, e in enumerate(slots[t])]) for t in range(T)])
per_slot_terms = np.stack([np.stack([np.abs(x3_64[t, j]) @ np.abs(weights[e]) for j, e in enumerate(slots[t])])
                           for t in range(T)])
expert_terms = np.stack([np.stack([np.abs(x64[t]) @ np.abs(weights[e]) for e in slots[t]]) for t in range(T)])
checks = [
    # The CPU sums exact products in f64 and rounds once to f32.
    ("dense", dense, dense_ref, U * np.abs(dense_ref) + 2.0**-50 * dense_terms + 2.0**-149),
    (
        "experts",
        experts,
        expert_ref,
        U * np.abs(expert_ref)
        + 2.0**-50 * expert_terms
        + 2.0**-149,
    ),
    ("per-slot experts", per_slot, per_slot_ref, U * np.abs(per_slot_ref) + 2.0**-50 * per_slot_terms + 2.0**-149),
    # f16 matmul accumulates in f32 on the CPU too (SPEC dtype contract): the frozen sum bound.
    ("router", routed, router_ref, (N + 1) * U * router_terms + 2.0**-149),
]
if metal:
    # Metal sums in f32: the frozen sum bound, one rounding per product plus one per addition.
    tiny = 2 * float(np.finfo(np.float32).tiny)
    checks += [
        ("metal", metal[0], dense_ref, (N + 1) * U * dense_terms + tiny),
        ("metal one token", metal[1], dense_ref[1:2], (N + 1) * U * dense_terms[1:2] + tiny),
        ("metal experts", metal[2], expert_ref, (N + 1) * U * expert_terms + tiny),
        ("metal router", metal[3], router_ref, (N + 1) * U * router_terms + tiny),
        ("metal per-slot experts", metal[4], per_slot_ref, (N + 1) * U * per_slot_terms + tiny),
    ]
for name, actual, w_ref, bound in checks:
    assert actual.shape == w_ref.shape, (name, actual.shape)
    ratio = np.abs(actual - w_ref) / bound
    assert ratio.max() <= 1, (name, ratio.max())
    if "router" not in name:
        assert np.all(actual[..., 0] == 0), name
    print(f"{name}: worst error {ratio.max():.2e} of the bound")
print("GPTQ_MATMUL_PASS")
