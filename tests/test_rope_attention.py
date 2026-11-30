"""rope and attention (D042) against an independent numpy computation, plus their error contracts.

numpy is a test-only reference dependency; the reference check skips without it.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-rope-"))
METAL = sys.platform == "darwin"


def run(source):
    path = WORK / "program.lana"
    path.write_text(source)
    return subprocess.run([CLI, "run", str(path)], capture_output=True, text=True, timeout=300)


# Error contract: a wrong dtype is LANA_ERR_TYPE; every other invalid input is LANA_ERR_INVALID_PARAMETERS.
PRELUDE = 'let x = zeros([2, 3, 4], "f32");\n'
P = 'tensor({}, dtype: "f32")'
FAILURES = [
    (f'rope(cast(x, "f64"), {P.format("[0, 1]")}, 10000)', "LANA_ERR_TYPE"),
    ('rope(x, tensor([0, 1]), 10000)', "LANA_ERR_TYPE"),
    (f'rope(x, {P.format("[0, 1]")}, "big")', "LANA_ERR_TYPE"),
    (f'rope(zeros([2, 3, 5], "f32"), {P.format("[0, 1]")}, 10000)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'rope(zeros([2, 12], "f32"), {P.format("[0, 1]")}, 10000)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'rope(x, {P.format("[0]")}, 10000)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'rope(x, {P.format("[0, 1]")}, 0)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'rope(x, {P.format("[0, 0.5]")}, 10000)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'rope(x, {P.format("[0, -1]")}, 10000)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'rope(x, {P.format("[0, 16777216]")}, 10000)', "LANA_ERR_INVALID_PARAMETERS"),
]
if METAL:
    FAILURES.append(
        # D054 allows CPU positions with a device x; device positions with a CPU x stay refused.
        (f'rope(x, to_device({P.format("[0, 1]")}, "metal", grant(capability("gpu"), "use")), 10000)',
         "LANA_ERR_INVALID_PARAMETERS")
    )
A = PRELUDE + (
    'let q = zeros([2, 4, 8], "f32");\nlet k = zeros([3, 2, 8], "f32");\nlet v = zeros([3, 2, 8], "f32");\n'
    'let k16 = cast(k, "f16");\n'
)
FAILURES += [
    (f'attention(cast(q, "f16"), k, v, {P.format("[0, 1]")})', "LANA_ERR_TYPE"),
    (f'attention(q, k16, v, {P.format("[0, 1]")})', "LANA_ERR_TYPE"),
    ('attention(q, k, v, tensor([0, 1]))', "LANA_ERR_TYPE"),
    (f'attention(q, zeros([3, 3, 8], "f32"), zeros([3, 3, 8], "f32"), {P.format("[0, 1]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'attention(q, zeros([3, 2, 4], "f32"), zeros([3, 2, 4], "f32"), {P.format("[0, 1]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'attention(q, k, zeros([4, 2, 8], "f32"), {P.format("[0, 1]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'attention(q, k, v, {P.format("[0]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'attention(q, k, v, {P.format("[0, 3]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'attention(q, k, v, {P.format("[0, 0.5]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'attention(q, k, v, {P.format("[-1, 0]")})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'attention(zeros([2, 32], "f32"), k, v, {P.format("[0, 1]")})', "LANA_ERR_INVALID_PARAMETERS"),
]
if METAL:
    FAILURES.append(
        (f'attention(to_device(q, "metal", grant(capability("gpu"), "use")), k, v, {P.format("[0, 1]")})',
         "LANA_ERR_INVALID_PARAMETERS")
    )
for expression, error in FAILURES:
    result = run(A + f"print({expression});\n")
    assert result.returncode != 0 and error in result.stderr, (expression, result.stderr[-300:])

try:
    import numpy as np
except ImportError:
    print("ROPE_ATTENTION_SKIP: numpy reference requires numpy")
    sys.exit(0)

U = 2.0**-24
TINY = 2 * float(np.finfo(np.float32).tiny)
rng = np.random.default_rng(42)
# Qwen's head shape and base, including the last Qwen position and the largest allowed one.
cases = [
    ("qwen", rng.normal(0, 3, (5, 32, 128)).astype(np.float32), [0, 1, 7, 40959, 16777215], 1e6),
    ("small", rng.normal(0, 3, (2, 3, 2)).astype(np.float32), [3, 0], 10000.0),
]
for name, x, positions, base in cases:
    (WORK / "rope.json").write_text(json.dumps({"x": x.tolist(), "p": positions}))
    program = (
        f'let d = result_value(json_parse(read_text("{WORK / "rope.json"}")));\n'
        'let x = tensor(d["x"], dtype: "f32");\n'
        'let p = tensor(d["p"], dtype: "f32");\n'
        f"print(rope(x, p, {base:.1f}));\n"
    )
    if METAL:
        program += (
            'let token = grant(capability("gpu"), "use");\n'
            f'print(to_cpu(rope(to_device(x, "metal", token), to_device(p, "metal", token), {base:.1f})));\n'
        )
    result = run(program)
    assert result.returncode == 0, result.stderr
    outputs = [np.array(json.loads(line), dtype=np.float64) for line in result.stdout.splitlines()]
    half = x.shape[2] // 2
    angles = np.array(positions, dtype=np.float64)[:, None] * base ** (-2.0 * np.arange(half) / x.shape[2])
    cos, sin = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]
    x1, x2 = x[..., :half].astype(np.float64), x[..., half:].astype(np.float64)
    reference = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    terms = np.concatenate([np.abs(x1 * cos) + np.abs(x2 * sin), np.abs(x2 * cos) + np.abs(x1 * sin)], axis=-1)
    # Table rounding (u each), two products and one sum (u each): 4u of the term sizes.
    bound = 4 * U * terms + TINY
    for device, actual in zip(["cpu", "metal"], outputs):
        assert actual.shape == reference.shape, (name, device, actual.shape)
        ratio = np.abs(actual - reference) / bound
        assert ratio.max() <= 1, (name, device, ratio.max())
        print(f"rope {name} {device}: worst error {ratio.max():.2e} of the bound")

# attention: Qwen's head layout (32 query heads share 4 key/value heads, width 128).
def attention_reference(q, k, v, positions):
    """Independent f64 reference: causal GQA with keys after each query's position excluded."""
    tokens, heads, d = q.shape
    group = heads // k.shape[1]
    out = np.zeros(q.shape)
    bound = np.zeros(q.shape)
    keys = k.shape[0]
    for t, last in enumerate(positions):
        for h in range(heads):
            kk, vv = k[: last + 1, h // group], v[: last + 1, h // group]
            scores = kk @ q[t, h] / np.sqrt(d)
            weights = np.exp(scores - scores.max())
            p = weights / weights.sum()
            out[t, h] = p @ vv
            # Score error (d + 2)u of the |q k| products, exp and rescaling 4u, then the weighted sums.
            score_error = (d + 2) * U * (np.abs(kk) @ np.abs(q[t, h])) / np.sqrt(d) + 4 * U
            bound[t, h] = 2 * (p * score_error) @ np.abs(vv - out[t, h]) + (keys + 3) * U * (p @ np.abs(vv))
    return out, bound + TINY


# The 600-key case crosses two 256-key chunk boundaries; a smaller head layout keeps its JSON input small.
for name, tokens, keys, positions, kv_dtype, (heads, kv_heads, width) in [
    ("whole sequence f16", 5, 5, [0, 1, 2, 3, 4], "f16", (32, 4, 128)),
    ("whole sequence f32", 5, 5, [0, 1, 2, 3, 4], "f32", (32, 4, 128)),
    ("three chunks", 3, 600, [0, 255, 599], "f16", (4, 1, 64)),
    ("out of order", 2, 5, [2, 0], "f32", (32, 4, 128)),
]:
    q = rng.normal(0, 1, (tokens, heads, width)).astype(np.float32)
    k = rng.normal(0, 1, (keys, kv_heads, width)).astype(np.float16 if kv_dtype == "f16" else np.float32)
    v = rng.normal(0, 2, (keys, kv_heads, width)).astype(k.dtype)
    (WORK / "attention.json").write_text(
        json.dumps({"q": q.tolist(), "k": k.astype(np.float64).tolist(), "v": v.astype(np.float64).tolist(), "p": positions})
    )
    program = (
        f'let d = result_value(json_parse(read_text("{WORK / "attention.json"}")));\n'
        'let q = tensor(d["q"], dtype: "f32");\n'
        f'let k = tensor(d["k"], dtype: "{kv_dtype}");\n'
        f'let v = tensor(d["v"], dtype: "{kv_dtype}");\n'
        'let p = tensor(d["p"], dtype: "f32");\n'
        "print(attention(q, k, v, p));\n"
    )
    if METAL:
        program += (
            'let token = grant(capability("gpu"), "use");\n'
            'print(to_cpu(attention(to_device(q, "metal", token), to_device(k, "metal", token), '
            'to_device(v, "metal", token), to_device(p, "metal", token))));\n'
        )
    result = run(program)
    assert result.returncode == 0, (name, result.stderr)
    outputs = [np.array(json.loads(line), dtype=np.float64) for line in result.stdout.splitlines()]
    reference, bound = attention_reference(q.astype(np.float64), k.astype(np.float64), v.astype(np.float64), positions)
    for device, actual in zip(["cpu", "metal"], outputs):
        assert actual.shape == reference.shape, (name, device, actual.shape)
        ratio = np.abs(actual - reference) / bound
        assert ratio.max() <= 1, (name, device, ratio.max())
        print(f"attention {name} {device}: worst error {ratio.max():.2e} of the bound")
print("ROPE_ATTENTION_PASS")
