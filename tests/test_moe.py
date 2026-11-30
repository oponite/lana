"""A Qwen-style MoE block composed in Lana source (D043), checked stage by stage against numpy f64.

The harness owns the model policy (k = 8, routing on logits, SiLU-gated experts); the built-ins stay
generic. All 128 experts are kept, at small widths. Each stage is checked against an f64 reference
computed from Lana's own output of the previous stage, so a failure names the first divergence.

numpy is a test-only reference dependency; the test skips without it.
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
    print("MOE_SKIP: numpy reference requires numpy")
    sys.exit(0)

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-moe-"))
METAL = GPU
T, N, I, E, K = 4, 256, 128, 128, 8
U = 2.0**-24
TINY = 2 * float(np.finfo(np.float32).tiny)

# `dtype:` takes a string literal, so each stored dtype has its own loader.
HARNESS = "".join(
    f"fn load_{d}(path) {{\n    return tensor(result_value(json_parse(read_text(path))), dtype: \"{d}\");\n}}\n"
    for d in ["f32", "f16", "u32"]
) + """fn route(logits, k) {
    let top = topk(logits, k);
    return [softmax(top[0], -1), top[1]];
}
fn silu_mul(g, u) {
    return g / (1 + exp(0 - g)) * u;
}
fn combine(y, w) {
    let s = shape(w);
    return sum(y * reshape(w, [s[0], s[1], 1]), 1);
}
"""

rng = np.random.default_rng(43)
x = rng.normal(0, 1, (T, N)).astype(np.float32)
x[3] = x[0]  # a repeated token selects the same experts again
router = rng.normal(0, 0.06, (E, N)).astype(np.float16)
# Rows 5 and 9 are identical and strongly aligned with token 0, so their logits tie exactly.
router[5] = router[9] = (0.02 * np.sign(x[0])).astype(np.float16)


def gptq(experts, n, m, scale):
    return (rng.integers(0, 2**32, (experts, n // 8, m), dtype=np.uint64),
            (rng.uniform(0.5, 1.5, (experts, n // 128, m)) * scale).astype(np.float16))


weights = {"gate": gptq(E, N, I, 0.01), "up": gptq(E, N, I, 0.01), "down": gptq(E, I, N, 0.02)}
# Flat JSON lists, reshaped in Lana: nested lists cost more memory to parse.
files = {"x": x, "router": router}
for name, (q, s) in weights.items():
    files[f"{name}_q"], files[f"{name}_s"] = q, s
for name, value in files.items():
    (WORK / f"{name}.json").write_text(json.dumps(value.astype(np.float64).ravel().tolist()))

DTYPES = {"x": "f32", "router": "f16", **{f"{n}_q": "u32" for n in weights}, **{f"{n}_s": "f16" for n in weights}}


def program(device):
    to = (lambda e: f'to_device({e}, "gpu", token)') if device == BACKEND else (lambda e: e)
    source = HARNESS + 'let token = grant(capability("gpu"), "use");\n'
    for name, dtype in DTYPES.items():
        loaded = f"reshape(load_{dtype}({json.dumps(str(WORK / (name + '.json')))}), {list(files[name].shape)})"
        source += f"let {name} = {to(loaded)};\n"
    return source + (
        "let logits = matmul(x, transpose(router));\nprint(to_cpu(logits));\n"
        "let r = route(logits, 8);\nlet w = r[0];\nlet slots = r[1];\n"
        "print(to_cpu(slots));\nprint(to_cpu(w));\n"
        "let g = gptq_matmul(x, gate_q, gate_s, slots);\nprint(to_cpu(g));\n"
        "let u = gptq_matmul(x, up_q, up_s, slots);\nprint(to_cpu(u));\n"
        "let h = silu_mul(g, u);\nprint(to_cpu(h));\n"
        "let y = gptq_matmul(h, down_q, down_s, slots);\nprint(to_cpu(y));\n"
        "let out = combine(y, w);\nprint(to_cpu(out));\nprint(device(out));\n"
    )


def decode(words, group_scales):
    """Independent GPTQ decode: W[i, o] = scale[i // 128, o] * (nibble - 8), row i = 8r + j."""
    shifts = (4 * np.arange(8, dtype=np.uint64))[None, :, None]
    nibbles = ((words[:, None, :] >> shifts) & 15).reshape(-1, words.shape[1]).astype(np.float64)
    return (nibbles - 8) * np.repeat(group_scales.astype(np.float64), 128, axis=0)


decoded = {name: [decode(q[e], s[e]) for e in range(E)] for name, (q, s) in weights.items()}
x64, r64 = x.astype(np.float64), router.astype(np.float64)


def check(stage, actual, reference, bound):
    assert actual.shape == reference.shape, (stage, actual.shape, reference.shape)
    ratio = np.abs(actual - reference) / (bound + TINY)
    assert ratio.max() <= 1, (stage, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return ratio.max()


def per_slot(matrix_name, inputs, slots):
    """Rows [t, j] of `inputs` (or inputs[t] when 2-D) times expert slots[t, j]; also sum |terms|."""
    pick = (lambda t, j: inputs[t]) if inputs.ndim == 2 else (lambda t, j: inputs[t, j])
    value = np.array([[pick(t, j) @ decoded[matrix_name][e] for j, e in enumerate(row)] for t, row in enumerate(slots)])
    terms = np.array([[np.abs(pick(t, j)) @ np.abs(decoded[matrix_name][e]) for j, e in enumerate(row)]
                      for t, row in enumerate(slots)])
    return value, terms


results = {}
for device in ["cpu", BACKEND] if METAL else ["cpu"]:
    (WORK / "moe.lana").write_text(program(device))
    result = subprocess.run([CLI, "run", str(WORK / "moe.lana")], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, (device, result.stderr[-500:])
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 9 and lines[8] == device, (device, lines[8:])
    logits, slots, w, g, u, h, y, out = (np.array(json.loads(line), dtype=np.float64) for line in lines[:8])
    worst = {}
    # Router logits: f16 weight times f32 input, summed in f32 (the frozen sum bound).
    worst["logits"] = check("logits", logits, x64 @ r64.T, (N + 1) * U * (np.abs(x64) @ np.abs(r64).T))
    # Selection is exact on Lana's logits: value descending, lower expert first on ties.
    expected = [sorted(range(E), key=lambda e: (-row[e], e))[:K] for row in logits]
    assert slots.astype(int).tolist() == expected, (device, slots, expected)
    # The f64 logits select the same experts, so the f32 rounding of the logits changed no selection.
    ref_logits = x64 @ r64.T
    for t in range(T):
        order = sorted(range(E), key=lambda e: (-ref_logits[t, e], e))
        assert order[:K] == expected[t], (device, t)
    # Planted cases: the tied rows 5 and 9 are selected in index order; the repeated token repeats.
    assert logits[0, 5] == logits[0, 9] and expected[0][:2] == [5, 9], (device, expected[0])
    assert expected[3] == expected[0] and np.array_equal(out[3], out[0]), device
    used = sorted({e for row in expected for e in row})
    print(f"moe {device}: {len(used)} of {E} experts used: {used}")
    # Weights: softmax of the 8 selected logits (exp 4u, sum (K+1)u, divide u, spare 2u, relative).
    chosen = np.take_along_axis(logits, slots.astype(int), axis=1)
    p = np.exp(chosen - chosen.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    worst["weights"] = check("weights", w, p, (K + 8) * U * p)
    assert np.allclose(w.sum(axis=1), 1, atol=(K + 8) * U * K), device
    idx = slots.astype(int)
    for stage, actual, (ref, terms) in [("gate", g, per_slot("gate", x64, idx)), ("up", u, per_slot("up", x64, idx))]:
        worst[stage] = check(stage, actual, ref, (N + 1) * U * terms)
    # SiLU * up from Lana's g and u: exp 2 ulp (4u), 1 + e u, divide u, multiply u, spare u.
    silu = g / (1 + np.exp(-g)) * u
    worst["silu*up"] = check("silu*up", h, silu, 8 * U * np.abs(silu))
    down, terms = per_slot("down", h, idx)
    worst["down"] = check("down", y, down, (I + 1) * U * terms)
    # Combine in f32 in rank order: one product and K additions per output.
    combined = np.einsum("tk,tkn->tn", w, y)
    worst["combine"] = check("combine", out, combined, (K + 2) * U * np.einsum("tk,tkn->tn", np.abs(w), np.abs(y)))
    print(f"moe {device}: worst error of the bound " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    results[device] = (slots, out)

    # Unused experts are never read: infinite scales in every unused expert leave the output
    # bit-identical (an infinite scale times any nibble is infinite or NaN, so a read would show).
    for name, (q, scale) in weights.items():
        poisoned = scale.astype(np.float64)
        poisoned[[e for e in range(E) if e not in used]] = np.inf
        (WORK / f"{name}_s.json").write_text(json.dumps(poisoned.ravel().tolist()).replace("Infinity", "1e300"))
    poisoned_run = subprocess.run([CLI, "run", str(WORK / "moe.lana")], capture_output=True, text=True, timeout=600)
    for name, (q, scale) in weights.items():
        (WORK / f"{name}_s.json").write_text(json.dumps(scale.astype(np.float64).ravel().tolist()))
    assert poisoned_run.returncode == 0, (device, poisoned_run.stderr[-500:])
    assert poisoned_run.stdout == result.stdout, f"{device}: an unused expert changed the output"
    print(f"moe {device}: {E - len(used)} unused experts with infinite scales leave every stage bit-identical")

if METAL:
    # Logits have clear gaps here, so both devices select the same experts.
    assert np.array_equal(results["cpu"][0], results[BACKEND][0]), "CPU and Metal selected different experts"
print("MOE_PASS")
