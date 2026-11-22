"""A Qwen3-MoE decoder layer (tests/qwen/qwen_layer.lana) at small widths, checked stage by stage
against numpy f64 on CPU and Metal; cached decoding against one whole-sequence call; and, on Metal,
the `--stats` device totals that show the layer stays resident (D044).

With a second argument `full`, it runs one layer at Qwen3-30B-A3B's real sizes instead (hidden 2048,
32/4 heads of 128, 128 experts of width 768): about 321 MB of synthetic weights in a temporary file,
under `--memory-limit-mib 1024`, reporting the process's peak memory. That mode is opt-in and not in
tests/cases.json.

With `real` instead (batch 9), the weights are layer 0 of the pinned Qwen3-30B-A3B GPTQ-Int4 checkpoint
and the inputs are its embedding rows for fixed token IDs, loaded by tests/qwen/checkpoint.py (about
330 MB of range reads, cached). It also records the gate value ranges and reports, for information
only, how far the quantized layer is from the BF16 original. Opt-in and not in tests/cases.json.

Each stage's reference is computed from Lana's own output of the previous stage, so a failure names
the first divergence. Weights load from one raw file through `read_tensor`.

numpy is a test-only reference dependency; the test skips without it.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile

try:
    import numpy as np
except ImportError:
    print("QWEN_LAYER_SKIP: numpy reference requires numpy")
    sys.exit(0)

CLI = sys.argv[1]
ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-qwen-layer-"))
METAL = sys.platform == "darwin"
MODE = sys.argv[2] if len(sys.argv) > 2 else "small"
assert MODE in ("small", "full", "real"), MODE
FULL, REAL = MODE != "small", MODE == "real"  # real runs at full size
H, HEADS, KV, D, E, I, TOPK = (2048, 32, 4, 128, 128, 768, 8) if FULL else (256, 4, 2, 64, 128, 128, 8)
PREFILL, DECODE = (4, 2) if FULL else (5, 3)
LIMIT = ["--memory-limit-mib", "1024"] if FULL else []
CONFIG = {"heads": HEADS, "kv_heads": KV, "head_dim": D, "rope_base": 1000000, "capacity": 16, "top_k": TOPK}
U = 2.0**-24
TINY = 2 * float(np.finfo(np.float32).tiny)
EPS = float(np.float32(0.000001))

rng = np.random.default_rng(44)


def gptq(experts, n, m, scale):
    shape = (experts, n // 8, m) if experts else (n // 8, m)
    scales = (experts, n // 128, m) if experts else (n // 128, m)
    words = np.frombuffer(rng.bytes(4 * int(np.prod(shape))), dtype="<u4").reshape(shape)
    return words, (rng.uniform(0.5, 1.5, scales) * scale).astype(np.float16)


if REAL:
    from qwen import checkpoint
    weights = checkpoint.harness_weights(0)
    # Fixed token IDs (arbitrary, not a tokenized text); layer 0's input is their embedding rows.
    TOKENS = [9707, 11, 1879, 0, 576, 3974]
    assert len(TOKENS) == PREFILL + DECODE
    x_all = checkpoint.embedding_rows(TOKENS).astype(np.float32)
else:
    weights = {
        "input_norm": rng.uniform(0.5, 1.5, H).astype(np.float16),
        "post_norm": rng.uniform(0.5, 1.5, H).astype(np.float16),
        "q_norm": rng.uniform(0.5, 1.5, D).astype(np.float16),
        "k_norm": rng.uniform(0.5, 1.5, D).astype(np.float16),
        "router": rng.normal(0, 0.06, (E, H)).astype(np.float16),
    }
    for name, (experts, n, m, scale) in {"q_proj": (0, H, HEADS * D, 0.01), "k_proj": (0, H, KV * D, 0.01),
                                         "v_proj": (0, H, KV * D, 0.01), "o_proj": (0, HEADS * D, H, 0.01),
                                         "gate": (E, H, I, 0.01), "up": (E, H, I, 0.01),
                                         "down": (E, I, H, 0.02)}.items():
        weights[f"{name}.q"], weights[f"{name}.s"] = gptq(experts, n, m, scale)

# One raw little-endian file and an index of [dtype, shape, offset], as a checkpoint loader would see.
index, blob = {}, bytearray()
for name, array in weights.items():
    dtype = {np.float16: "f16", np.uint32: "u32"}[array.dtype.type]
    index[name] = [dtype, list(array.shape), len(blob)]
    blob += array.astype(array.dtype.newbyteorder("<")).tobytes()
(WORK / "layer.bin").write_bytes(bytes(blob))
(WORK / "index.json").write_text(json.dumps(index))
if not REAL:
    x_all = rng.normal(0, 1, (PREFILL + DECODE, H)).astype(np.float32)
(WORK / "x.json").write_text(json.dumps(x_all.tolist()))

TRACE = ["h", "q", "k", "v", "qn", "kn", "qr", "kr", "keys", "values", "attention", "o", "residual",
         "h2", "logits", "slots", "weights", "gate", "up", "act", "down", "combined", "out"]


def putter(device):
    return (lambda e: f'to_device({e}, "metal", token)') if device == "metal" else (lambda e: e)


def preamble(device):
    """The harness, the weights loaded through read_tensor, the config and the input helpers."""
    put = putter(device)
    return (ROOT / "tests/qwen/qwen_layer.lana").read_text() + (
        'let token = grant(capability("gpu"), "use");\n'
        f'let index = result_value(json_parse(read_text("{WORK / "index.json"}")));\n'
        f'let xs = result_value(json_parse(read_text("{WORK / "x.json"}")));\n'
        "let w = map_new();\n"
        "let names = map_keys(index);\n"
        "let n = 0;\n"
        "while (n < array_length(names)) {\n"
        "    let e = index[names[n]];\n"
        f'    w[names[n]] = {put(f"read_tensor({json.dumps(str(WORK / "layer.bin"))}, e[0], e[1], e[2])")};\n'
        "    n = n + 1;\n"
        "}\n"
        f"let c = result_value(json_parse({json.dumps(json.dumps(CONFIG))}));\n"
        f'let empty = {put(f"cast(reshape(tensor([], dtype: \"f32\"), [0, {KV}, {D}]), \"f16\")")};\n'
        "fn rows(xs, start, end) {\n"
        "    let out = [];\n"
        "    let i = start;\n"
        "    while (i < end) { array_push(out, xs[i]); i = i + 1; }\n"
        "    return out;\n"
        "}\n"
        "fn span(start, end) {\n"
        "    let out = [];\n"
        "    let i = start;\n"
        "    while (i < end) { array_push(out, i); i = i + 1; }\n"
        "    return out;\n"
        "}\n"
    )


def program(device, trace=True):
    """Prefill, then one-token decode steps, then the whole sequence from an empty cache."""
    put = putter(device)
    source = preamble(device)

    def call(start, end, cache, label):
        nonlocal source
        source += (
            f"let trace_{label} = map_new();\n"
            f'let r_{label} = qwen_layer({put(f"tensor(rows(xs, {start}, {end}), dtype: \"f32\")")}, '
            f'{put(f"tensor(span({start}, {end}), dtype: \"f32\")")}, {cache}, w, c, trace_{label});\n'
        )
        if trace:
            for name in TRACE:
                value = f'trace_{label}["{name}"]'
                if name in ("keys", "values"):
                    value = f'cast({value}, "f32")'
                source += f"print(to_cpu({value}));\n"
        else:
            source += f"print(to_cpu(r_{label}[0]));\n"

    call(0, PREFILL, "empty, empty", "prefill")
    previous = "prefill"
    for step in range(DECODE):
        label = f"decode{step}"
        call(PREFILL + step, PREFILL + step + 1, f"r_{previous}[1], r_{previous}[2]", label)
        previous = label
    if trace:
        call(0, PREFILL + DECODE, "empty, empty", "whole")
    source += f"print(device(r_{previous}[0]));\n"
    return source


def repeat_program(device, steps, layers):
    """Prefill, then `steps` one-token decode steps through `layers` layers that share one layer's
    weights, each layer with its own KV cache (D045). Inputs cycle through x.json. Prints the output.
    One trace map is reused: a fresh map per call is garbage the VM reclaims only under memory
    pressure, which would hide a real leak in the live-memory measure."""
    put = putter(device)
    return preamble(device) + (
        f'c["capacity"] = {PREFILL + steps};\n'
        "let ks = [];\nlet vs = [];\nlet scratch = map_new();\n"
        f"let l = 0;\nwhile (l < {layers}) {{ array_push(ks, empty); array_push(vs, empty); l = l + 1; }}\n"
        f"fn depth(h, p, ks, vs, w, c, layers, scratch) {{\n"
        "    let l = 0;\n"
        "    while (l < layers) {\n"
        "        let r = qwen_layer(h, p, ks[l], vs[l], w, c, scratch);\n"
        "        h = r[0];\n        ks[l] = r[1];\n        vs[l] = r[2];\n        l = l + 1;\n"
        "    }\n"
        "    return h;\n"
        "}\n"
        f'let h = depth({put(f"tensor(rows(xs, 0, {PREFILL}), dtype: \"f32\")")}, '
        f'{put(f"tensor(span(0, {PREFILL}), dtype: \"f32\")")}, ks, vs, w, c, {layers}, scratch);\n'
        "let step = 0;\n"
        f"while (step < {steps}) {{\n"
        f"    let i = {PREFILL} + step;\n"
        "    let row = i - floor(i / array_length(xs)) * array_length(xs);\n"
        f'    h = depth({put("tensor([xs[row]], dtype: \"f32\")")}, {put("tensor([i], dtype: \"f32\")")}, '
        f"ks, vs, w, c, {layers}, scratch);\n"
        "    step = step + 1;\n"
        "}\n"
        "print(to_cpu(h));\nprint(device(h));\n"
    )


def stats_of(result):
    found = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))
    return found["allocated_bytes"], found["device"]


def run(source, *flags):
    path = WORK / "layer.lana"
    path.write_text(source)
    # macOS /usr/bin/time -l reports the peak resident set, which includes shared Metal buffers.
    timer = ["/usr/bin/time", "-l"] if FULL and METAL else []
    result = subprocess.run([*timer, CLI, "run", str(path), *LIMIT, *flags], capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stderr[-800:]
    return result


def decode(words, group_scales):
    """Independent GPTQ decode: W[i, o] = scale[i // 128, o] * (nibble - 8), row i = 8r + j."""
    shifts = (4 * np.arange(8, dtype=np.uint64))[None, :, None]
    nibbles = ((words.astype(np.uint64)[:, None, :] >> shifts) & 15).reshape(-1, words.shape[1]).astype(np.float64)
    return (nibbles - 8) * np.repeat(group_scales.astype(np.float64), 128, axis=0)


W = {name: decode(weights[f"{name}.q"], weights[f"{name}.s"]) for name in ["q_proj", "k_proj", "v_proj", "o_proj"]}
_experts = {}


def expert(name, e):
    """Decode one expert on first use: decoding all 128 at full size would take about 4.8 GB."""
    if (name, e) not in _experts:
        _experts[name, e] = decode(weights[f"{name}.q"][e], weights[f"{name}.s"][e])
    return _experts[name, e]


F = {name: weights[name].astype(np.float64) for name in ["input_norm", "post_norm", "q_norm", "k_norm", "router"]}


def check(stage, actual, reference, bound):
    assert actual.shape == reference.shape, (stage, actual.shape, reference.shape)
    ratio = np.abs(actual - reference) / (bound + TINY)
    assert ratio.max() <= 1, (stage, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return ratio.max()


def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def rope(x, positions):
    half = D // 2
    angles = np.array(positions, dtype=np.float64)[:, None] * float(CONFIG["rope_base"]) ** (-2.0 * np.arange(half) / D)
    cos, sin = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    terms = np.concatenate([np.abs(x1 * cos) + np.abs(x2 * sin), np.abs(x2 * cos) + np.abs(x1 * sin)], axis=-1)
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1), terms


def attention(q, k, v, positions):
    """Causal GQA in f64 with its error bound, as in tests/test_rope_attention.py."""
    out, bound = np.zeros(q.shape), np.zeros(q.shape)
    group = HEADS // KV
    for t, last in enumerate(positions):
        for h in range(HEADS):
            kk, vv = k[: last + 1, h // group], v[: last + 1, h // group]
            scores = kk @ q[t, h] / np.sqrt(D)
            p = np.exp(scores - scores.max())
            p /= p.sum()
            out[t, h] = p @ vv
            score_error = (D + 2) * U * (np.abs(kk) @ np.abs(q[t, h])) / np.sqrt(D) + 4 * U
            bound[t, h] = 2 * (p * score_error) @ np.abs(vv - out[t, h]) + (k.shape[0] + 3) * U * (p @ np.abs(vv))
    return out, bound


def per_slot(name, inputs, slots):
    pick = (lambda t, j: inputs[t]) if inputs.ndim == 2 else (lambda t, j: inputs[t, j])
    value = np.array([[pick(t, j) @ expert(name, e) for j, e in enumerate(row)] for t, row in enumerate(slots)])
    terms = np.array([[np.abs(pick(t, j)) @ np.abs(expert(name, e)) for j, e in enumerate(row)]
                      for t, row in enumerate(slots)])
    return value, terms


def check_layer(device, label, x, positions, s):
    """Every stage of one layer call against f64, from Lana's own previous-stage outputs."""
    T = x.shape[0]
    worst = {}
    worst["input norm"] = check("input norm", s["h"], rms(x, F["input_norm"]), (H / 2 + 6) * U * np.abs(rms(x, F["input_norm"])))
    for name, proj, width in [("q", "q_proj", HEADS), ("k", "k_proj", KV), ("v", "v_proj", KV)]:
        ref = (s["h"] @ W[proj]).reshape(T, width, D)
        terms = (np.abs(s["h"]) @ np.abs(W[proj])).reshape(T, width, D)
        worst[name] = check(name, s[name], ref, (H + 1) * U * terms)
    for name, norm in [("qn", "q_norm"), ("kn", "k_norm")]:
        ref = rms(s[name[0]], F[norm])
        worst[name] = check(name, s[name], ref, (D / 2 + 6) * U * np.abs(ref))
    for name in ["qr", "kr"]:
        ref, terms = rope(s[name[0] + "n"], positions)
        worst[name] = check(name, s[name], ref, 4 * U * terms)
    # The cache rows are the f16 rounding of this call's k and v, appended to the previous cache.
    new_k = s["keys"][-T:]
    assert np.array_equal(new_k, s["kr"].astype(np.float16).astype(np.float64)), f"{device} {label}: cached keys"
    assert np.array_equal(s["values"][-T:], s["v"].astype(np.float16).astype(np.float64)), f"{device} {label}: values"
    ref, bound = attention(s["qr"], s["keys"], s["values"], positions)
    worst["attention"] = check("attention", s["attention"], ref, bound)
    flat = s["attention"].reshape(T, HEADS * D)
    worst["o_proj"] = check("o_proj", s["o"], flat @ W["o_proj"], (HEADS * D + 1) * U * (np.abs(flat) @ np.abs(W["o_proj"])))
    # f32 addition is exact to check: round the f64 sum of the two f32 values once.
    assert np.array_equal(s["residual"], (x.astype(np.float32) + s["o"].astype(np.float32)).astype(np.float64)), label
    ref = rms(s["residual"], F["post_norm"])
    worst["post norm"] = check("post norm", s["h2"], ref, (H / 2 + 6) * U * np.abs(ref))
    worst["router"] = check("router", s["logits"], s["h2"] @ F["router"].T,
                            (H + 1) * U * (np.abs(s["h2"]) @ np.abs(F["router"]).T))
    expected = [sorted(range(E), key=lambda e: (-row[e], e))[:TOPK] for row in s["logits"]]
    assert s["slots"].astype(int).tolist() == expected, f"{device} {label}: selection"
    chosen = np.take_along_axis(s["logits"], s["slots"].astype(int), axis=1)
    p = np.exp(chosen - chosen.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    worst["weights"] = check("weights", s["weights"], p, (TOPK + 8) * U * p)
    idx = s["slots"].astype(int)
    for name in ["gate", "up"]:
        ref, terms = per_slot(name, s["h2"], idx)
        worst[name] = check(name, s[name], ref, (H + 1) * U * terms)
    act = s["gate"] / (1 + np.exp(-s["gate"])) * s["up"]
    worst["silu*up"] = check("silu*up", s["act"], act, 8 * U * np.abs(act))
    ref, terms = per_slot("down", s["act"], idx)
    worst["down"] = check("down", s["down"], ref, (I + 1) * U * terms)
    ref = np.einsum("tk,tkn->tn", s["weights"], s["down"])
    worst["combine"] = check("combine", s["combined"], ref,
                             (TOPK + 2) * U * np.einsum("tk,tkn->tn", np.abs(s["weights"]), np.abs(s["down"])))
    assert np.array_equal(s["out"], (s["residual"].astype(np.float32) + s["combined"].astype(np.float32)).astype(np.float64))
    return worst


finals = {}
for device in ["cpu", "metal"] if METAL else ["cpu"]:
    lines = run(program(device)).stdout.strip().splitlines()
    calls = ["prefill"] + [f"decode{i}" for i in range(DECODE)] + ["whole"]
    assert len(lines) == len(calls) * len(TRACE) + 1 and lines[-1] == device, (device, len(lines), lines[-1])
    traces = {}
    for c_index, label in enumerate(calls):
        chunk = lines[c_index * len(TRACE):(c_index + 1) * len(TRACE)]
        # Twelve printed digits identify each f32 exactly once rounded back to f32.
        traces[label] = {name: np.array(json.loads(line)).astype(np.float32).astype(np.float64)
                         for name, line in zip(TRACE, chunk)}
    spans = {"prefill": (0, PREFILL), "whole": (0, PREFILL + DECODE),
             **{f"decode{i}": (PREFILL + i, PREFILL + i + 1) for i in range(DECODE)}}
    totals = {}
    for label in calls:
        start, end = spans[label]
        worst = check_layer(device, label, x_all[start:end].astype(np.float64), list(range(start, end)), traces[label])
        totals = {k: max(totals.get(k, 0), v) for k, v in worst.items()}
    print(f"qwen layer {device}: worst error of the bound " + ", ".join(f"{k} {v:.2e}" for k, v in totals.items()))
    # SiLU is composed as g / (1 + exp(0 - g)): below about -88.7, exp overflows f32 to inf and the
    # result is -0 instead of a tiny negative value. The silu*up check above would fail on that.
    gates = np.concatenate([traces[label]["gate"].ravel() for label in calls])
    print(f"qwen layer {device}: gate values in [{gates.min():.3f}, {gates.max():.3f}]; "
          f"{int((gates < -88.7).sum())} below -88.7")
    finals[device] = traces["whole"]
    # Cached decoding equals the whole-sequence call, and the grown cache equals the whole cache.
    whole = traces["whole"]["out"]
    cached = np.concatenate([traces["prefill"]["out"]] + [traces[f"decode{i}"]["out"] for i in range(DECODE)])
    same = np.array_equal(cached, whole)
    assert np.array_equal(traces[f"decode{DECODE - 1}"]["keys"], whole_keys := traces["whole"]["keys"]), device
    if device == "metal":
        # Every Metal kernel computes each row on its own, so cached decoding is bit-identical.
        assert same, "metal: cached decoding differs from the whole sequence"
    else:
        # The CPU's f16 router matmul uses BLAS, whose blocking may depend on the token count, so
        # the first stage that may differ is the router logits; every earlier stage is bit-identical.
        first = next((name for name in TRACE if name not in ("keys", "values") and not np.array_equal(
            np.concatenate([traces["prefill"][name]] + [traces[f"decode{i}"][name] for i in range(DECODE)]),
            traces["whole"][name])), None)
        assert first in (None, "logits"), f"cpu: cached decoding first differs at {first}"
        diff = np.abs(cached - whole).max()
        assert same or diff <= 1e-5 * np.abs(whole).max(), f"cpu: cached decoding differs by {diff}"
        print(f"qwen layer cpu: first stage that differs between cached and whole: {first}")
    print(f"qwen layer {device}: cached decoding {'equals' if same else 'is within rounding of'} the whole sequence")

if METAL:
    # Residency: prefill and three decode steps, printing only the final output.
    stats = run(program("metal", trace=False), "--stats")
    device_totals = json.loads(re.search(r"LANAVM_STATS (\{.*\})", stats.stderr).group(1))["device"]
    weight_bytes = sum(a.nbytes for a in weights.values())
    # Reads: the KV range check reads back one max and one min for each of the two appended tensors
    # (4 per call, 1 + DECODE calls); each position three times (the q and k rope tables and
    # attention's validation, D045); and the printed outputs (every row x H). Nothing else.
    printed = (PREFILL + DECODE) * H
    assert device_totals["reads"] == 4 * (1 + DECODE) + 3 * (PREFILL + DECODE) + printed, device_totals
    # Uploads beyond the weights: inputs, positions, rope tables and scalar operands only.
    extra = device_totals["upload_bytes"] - weight_bytes
    assert 0 <= extra < 0.01 * weight_bytes, (device_totals, weight_bytes)
    print(f"qwen layer metal residency: {device_totals}; {extra} bytes uploaded beyond {weight_bytes} of weights")
    peak = re.search(r"(\d+)\s+maximum resident set size", stats.stderr)
    if peak:
        print(f"qwen layer metal peak resident set: {int(peak.group(1)) / 2**20:.0f} MiB "
              f"under --memory-limit-mib 1024 (weights {weight_bytes / 2**20:.0f} MiB)")
if not FULL:
    # Repeated execution: work per step is constant, and memory is bounded. The long run must fit
    # in the smallest whole-MiB cap that fits the short one (Metal runs fewer steps: each dispatch
    # costs about 2 ms). On Metal the process's peak resident set must also stay flat: before each
    # dispatch drained its own autorelease pool, it grew by about 70 KB per dispatch.
    def fits(device, steps, cap):
        path = WORK / "layer.lana"
        path.write_text(repeat_program(device, steps, 1))
        result = subprocess.run([CLI, "run", str(path), "--memory-limit-mib", str(cap)], capture_output=True,
                                text=True, timeout=900)
        assert result.returncode == 0 or "LANA_ERR_OOM" in result.stderr, result.stderr[-400:]
        return result.returncode == 0

    def resident_set(device, steps):
        path = WORK / "layer.lana"
        path.write_text(repeat_program(device, steps, 1))
        result = subprocess.run(["/usr/bin/time", "-l", CLI, "run", str(path)], capture_output=True, text=True,
                                timeout=900)
        assert result.returncode == 0, result.stderr[-400:]
        return int(re.search(r"(\d+)\s+maximum resident set size", result.stderr).group(1))

    for device in ["cpu", "metal"] if METAL else ["cpu"]:
        measured = {n: stats_of(run(repeat_program(device, n, 1), "--stats")) for n in (8, 16, 64)}
        (_, d8), (_, d16), (_, d64) = measured[8], measured[16], measured[64]
        for key in ("dispatches", "reads", "uploads", "upload_bytes"):
            assert d64[key] - d16[key] == 6 * (d16[key] - d8[key]), (device, key, d8, d16, d64)
        short, long = (32, 128) if device == "metal" else (128, 512)
        low, high = 4, 64  # binary search: the smallest cap that fits the short run
        while low < high:
            mid = (low + high) // 2
            low, high = (low, mid) if fits(device, short, mid) else (mid + 1, high)
        assert fits(device, long, low), f"{device}: {long} steps need more than the {low} MiB that {short} need"
        print(f"qwen layer {device} repeat: {short} and {long} decode steps both fit in {low} MiB; "
              f"{d16['dispatches'] - d8['dispatches']} dispatches per 8 steps, constant")
        if device == "metal":
            growth = resident_set(device, 128) - resident_set(device, 32)
            assert growth < 16 * 2**20, f"metal: peak resident set grew {growth} bytes from 32 to 128 steps"
            print(f"qwen layer metal repeat: peak resident set +{growth / 2**20:.1f} MiB from 32 to 128 steps")
if FULL and not REAL:
    # The cap is enforced: a limit below the weights fails cleanly with LANA_ERR_OOM, not a crash.
    path = WORK / "layer.lana"
    small = subprocess.run([CLI, "run", str(path), "--memory-limit-mib", "256"], capture_output=True, text=True,
                           timeout=1800)
    assert small.returncode != 0 and "LANA_ERR_OOM" in small.stderr, small.stderr[-400:]
    print("qwen layer full size: --memory-limit-mib 256 fails cleanly with LANA_ERR_OOM")
    if METAL:
        # Full depth (D045): one layer's weights run 48 times, each pass with its own KV cache,
        # through the prefill and DECODE one-token steps. Measures time, peak memory and the
        # smallest whole-MiB cap that fits; the full-model budget multiplies the weights by 48.
        import time
        path.write_text(repeat_program("metal", DECODE, 48))
        began = time.monotonic()
        depth = subprocess.run(["/usr/bin/time", "-l", CLI, "run", str(path), "--memory-limit-mib", "1024", "--stats"],
                               capture_output=True, text=True, timeout=3600)
        seconds = time.monotonic() - began
        assert depth.returncode == 0 and depth.stdout.strip().splitlines()[-1] == "metal", depth.stderr[-600:]
        out = np.array(json.loads(depth.stdout.strip().splitlines()[0]))
        assert out.shape == (1, H) and np.isfinite(out).all(), out.shape
        live, totals = stats_of(depth)
        peak = int(re.search(r"(\d+)\s+maximum resident set size", depth.stderr).group(1))
        tokens = PREFILL + DECODE
        print(f"qwen depth 48: {seconds:.1f} s for prefill {PREFILL} + {DECODE} decode steps; "
              f"{totals['dispatches']} dispatches; peak resident set {peak / 2**20:.0f} MiB; "
              f"live at end {live / 2**20:.0f} MiB; KV {48 * tokens * 2 * KV * D * 2} bytes")

        def depth_fits(cap):
            r = subprocess.run([CLI, "run", str(path), "--memory-limit-mib", str(cap)], capture_output=True, text=True,
                               timeout=3600)
            assert r.returncode == 0 or "LANA_ERR_OOM" in r.stderr, r.stderr[-400:]
            return r.returncode == 0

        low, high = 320, 1024
        while high - low > 8:
            mid = (low + high) // 2
            low, high = (low, mid) if depth_fits(mid) else (mid, high)
        print(f"qwen depth 48: fits in {high} MiB, not in {low} MiB (weights {weight_bytes / 2**20:.0f} MiB)")
if REAL:
    # Quantization difference, for information only: the same layer in f64 from the same inputs,
    # once with the GPTQ weights and once with the BF16 original, both with the f16 KV cache policy.
    # Attention covers every token; the MoE runs for the last token only, so only the experts the
    # BF16 router picks for it are fetched.
    import functools
    T, x64, p0 = PREFILL + DECODE, x_all.astype(np.float64), "model.layers.0."

    def forward(proj, norm, router, expert_of):
        h = rms(x64, norm("input_norm"))
        q = (h @ proj("q_proj")).reshape(T, HEADS, D)
        k = (h @ proj("k_proj")).reshape(T, KV, D)
        v = (h @ proj("v_proj")).reshape(T, KV, D).astype(np.float16).astype(np.float64)
        qr = rope(rms(q, norm("q_norm")), range(T))[0]
        kr = rope(rms(k, norm("k_norm")), range(T))[0].astype(np.float16).astype(np.float64)
        a = attention(qr[-1:], kr, v, [T - 1])[0].reshape(HEADS * D)
        r = x64[-1] + a @ proj("o_proj")
        h2 = rms(r, norm("post_norm"))
        logits = router @ h2
        top = sorted(range(E), key=lambda e: (-logits[e], e))[:TOPK]
        p = np.exp(logits[top] - logits[top].max())
        y = 0
        for pe, e in zip(p / p.sum(), top):
            g, u = h2 @ expert_of("gate", e), h2 @ expert_of("up", e)
            y = y + pe * ((g / (1 + np.exp(-g)) * u) @ expert_of("down", e))
        return r + y, top

    BF_PROJ = {"q_proj": [HEADS * D, H], "k_proj": [KV * D, H], "v_proj": [KV * D, H], "o_proj": [H, HEADS * D]}
    BF_NORM = {"input_norm": ("input_layernorm", H), "post_norm": ("post_attention_layernorm", H),
               "q_norm": ("self_attn.q_norm", D), "k_norm": ("self_attn.k_norm", D)}
    bf_proj = functools.cache(lambda n: checkpoint.bf16(f"{p0}self_attn.{n}.weight", BF_PROJ[n]).T)
    bf_norm = functools.cache(lambda n: checkpoint.bf16(f"{p0}{BF_NORM[n][0]}.weight", [BF_NORM[n][1]]))
    bf_expert = functools.cache(lambda n, e: checkpoint.bf16(f"{p0}mlp.experts.{e}.{n}_proj.weight",
                                                             [H, I] if n == "down" else [I, H]).T)
    gq_out, gq_top = forward(W.__getitem__, F.__getitem__, F["router"], expert)
    bf_out, bf_top = forward(bf_proj, bf_norm, checkpoint.bf16(f"{p0}mlp.gate.weight", [E, H]), bf_expert)
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    # The residual input dominates the output, so compare the layer's update to it.
    update = lambda out: out - x64[-1]
    for device, s in finals.items():
        same = s["slots"][-1].astype(int).tolist() == gq_top
        print(f"qwen real layer {device}: last-token update differs from f64 on the same GPTQ weights by "
              f"{rel(update(s['out'][-1]), update(gq_out)):.2e} (relative L2); routing "
              f"{'identical' if same else 'differs'}")
    attn = max(rel(W[n], bf_proj(n)) for n in BF_PROJ)
    both = sorted(set(gq_top) & set(bf_top))
    experts = max((rel(expert(n, e), bf_expert(n, e)) for e in both for n in ("gate", "up", "down")), default=0)
    fetched = sum(f.stat().st_size for f in (checkpoint.CACHE / "bf16").rglob("*") if f.is_file())
    print(f"qwen real layer quantization (informational): GPTQ vs BF16 weights, worst relative L2 "
          f"{attn:.3f} over attention projections and {experts:.3f} over {len(both)} shared experts; "
          f"last-token update differs by {rel(update(gq_out), update(bf_out)):.3f}; "
          f"{len(both)} of {TOPK} routed experts shared; {fetched} BF16 bytes cached")
if FULL:
    (WORK / "layer.bin").unlink()
print("QWEN_LAYER_PASS")
