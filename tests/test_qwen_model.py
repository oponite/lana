"""The Qwen3-MoE model harness (tests/qwen/qwen_model.lana): embedding, the layer stack, final norm,
lm_head and greedy decoding with its stopping rule (batch 10).

Small mode (tests/cases.json): two synthetic layers at small widths, on CPU and Metal. With `real`:
all 48 layers of the pinned Qwen3-30B-A3B GPTQ-Int4 checkpoint on Metal, from the files that
`python3 tests/qwen/checkpoint.py` converts (about 15.6 GB in ~/.cache/lana-gpu/stacked), under
`--memory-limit-mib 17408`. Opt-in and not in tests/cases.json.

One Lana run generates greedily from a fixed prompt, then runs the prompt and the generated tokens
again as one whole-sequence call from empty caches, printing every layer's trace. Checks, with the
tolerances fixed when batch 10 was planned:
- every stage of every layer against f64 from Lana's own previous-stage outputs (tests/qwen/reference.py);
- the final norm and lm_head against f64 from Lana's last hidden state;
- end to end: the logits within 1e-3 relative L2 of f64 on the identical quantized weights, with the
  same top token at every position, unless a near-tie flips routing (then reported, not asserted);
- greedy choice and stopping; cached decoding equal to the whole sequence (bit for bit on Metal).

numpy is a test-only reference dependency; the test skips without it.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time

try:
    import numpy as np
except ImportError:
    print("QWEN_MODEL_SKIP: numpy reference requires numpy")
    sys.exit(0)
from qwen import checkpoint, reference

CLI = sys.argv[1]
REAL = sys.argv[2:] == ["real"]
ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-qwen-model-"))
METAL = sys.platform == "darwin"
U = reference.U
TRACE = ["h", "q", "k", "v", "qn", "kn", "qr", "kr", "keys", "values", "attention", "o", "residual",
         "h2", "logits", "slots", "weights", "gate", "up", "act", "down", "combined", "out"]

if REAL:
    assert METAL, "the real model runs on Metal"
    LAYERS, H = 48, checkpoint.H
    CONFIG = {"heads": 32, "kv_heads": 4, "head_dim": 128, "rope_base": 1000000, "capacity": 16, "top_k": 8}
    WORDS = ["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"]
    PROMPT, STOPS, VOCAB_IDS = checkpoint.prompt_ids(WORDS)
    MAX_NEW, DEVICES, LIMIT = 4, ["metal"], ["--memory-limit-mib", "17408"]
    DIR = checkpoint.STACKED
    missing = [l for l in range(LAYERS) if not (DIR / f"layer{l}.json").exists()]
    assert not missing and (DIR / "model.json").exists(), f"convert first: missing layers {missing[:5]}"
else:
    H, HEADS, KV, D, E, I, TOPK, VOCAB, LAYERS = 256, 4, 2, 64, 16, 128, 4, 512, 2
    CONFIG = {"heads": HEADS, "kv_heads": KV, "head_dim": D, "rope_base": 1000000, "capacity": 16, "top_k": TOPK}
    PROMPT, STOPS, MAX_NEW = [3, 141, 59, 265, 35], [], 4
    DEVICES, LIMIT, DIR = ["cpu", "metal"] if METAL else ["cpu"], [], WORK
    rng = np.random.default_rng(10)

    def gptq(experts, n, m, scale):
        shape = (experts, n // 8, m) if experts else (n // 8, m)
        scales = (experts, n // 128, m) if experts else (n // 128, m)
        words = np.frombuffer(rng.bytes(4 * int(np.prod(shape))), dtype="<u4").reshape(shape)
        return words, (rng.uniform(0.5, 1.5, scales) * scale).astype("<f2")

    for l in range(LAYERS):
        w = {"input_norm": rng.uniform(0.5, 1.5, H).astype("<f2"), "post_norm": rng.uniform(0.5, 1.5, H).astype("<f2"),
             "q_norm": rng.uniform(0.5, 1.5, D).astype("<f2"), "k_norm": rng.uniform(0.5, 1.5, D).astype("<f2"),
             "router": rng.normal(0, 0.06, (E, H)).astype("<f2")}
        for name, (experts, n, m, scale) in {"q_proj": (0, H, HEADS * D, 0.01), "k_proj": (0, H, KV * D, 0.01),
                                             "v_proj": (0, H, KV * D, 0.01), "o_proj": (0, HEADS * D, H, 0.01),
                                             "gate": (E, H, I, 0.01), "up": (E, H, I, 0.01),
                                             "down": (E, I, H, 0.02)}.items():
            w[f"{name}.q"], w[f"{name}.s"] = gptq(experts, n, m, scale)
        checkpoint.write_stacked(f"layer{l}", w, WORK)
    # lm_head row perm[i] is token i's embedding: the residual stream carries the input embedding, so
    # each token tends to predict perm of itself and decoding walks through distinct tokens.
    embed = rng.normal(0, 0.5, (VOCAB, H)).astype("<f2")
    perm = rng.permutation(VOCAB)
    lm = np.empty_like(embed)
    lm[perm] = embed
    checkpoint.write_stacked("model", {"embed": embed, "lm_head": lm, "norm": rng.uniform(0.5, 1.5, H).astype("<f2")},
                             WORK)

WEIGHTS = [checkpoint.stacked(f"layer{l}", DIR)[1] for l in range(LAYERS)]
MODEL = checkpoint.stacked("model", DIR)[1]
FILES = {"layers": [[str(DIR / f"layer{l}.bin"), str(DIR / f"layer{l}.json")] for l in range(LAYERS)],
         "model": [str(DIR / "model.bin"), str(DIR / "model.json")]}


def program(dev, stops, whole):
    """Load the model, generate, print the tokens and each step's logits; with `whole`, also the
    whole-sequence call's traces and logits. Ends with the logits' device."""
    source = (ROOT / "tests/qwen/qwen_layer.lana").read_text() + (ROOT / "tests/qwen/qwen_model.lana").read_text()
    source += (
        'let token = grant(capability("gpu"), "use");\n'
        f'let dev = "{dev}";\n'
        f"let files = result_value(json_parse({json.dumps(json.dumps(FILES))}));\n"
        "fn qwen_load(entry, dev, token) {\n"
        "    let index = result_value(json_parse(read_text(entry[1])));\n"
        "    let w = map_new();\n"
        "    let names = map_keys(index);\n"
        "    let n = 0;\n"
        "    while (n < array_length(names)) {\n"
        "        let e = index[names[n]];\n"
        "        w[names[n]] = qwen_place(read_tensor(entry[0], e[0], e[1], e[2]), dev, token);\n"
        "        n = n + 1;\n"
        "    }\n"
        "    return w;\n"
        "}\n"
        "let layers = [];\n"
        "let l = 0;\n"
        'while (l < array_length(files["layers"])) { array_push(layers, qwen_load(files["layers"][l], dev, token)); '
        "l = l + 1; }\n"
        'let m = qwen_load(files["model"], dev, token);\n'
        f"let c = result_value(json_parse({json.dumps(json.dumps(CONFIG))}));\n"
        f"let prompt = {json.dumps(PROMPT)};\n"
        f"let g = qwen_generate(prompt, {MAX_NEW}, {json.dumps(stops)}, layers, m, c, dev, token);\n"
        "print(g[0]);\n"
        "let i = 0;\n"
        "while (i < array_length(g[1])) { print(to_cpu(g[1][i])); i = i + 1; }\n"
    )
    if whole:
        source += (
            "let seq = [];\n"
            "i = 0;\n"
            "while (i < array_length(prompt)) { array_push(seq, prompt[i]); i = i + 1; }\n"
            "i = 0;\n"
            "while (i < array_length(g[0]) - 1) { array_push(seq, g[0][i]); i = i + 1; }\n"
            "print(to_cpu(qwen_whole(seq, array_length(prompt) - 1, layers, m, c, dev, token, true)));\n"
        )
    return source + "print(device(g[1][0]));\n"


def run(dev, stops, whole, *flags):
    (WORK / "model.lana").write_text(program(dev, stops, whole))
    timer = ["/usr/bin/time", "-l"] if REAL else []
    began = time.monotonic()
    with open(WORK / "out.txt", "w") as out:
        result = subprocess.run([*timer, CLI, "run", str(WORK / "model.lana"), *LIMIT, *flags], stdout=out,
                                stderr=subprocess.PIPE, text=True, timeout=7200)
    assert result.returncode == 0, result.stderr[-1500:]
    return result, time.monotonic() - began


def as_f32(line):
    # Twelve printed digits identify each f32 exactly once rounded back to f32.
    return np.array(json.loads(line)).astype(np.float32).astype(np.float64)


def lm_head(hn):
    """f64 logits and their |terms|, in chunks: the whole f64 lm_head would take 2.5 GB."""
    w = MODEL["lm_head"]
    out, terms = np.zeros((hn.shape[0], w.shape[0])), np.zeros((hn.shape[0], w.shape[0]))
    for start in range(0, w.shape[0], 16384):
        chunk = w[start:start + 16384].astype(np.float64)
        out[:, start:start + 16384], terms[:, start:start + 16384] = hn @ chunk.T, np.abs(hn) @ np.abs(chunk).T
    return out, terms


def expected_tokens(rows, stops):
    """Greedy: the largest logit, lower id first on ties; stop after MAX_NEW or a stop token (kept)."""
    tokens = []
    for row in rows:
        tokens.append(int(np.flatnonzero(row[0] == row[0].max())[0]))
        if len(tokens) == MAX_NEW or tokens[-1] in stops:
            break
    return tokens


for dev in DEVICES:
    result, seconds = run(dev, STOPS, True, "--stats")
    with open(WORK / "out.txt") as out:
        tokens = [int(t) for t in json.loads(out.readline())]
        rows = [as_f32(out.readline()) for _ in tokens]
        traces = [{name: as_f32(out.readline()) for name in TRACE} for _ in range(LAYERS)]
        whole = as_f32(out.readline())
        assert out.readline().strip() == dev
    # Stopping and the greedy rule, from the logits that decided each token.
    assert tokens == expected_tokens(rows, STOPS), (dev, tokens)
    seq, n = PROMPT + tokens[:-1], len(PROMPT)
    T = len(seq)
    # Cached decoding against the whole sequence.
    cached = np.concatenate(rows)
    assert whole.shape == cached.shape == (len(tokens), MODEL["lm_head"].shape[0]), (whole.shape, cached.shape)
    if dev == "metal":
        assert np.array_equal(cached, whole), "metal: cached decoding differs from the whole sequence"
    else:
        # The CPU's f16 matmuls use BLAS, whose blocking may depend on the token count.
        assert np.abs(cached - whole).max() <= 1e-5 * np.abs(whole).max(), "cpu: cached decoding differs"
    # Every layer, stage by stage from Lana's own values; and the same layers in f64 end to end.
    x = MODEL["embed"][seq].astype(np.float64)
    assert np.array_equal(traces[0]["h"].shape, (T, H))
    # x_ref follows f64's own routing; x_led follows Lana's selections, isolating arithmetic error.
    x_ref, x_led, worst, flips, gates = x.copy(), x.copy(), {}, [], []
    for l, s in enumerate(traces):
        layer = reference.Layer(WEIGHTS[l], CONFIG)
        for k, v in layer.check(x, list(range(T)), s, f"{dev} layer {l}").items():
            worst[k] = max(worst.get(k, 0), v)
        x_ref, tops, margins = layer.forward(x_ref)
        x_led = layer.forward(x_led, slots=s["slots"])[0]
        flips += [(l, t, margins[t]) for t in range(T) if sorted(tops[t]) != sorted(s["slots"][t].astype(int).tolist())]
        gates.append((s["gate"].min(), s["gate"].max()))
        x = s["out"]
    print(f"qwen model {dev}: {LAYERS} layers, worst error of the bound " +
          ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    low, high = min(g[0] for g in gates), max(g[1] for g in gates)
    print(f"qwen model {dev}: gate values in [{low:.3f}, {high:.3f}] over all layers")
    # Final norm and lm_head, from Lana's last hidden state, at the positions that decided tokens.
    norm = MODEL["norm"].astype(np.float64)
    hn = reference.rms(x[n - 1:], norm)
    ref, terms = lm_head(hn)
    final = reference.check("final norm and lm_head", whole, ref, ((H + 1) + (H / 2 + 6)) * U * terms)
    print(f"qwen model {dev}: final norm and lm_head {final:.2e} of the bound")
    # End to end in f64 on the identical quantized weights.
    def against(hidden):
        ref64 = lm_head(reference.rms(hidden[n - 1:], norm))[0]
        rel = np.linalg.norm(whole - ref64, axis=1) / np.linalg.norm(ref64, axis=1)
        return rel.max(), all(int(np.argmax(a)) == int(np.argmax(b)) for a, b in zip(whole, ref64))

    rel, same_top = against(x_ref)
    led_rel, led_top = against(x_led)
    worst_margin = max((m for *_, m in flips), default=0)
    print(f"qwen model {dev}: logits vs f64 end to end: relative L2 up to {rel:.2e}, top token "
          f"{'identical' if same_top else 'differs'} at every position; {len(flips)} routing flips of "
          f"{LAYERS * T} selections, at layers {sorted({l for l, *_ in flips})}, f64 margin at most "
          f"{worst_margin:.2e}")
    print(f"qwen model {dev}: logits vs f64 following Lana's routing: relative L2 up to {led_rel:.2e}, top "
          f"token {'identical' if led_top else 'differs'}")
    assert led_rel <= 1e-3 and led_top, (dev, led_rel)
    if not flips:
        assert rel <= 1e-3 and same_top, (dev, rel, same_top)
    print(f"qwen model {dev}: tokens {tokens} from prompt {PROMPT}")
    if REAL:
        names = {i: w for w, i in VOCAB_IDS.items()}
        print(f"qwen model: prompt {WORDS} generates {[names.get(t, t) for t in tokens]}; "
              f"' Paris' (12095) first: {tokens[0] == VOCAB_IDS['ĠParis']}")
        stats = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))
        peak = int(re.search(r"(\d+)\s+maximum resident set size", result.stderr).group(1))
        weight_bytes = sum(a.nbytes for w in WEIGHTS for a in w.values()) + sum(a.nbytes for a in MODEL.values())
        print(f"qwen model resources: {seconds:.1f} s; peak resident set {peak / 2**20:.0f} MiB under "
              f"--memory-limit-mib 17408; weights {weight_bytes} bytes; device {stats['device']}")
        # The cap is enforced: a limit just below the weights (15,913 MiB) fails cleanly.
        (WORK / "model.lana").write_text(program(dev, STOPS, False))
        small = subprocess.run([CLI, "run", str(WORK / "model.lana"), "--memory-limit-mib", "15872"],
                               capture_output=True, text=True, timeout=3600)
        assert small.returncode != 0 and "LANA_ERR_OOM" in small.stderr, small.stderr[-600:]
        print("qwen model: --memory-limit-mib 15872 fails cleanly with LANA_ERR_OOM")
    else:
        # A stop token ends decoding, and is kept.
        assert len(set(tokens)) == len(tokens), f"{dev}: synthetic decoding repeats a token: {tokens}"
        stop = tokens[2]
        run(dev, [stop], False)
        with open(WORK / "out.txt") as out:
            stopped = [int(t) for t in json.loads(out.readline())]
        assert stopped == tokens[:tokens.index(stop) + 1], (dev, stopped, tokens)
        print(f"qwen model {dev}: stop token {stop} ends decoding at {stopped}")
print("QWEN_MODEL_PASS")
