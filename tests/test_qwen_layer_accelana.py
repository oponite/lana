"""qwen_layer (tests/qwen/qwen_layer.lana) on Accelana-format weights (D052), end to end, CPU and Metal.

The weights are GPTQ weights rewritten in MLX's affine layout so both decode to identical matrices:
GPTQ words [in/8, out] transpose to affine words [out, in/8]; each 128-row GPTQ scale becomes two
64-column affine scales, with bias -8 * scale. Scales have 8 significant bits, exact in f16 and bf16,
so s * nibble + b equals s * (nibble - 8) exactly. Norms are f32 and the router is f32 [hidden, experts],
as accelana_load_layer returns them. The layer's output is checked against reference.Layer.forward
in f64 on the GPTQ weights, following Lana's own expert picks so routing ties cannot flip the check.

numpy is a test-only reference dependency; the test skips without it.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

try:
    import numpy as np
except ImportError:
    print("QWEN_LAYER_ACCELANA_SKIP: numpy reference requires numpy")
    sys.exit(0)

from qwen import reference

CLI = sys.argv[1]
ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-qwen-accelana-"))
H, HEADS, KV, D, E, I, TOPK, T = 256, 4, 2, 64, 16, 128, 4, 5
CONFIG = {"heads": HEADS, "kv_heads": KV, "head_dim": D, "rope_base": 1000000, "capacity": 16, "top_k": TOPK}
rng = np.random.default_rng(52)


def scales(shape, scale):
    # 8 significant bits times a power of two: exact in f16 and bf16, and every scale times a nibble is exact in f32.
    return (rng.integers(128, 256, shape) / 128 * 2.0 ** np.round(np.log2(scale))).astype(np.float16)


def gptq(experts, n, m, scale):
    shape = (experts, n // 8, m) if experts else (n // 8, m)
    words = rng.integers(0, 2**32, shape, dtype=np.uint64).astype(np.uint32)
    return words, scales((experts, n // 128, m) if experts else (n // 128, m), scale)


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    assert np.all(bits & 0xFFFF == 0), "value not exact in bf16"
    return (bits >> 16).astype(np.uint16)


def affine(words, group_scales):
    """GPTQ [in/8, out] words and [in/128, out] scales as affine [w, scales, biases] (bf16 bits)."""
    s = np.repeat(group_scales.astype(np.float32).T, 2, axis=1)  # [out, in/64]
    return [np.ascontiguousarray(words.T), bf16(s), bf16(-8 * s)]


weights = {
    "input_norm": rng.uniform(0.5, 1.5, H).astype(np.float16),
    "post_norm": rng.uniform(0.5, 1.5, H).astype(np.float16),
    "q_norm": rng.uniform(0.5, 1.5, D).astype(np.float16),
    "k_norm": rng.uniform(0.5, 1.5, D).astype(np.float16),
    "router": rng.normal(0, 0.06, (E, H)).astype(np.float16),
}
SIZES = {"q_proj": (0, H, HEADS * D, 0.01), "k_proj": (0, H, KV * D, 0.01), "v_proj": (0, H, KV * D, 0.01),
         "o_proj": (0, HEADS * D, H, 0.01), "gate": (E, H, I, 0.01), "up": (E, H, I, 0.01), "down": (E, I, H, 0.02)}
for name, (experts, n, m, scale) in SIZES.items():
    weights[f"{name}.q"], weights[f"{name}.s"] = gptq(experts, n, m, scale)

# One raw file; index maps each Lana weight name to [dtype, shape, offset] or a list of those.
index, blob = {}, bytearray()


def put(array, dtype):
    entry = [dtype, list(array.shape), len(blob)]
    blob.extend(array.astype(array.dtype.newbyteorder("<")).tobytes())
    return entry


for name in ["input_norm", "post_norm", "q_norm", "k_norm"]:
    index[name] = put(weights[name].astype(np.float32), "f32")
index["router_t"] = put(np.ascontiguousarray(weights["router"].astype(np.float32).T), "f32")
for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
    index[name] = [put(a, d) for a, d in zip(affine(weights[f"{name}.q"], weights[f"{name}.s"]), ["u32", "bf16", "bf16"])]
for name in ["gate", "up", "down"]:
    per_expert = [affine(weights[f"{name}.q"][e], weights[f"{name}.s"][e]) for e in range(E)]
    index[name] = [[put(per_expert[e][k], d) for e in range(E)] for k, d in enumerate(["u32", "bf16", "bf16"])]
(WORK / "layer.bin").write_bytes(bytes(blob))
(WORK / "index.json").write_text(json.dumps(index))
x = rng.normal(0, 1, (T, H)).astype(np.float32)
(WORK / "x.json").write_text(json.dumps(x.tolist()))

LAYER = reference.Layer(weights, CONFIG)
DEVICES = ["cpu", "metal"] if sys.platform == "darwin" else ["cpu"]
for dev in DEVICES:
    place = (lambda e: f'to_device({e}, "metal", token)') if dev == "metal" else (lambda e: e)
    path = json.dumps(str(WORK / "layer.bin"))
    source = (ROOT / "tests/qwen/qwen_layer.lana").read_text() + (
        'let token = grant(capability("gpu"), "use");\n'
        f'let index = result_value(json_parse(read_text("{WORK / "index.json"}")));\n'
        f'let xs = result_value(json_parse(read_text("{WORK / "x.json"}")));\n'
        f"fn load(e, token) {{ return {place(f'read_tensor({path}, e[0], e[1], e[2])')}; }}\n"
        "fn load_all(entries, token) {\n"
        "    let out = [];\n    let i = 0;\n"
        "    while (i < array_length(entries)) { array_push(out, load(entries[i], token)); i = i + 1; }\n"
        "    return out;\n}\n"
        "let w = map_new();\n"
        'let plain = ["input_norm", "post_norm", "q_norm", "k_norm", "router_t"];\n'
        "let i = 0;\nwhile (i < 5) { w[plain[i]] = load(index[plain[i]], token); i = i + 1; }\n"
        'let proj = ["q_proj", "k_proj", "v_proj", "o_proj"];\n'
        "i = 0;\nwhile (i < 4) { w[proj[i]] = load_all(index[proj[i]], token); i = i + 1; }\n"
        'let experts = ["gate", "up", "down"];\n'
        "i = 0;\nwhile (i < 3) {\n"
        "    let lists = [];\n    let k = 0;\n"
        "    while (k < 3) { array_push(lists, load_all(index[experts[i]][k], token)); k = k + 1; }\n"
        "    w[experts[i]] = lists;\n    i = i + 1;\n}\n"
        f"let c = result_value(json_parse({json.dumps(json.dumps(CONFIG))}));\n"
        "let p = [];\ni = 0;\n"
        f"while (i < {T}) {{ array_push(p, i); i = i + 1; }}\n"
        "let trace = map_new();\n"
        f'let r = qwen_layer({place("tensor(xs, dtype: \"f32\")")}, {place("tensor(p, dtype: \"f32\")")}, '
        "[], [], w, c, trace);\n"
        'print(to_cpu(trace["slots"]));\nprint(to_cpu(r[0]));\nprint(device(r[0]));\n')
    program = WORK / f"program_{dev}.lana"
    program.write_text(source)
    result = subprocess.run([CLI, "run", str(program)], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, (dev, result.stderr[-2000:])
    lines = result.stdout.splitlines()
    slots = np.array(json.loads(lines[0]))
    out = np.array(json.loads(lines[1]), dtype=np.float64)
    assert lines[2] == dev, (dev, lines[2])
    ref, tops, margins = LAYER.forward(x.astype(np.float64), slots=slots)
    ref = np.array(ref)
    # Lana's picks must be f64's own picks wherever the routing margin is not a near-tie.
    for t in range(T):
        own = LAYER.forward(x.astype(np.float64))[1][t]
        assert sorted(own) == sorted(slots[t].astype(int).tolist()) or margins[t] < 1e-3, (dev, t, own, slots[t])
    error = np.abs(out - ref).max() / np.abs(ref).max()
    # f32 arithmetic through attention, the f16 KV policy and the MoE: far below 1e-3 of the scale.
    assert error <= 1e-3, (dev, error)
    print(f"qwen layer accelana {dev}: max error {error:.2e} of the output scale")
print("QWEN_LAYER_ACCELANA_PASS")
