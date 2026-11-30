"""Loading Accelana's weight manifest (tests/qwen/accelana.lana): header checks, per-tensor entries
for read_tensor and cache_get, each layer's expert table, and refusal of untrusted entries.

Small mode (tests/cases.json): a synthetic one-layer model directory in Accelana's format. With
`real`: the Qwen3-30B-A3B-Instruct-2507 q4 model Accelana pulled to ~/.accelana (16 GB, opt-in and
not in tests/cases.json): all 48 expert tables, timed, with sample tensors compared to their bytes.
"""
import copy
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time
from gpu import BACKEND, GPU

CLI = sys.argv[1]
REAL = sys.argv[2:] == ["real"]
ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-accelana-"))
LOADER = (ROOT / "tests/qwen/accelana.lana").read_text()
PARTS = [f"{p}_proj.{k}" for p in ("gate", "up", "down") for k in ("weight", "scales", "biases")]


def run(source, *flags):
    path = WORK / "program.lana"
    path.write_text(LOADER + source)
    return subprocess.run([CLI, "run", str(path), *flags], capture_output=True, text=True, timeout=600)


def lana_string(text):
    return json.dumps(str(text))


if REAL:
    model = pathlib.Path.home() / ".accelana/models/Qwen/Qwen3-30B-A3B-Instruct-2507/q4"
    manifest = json.loads((model / "manifest.json").read_text())
    samples = ["model.norm.weight", "model.layers.0.input_layernorm.weight",
               "model.layers.47.mlp.experts.127.down_proj.biases"]
    start = time.perf_counter()
    result = run(
        f"let dir = {lana_string(model)};\n"
        "let m = accelana_manifest(dir);\n"
        "let counts = [];\nlet l = 0;\n"
        "while (l < 48) { array_push(counts, array_length(accelana_experts(m, dir, l))); l = l + 1; }\n"
        "print(counts);\n"
        + 'let token = grant(capability("gpu"), "use");\n'
        'let w = accelana_load_layer(m, dir, 47, "gpu", token);\n'
        'print([shape(w["router"]), shape(w["q_proj"][0]), device(w["o_proj"][2])]);\n'
        + "".join(f"let e = accelana_entry(m, dir, {lana_string(n)});\n"
                  "print(to_cpu(read_tensor(e[0], e[1], e[2], e[3])));\n" for n in samples),
        "--memory-limit-mib", "2048")
    elapsed = time.perf_counter() - start
    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.splitlines()
    assert json.loads(lines[0]) == [128] * 48, lines[0]
    assert lines[1] == f"[[128, 2048], [4096, 256], {BACKEND}]", lines[1]
    for name, line in zip(samples, lines[2:]):
        t = manifest["tensors"][name]
        raw = (model / t["file"]).open("rb")
        raw.seek(t["offset"])
        words = struct.unpack(f"<{t['nbytes'] // 2}H", raw.read(t["nbytes"]))
        want = [struct.unpack("<f", struct.pack("<I", w << 16))[0] for w in words]
        got = json.loads(line)
        flat = got if not isinstance(got[0], list) else [v for row in got for v in row]
        # Printing keeps twelve significant digits, which identify each bf16 value.
        assert len(flat) == len(want) and all(abs(a - b) <= abs(b) * 1e-11 for a, b in zip(flat, want)), name
    print(f"ACCELANA_MANIFEST_PASS real: 48 layers x 128 experts validated in {elapsed:.1f} s")
    sys.exit(0)

# A synthetic model: layer 0 has a bf16 norm, one affine projection and two experts, in two files.
M, N = 4, 64


def tensor(file, data, dtype, shape):
    return {"file": file, "data": data, "dtype": dtype, "shape": shape}


def words(seed, count):
    return [(seed * 2654435761 + i * 40503) % 2**32 for i in range(count)]


def bf16s(values):
    return [struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in values]


# bf16 values with full 8-bit significands, tiny and huge exponents: exact in f32, not in f16.
ODD = [1.0078125, -3.0e-30, 2.5e30, -0.0]
tensors = {
    "model.norm.weight": tensor("weights-00002.safetensors", bf16s([1.0, -2.0, 0.5, 4.0]), "bfloat16", [4]),
    "model.layers.0.input_layernorm.weight": tensor("weights-00001.safetensors", bf16s(ODD), "bfloat16", [4]),
    "model.layers.0.post_attention_layernorm.weight": tensor("weights-00001.safetensors", bf16s([2.0] * 4), "bfloat16", [4]),
    "model.layers.0.self_attn.q_norm.weight": tensor("weights-00001.safetensors", bf16s([3.0] * 2), "bfloat16", [2]),
    "model.layers.0.self_attn.k_norm.weight": tensor("weights-00001.safetensors", bf16s([5.0] * 2), "bfloat16", [2]),
    # Router [experts = 2, hidden = 3].
    "model.layers.0.mlp.gate.weight": tensor("weights-00001.safetensors", bf16s([1, 2, 3, 4, 5, ODD[0]]), "bfloat16", [2, 3]),
}
for k, proj in enumerate(["q_proj", "k_proj", "v_proj", "o_proj"]):
    base = f"model.layers.0.self_attn.{proj}"
    tensors[f"{base}.weight"] = tensor("weights-00001.safetensors", words(1 + k, M * N // 8), "uint32", [M, N // 8])
    tensors[f"{base}.scales"] = tensor("weights-00001.safetensors", bf16s([0.5 + k] * M), "bfloat16", [M, 1])
    tensors[f"{base}.biases"] = tensor("weights-00001.safetensors", bf16s([-1.0 - k] * M), "bfloat16", [M, 1])
# Embedding and lm_head: affine [V = 5, N] tables (accelana_load_model, qwen_embed, qwen_logits).
V = 5
for k, table in enumerate(["model.embed_tokens", "lm_head"]):
    tensors[f"{table}.weight"] = tensor("weights-00001.safetensors", words(30 + k, V * N // 8), "uint32", [V, N // 8])
    tensors[f"{table}.scales"] = tensor("weights-00001.safetensors", bf16s([0.25 * (r + 1) + k for r in range(V)]), "bfloat16", [V, 1])
    tensors[f"{table}.biases"] = tensor("weights-00001.safetensors", bf16s([-0.5 * r - k for r in range(V)]), "bfloat16", [V, 1])
for e in range(2):
    for k, part in enumerate(PARTS):
        name = f"model.layers.0.mlp.experts.{e}.{part}"
        if part.endswith("weight"):
            tensors[name] = tensor("weights-00002.safetensors", words(10 * e + k, M * N // 8), "uint32", [M, N // 8])
        else:
            tensors[name] = tensor("weights-00002.safetensors", bf16s([e + k / 8] * M), "bfloat16", [M, 1])


DTYPES = {"uint32": "U32", "bfloat16": "BF16"}


def write_model(directory, tensors):
    """Writes SafeTensors files and returns the manifest (format version 2), with each expert's nine
    tensors adjacent and offsets counted from the start of each file."""
    directory.mkdir(parents=True, exist_ok=True)
    blobs, headers, entries, experts = {}, {}, {}, {}
    for name, t in tensors.items():
        blob = blobs.setdefault(t["file"], bytearray())
        code = "<I" if t["dtype"] == "uint32" else "<H"
        data = b"".join(struct.pack(code, v) for v in t["data"])
        headers.setdefault(t["file"], {})[name] = {"dtype": DTYPES[t["dtype"]], "shape": t["shape"],
                                                   "data_offsets": [len(blob), len(blob) + len(data)]}
        entries[name] = {"file": t["file"], "offset": len(blob), "nbytes": len(data), "dtype": t["dtype"],
                         "shape": t["shape"]}
        blob.extend(data)
    files = {}
    for file, blob in blobs.items():
        header = json.dumps(headers[file]).encode()
        header += b" " * (-len(header) % 8)
        (directory / file).write_bytes(struct.pack("<Q", len(header)) + header + blob)
        files[file] = {"bytes": 8 + len(header) + len(blob), "sha256": "unchecked"}
        for entry in entries.values():
            if entry["file"] == file:
                entry["offset"] += 8 + len(header)
    for e in range(2):
        names = [f"model.layers.0.mlp.experts.{e}.{p}" for p in PARTS]
        first, last = entries[names[0]], entries[names[-1]]
        experts[f"0.{e}"] = {"file": first["file"], "offset": first["offset"],
                             "length": last["offset"] + last["nbytes"] - first["offset"], "tensors": names}
    return {"format": "accelana-weights", "format_version": 2, "converter_version": 2,
            "model_type": "qwen3_moe", "bits": 4, "group_size": 64, "source": {}, "files": files,
            "tensors": entries, "experts": experts}


MODEL = WORK / "model"
MANIFEST = write_model(MODEL, tensors)
(MODEL / "manifest.json").write_text(json.dumps(MANIFEST))


def bf16_value(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


result = run(
    f"let dir = {lana_string(MODEL)};\n"
    "let m = accelana_manifest(dir);\n"
    "let table = accelana_experts(m, dir, 0);\n"
    "print(array_length(table));\n"
    "print(table[1][8]);\n"
    'let e = accelana_entry(m, dir, "model.norm.weight");\n'
    "print(read_tensor(e[0], e[1], e[2], e[3]));\n"
    'e = accelana_entry(m, dir, "model.layers.0.self_attn.q_proj.weight");\n'
    "print(read_tensor(e[0], e[1], e[2], e[3]));\n"
    # One expert through the array form of cache_get, as streaming reads it.
    "let x = table[1];\nlet paths = [];\nlet dtypes = [];\nlet shapes = [];\nlet offsets = [];\n"
    "let n = 0;\nwhile (n < 9) { array_push(dtypes, x[n][1]); array_push(shapes, x[n][2]); "
    "array_push(offsets, x[n][3]); n = n + 1; }\n"
    'let cache = tensor_cache(1000000, "cpu", grant(capability("gpu"), "use"));\n'
    "let got = cache_get(cache, x[0][0], dtypes, shapes, offsets);\n"
    "print(got[0]);\nprint(got[5]);\n"
    f"print(affine_matmul(ones([1, {N}], \"f32\"), got[0], got[1], got[2]));\n"
)
assert result.returncode == 0, result.stderr[-2000:]
lines = result.stdout.splitlines()
assert lines[0] == "2", lines[0]
last = MANIFEST["tensors"]["model.layers.0.mlp.experts.1.down_proj.biases"]
assert lines[1] == f"[{MODEL / 'weights-00002.safetensors'}, bf16, [{M}, 1], {last['offset']}]", lines[1]
assert json.loads(lines[2]) == [1.0, -2.0, 0.5, 4.0], lines[2]
q = tensors["model.layers.0.self_attn.q_proj.weight"]["data"]
assert json.loads(lines[3]) == [q[r * N // 8:(r + 1) * N // 8] for r in range(M)], lines[3]
w1 = tensors["model.layers.0.mlp.experts.1.gate_proj.weight"]["data"]
assert json.loads(lines[4]) == [w1[r * N // 8:(r + 1) * N // 8] for r in range(M)], lines[4]
up_biases = bf16_value(tensors["model.layers.0.mlp.experts.1.up_proj.biases"]["data"][0])
assert json.loads(lines[5]) == [[up_biases]] * M, lines[5]
# x = ones: each output is scale * (sum of its 64 nibbles) + 64 * bias.
s = bf16_value(tensors["model.layers.0.mlp.experts.1.gate_proj.scales"]["data"][0])
b = bf16_value(tensors["model.layers.0.mlp.experts.1.gate_proj.biases"]["data"][0])
want = [s * sum((w >> (4 * j)) & 15 for w in w1[r * N // 8:(r + 1) * N // 8] for j in range(8)) + 64 * b
        for r in range(M)]
assert json.loads(lines[6]) == [want], (lines[6], want)

# bf16 norms and router converted to f32 at load, on both devices (the router transposed).
DEVICES = ["cpu", BACKEND] if GPU else ["cpu"]
for dev in DEVICES:
    result = run(
        f"let dir = {lana_string(MODEL)};\n"
        "let m = accelana_manifest(dir);\n"
        'let token = grant(capability("gpu"), "use");\n'
        f'let w = accelana_load_layer(m, dir, 0, "{dev}", token);\n'
        'let names = ["input_norm", "post_norm", "q_norm", "k_norm", "router"];\n'
        "let i = 0;\nwhile (i < 5) { let t = w[names[i]]; print([dtype(t), device(t), shape(t)]); "
        "print(to_cpu(t)); i = i + 1; }\n"
        'print([dtype(w["v_proj"][0]), dtype(w["v_proj"][1]), device(w["v_proj"][2])]);\n'
        f'print(to_cpu(affine_matmul(accelana_place(ones([1, {N}], "f32"), "{dev}", token), '
        'w["v_proj"][0], w["v_proj"][1], w["v_proj"][2])));\n'
        # The router as the layer uses it: one plain product.
        f'print(to_cpu(matmul(accelana_place(tensor([[1, 10, 100]], dtype: "f32"), "{dev}", token), transpose(w["router"]))));\n',
        "--stats")
    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.splitlines()
    expect = [("input_norm", [4]), ("post_norm", [4]), ("q_norm", [2]), ("k_norm", [2]), ("router", [2, 3])]
    source = ["model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight",
              "model.layers.0.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight",
              "model.layers.0.mlp.gate.weight"]
    for i, ((name, shape), tensor_name) in enumerate(zip(expect, source)):
        assert lines[2 * i] == f"[f32, {dev}, {shape}]", (dev, name, lines[2 * i])
        values = [bf16_value(v) for v in tensors[tensor_name]["data"]]
        if name == "router":
            values = [values[0:3], values[3:6]]
        got = json.loads(lines[2 * i + 1])
        flat = lambda v: [x for row in v for x in row] if isinstance(v[0], list) else v
        assert all(abs(a - b) <= abs(b) * 1e-11 for a, b in zip(flat(got), flat(values))), (dev, name, got, values)
        assert len(flat(got)) == len(flat(values))
    assert lines[10] == f"[u32, bf16, {dev}]", lines[10]
    wv = tensors["model.layers.0.self_attn.v_proj.weight"]["data"]
    want = [2.5 * sum((x >> (4 * j)) & 15 for x in wv[r * N // 8:(r + 1) * N // 8] for j in range(8)) - 3.0 * 64
            for r in range(M)]
    assert json.loads(lines[11]) == [want], (dev, lines[11], want)
    r = [bf16_value(v) for v in tensors["model.layers.0.mlp.gate.weight"]["data"]]
    assert json.loads(lines[12]) == [[r[0] + 10 * r[1] + 100 * r[2], r[3] + 10 * r[4] + 100 * r[5]]], lines[12]
    if dev == BACKEND:
        # Every weight stayed on the GPU: the CPU read only the printed values.
        totals = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))["device"]
        printed = 4 + 4 + 2 + 2 + 6 + M + 2
        assert totals["reads"] == printed, totals

# Resident experts through qwen_layer's MoE path: slots [[1, 0]] pick expert 1 then 0, and each
# projection must use its own expert's weight, scales and biases (all distinct here).
LAYER = (ROOT / "tests/qwen/qwen_layer.lana").read_text()


def nibble_sum(name, r):
    return sum((x >> (4 * j)) & 15 for x in tensors[name]["data"][r * N // 8:(r + 1) * N // 8] for j in range(8))


for dev in DEVICES:
    result = run(
        LAYER + f"let dir = {lana_string(MODEL)};\n"
        "let m = accelana_manifest(dir);\n"
        'let token = grant(capability("gpu"), "use");\n'
        f'let w = accelana_load_layer(m, dir, 0, "{dev}", token);\n'
        f'let x = accelana_place(ones([1, {N}], "f32"), "{dev}", token);\n'
        f'let slots = accelana_place(tensor([[1, 0]], dtype: "f32"), "{dev}", token);\n'
        "let e = qwen_experts(slots, w);\n"
        "let i = 1;\nwhile (i < 4) { print(to_cpu(qwen_expert_linear(x, e[i], e[0]))); i = i + 1; }\n")
    assert result.returncode == 0, (dev, result.stderr[-2000:])
    lines = result.stdout.splitlines()
    for i, proj in enumerate(["gate", "up", "down"]):
        want = []
        for ex in (1, 0):
            base = f"model.layers.0.mlp.experts.{ex}.{proj}_proj"
            s = bf16_value(tensors[f"{base}.scales"]["data"][0])
            b = bf16_value(tensors[f"{base}.biases"]["data"][0])
            want.append([s * nibble_sum(f"{base}.weight", r) + 64 * b for r in range(M)])
        got = json.loads(lines[i])
        assert len(got) == 1 and all(abs(a - w_) <= 1e-4 * max(1.0, abs(w_))
                                     for g, wr in zip(got[0], want) for a, w_ in zip(g, wr)), (dev, proj, got, want)

# The model's ends: embedding rows decoded from the affine table, and logits through lm_head.
MODEL_LANA = (ROOT / "tests/qwen/qwen_model.lana").read_text()


def affine_rows(table):
    out = []
    for r in range(V):
        s_ = bf16_value(tensors[f"{table}.scales"]["data"][r])
        b_ = bf16_value(tensors[f"{table}.biases"]["data"][r])
        w_ = tensors[f"{table}.weight"]["data"][r * N // 8:(r + 1) * N // 8]
        out.append([s_ * ((x >> (4 * j)) & 15) + b_ for x in w_ for j in range(8)])
    return out


for dev in DEVICES:
    result = run(
        LAYER + MODEL_LANA + f"let dir = {lana_string(MODEL)};\n"
        "let m = accelana_manifest(dir);\n"
        'let token = grant(capability("gpu"), "use");\n'
        f'let model = accelana_load_model(m, dir, 1, "{dev}", token);\n'
        "let top = model[1];\n"
        f'print(device(top["lm_head"][0]));\n'
        f'print(to_cpu(qwen_embed([3, 0, 3], top, "{dev}", token)));\n'
        f'top["norm"] = qwen_place(ones([{N}], "f32"), "{dev}", token);\n'
        f'print(to_cpu(qwen_logits(qwen_place(ones([1, {N}], "f32"), "{dev}", token), top)));\n')
    assert result.returncode == 0, (dev, result.stderr[-2000:])
    lines = result.stdout.splitlines()
    assert lines[0] == dev, (dev, lines[0])
    embed = affine_rows("model.embed_tokens")
    assert json.loads(lines[1]) == [embed[3], embed[0], embed[3]], (dev, lines[1])
    # rms_norm(ones) with a unit norm is ones (to f32 rounding), so each logit is its row's sum.
    want = [sum(row) for row in affine_rows("lm_head")]
    got = json.loads(lines[2])[0]
    assert all(abs(a - b) <= 1e-5 * max(1.0, abs(b)) for a, b in zip(got, want)) and len(got) == V, (dev, got, want)

# D053: the embedding lookup stays on the device; the CPU reads none of its values.
if BACKEND in DEVICES:
    result = run(
        LAYER + MODEL_LANA + f"let dir = {lana_string(MODEL)};\n"
        "let m = accelana_manifest(dir);\n"
        'let token = grant(capability("gpu"), "use");\n'
        'let model = accelana_load_model(m, dir, 1, "gpu", token);\n'
        'let x = rms_norm(qwen_embed([3, 0, 3, 4], model[1], "gpu", token), '
        f'qwen_place(ones([{N}], "f32"), "gpu", token), 0.000001);\n',
        "--stats")
    assert result.returncode == 0, result.stderr[-2000:]
    totals = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))["device"]
    assert totals["reads"] == 0, totals

# Untrusted entries are refused before any read uses them.
expert_name = "model.layers.0.mlp.experts.0.up_proj.scales"
plain_name = "model.layers.0.self_attn.q_proj.weight"


def changed(edit):
    manifest = copy.deepcopy(MANIFEST)
    edit(manifest)
    return manifest


def swap_order(m):
    names = m["experts"]["0.1"]["tensors"]
    names[0], names[1] = names[1], names[0]


def header_edit(edit):
    """A manifest edit that rewrites weights-00002's SafeTensors header instead."""
    def apply(m, directory):
        path = directory / "weights-00002.safetensors"
        data = path.read_bytes()
        n = struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8:8 + n])
        edit(header)
        new = json.dumps(header).encode()
        new += b" " * (-len(new) % 8)
        path.write_bytes(struct.pack("<Q", len(new)) + new + data[8 + n:])
    return apply


REFUSALS = [
    (lambda m: m.update(format="other"), "not accelana-weights"),
    (lambda m: m.update(format_version=1), "unsupported format_version"),
    (lambda m: m.update(model_type="gpt_oss"), "unsupported model_type"),
    (lambda m: m.update(bits=8), "unsupported bits"),
    (lambda m: m.update(group_size=32), "unsupported group_size"),
    # Only listed files are read, and every listed name must be plain.
    (lambda m: m["files"].update({"../escape.safetensors": {"bytes": 0}}), "bad file"),
    (lambda m: m["files"].update({"sub/w.safetensors": {"bytes": 0}}), "bad file"),
    (lambda m: m["files"].update({"..": {"bytes": 0}}), "bad file"),
    (lambda m: m["tensors"][plain_name].update(file="../weights-00001.safetensors"), "unlisted file"),
    (lambda m: m["tensors"][plain_name].update(file="weights-00009.safetensors"), "unlisted file"),
    (lambda m: m["experts"]["0.1"].update(file="weights-00009.safetensors"), "unlisted file"),
    (lambda m: m["tensors"].pop(plain_name), "missing tensor"),
    (lambda m: m["tensors"][plain_name].update(file="weights-00002.safetensors"), "tensor not in its file"),
    (lambda m: m["experts"]["0.0"].update(file="weights-00001.safetensors"), "tensor not in its file"),
    (swap_order, "expert tensor order"),
    # The headers themselves are checked by safetensors_index (D050, D057).
    (header_edit(lambda h: h[expert_name].update(dtype="I8")), "LANA_ERR_INVALID_PARAMETERS"),
    (header_edit(lambda h: h[expert_name].update(shape=[M, 2])), "LANA_ERR_INVALID_PARAMETERS"),
    (header_edit(lambda h: h[expert_name].update(data_offsets=[0, 8])), "LANA_ERR_INVALID_PARAMETERS"),
]
for i, (edit, message) in enumerate(REFUSALS):
    directory = WORK / f"bad{i}"
    directory.mkdir()
    for file in MANIFEST["files"]:
        (directory / file).write_bytes((MODEL / file).read_bytes())
    if edit.__name__ == "apply":
        edit(MANIFEST, directory)
        (directory / "manifest.json").write_text(json.dumps(MANIFEST))
    else:
        (directory / "manifest.json").write_text(json.dumps(changed(edit)))
    result = run(f"let dir = {lana_string(directory)};\nlet m = accelana_manifest(dir);\n"
                 "print(array_length(accelana_experts(m, dir, 0)));\n"
                 f"print(accelana_entry(m, dir, {lana_string(plain_name)}));\n")
    assert result.returncode != 0 and message in result.stderr, (message, result.stdout, result.stderr[-500:])
print("ACCELANA_MANIFEST_PASS")
