"""Loading Accelana's weight manifest (tests/qwen/accelana.lana): header checks, per-tensor entries
for read_tensor and cache_get, each layer's expert table, and refusal of untrusted entries.

Small mode (tests/cases.json): a synthetic one-layer model directory in Accelana's format. With
`real`: the Qwen3-30B-A3B-Instruct-2507 q4 model Accelana pulled to ~/.accelana (16 GB, opt-in and
not in tests/cases.json): all 48 expert tables, timed, with sample tensors compared to their bytes.
"""
import copy
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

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
        + "".join(f"let e = accelana_entry(m, dir, {lana_string(n)});\n"
                  "print(to_cpu(read_tensor(e[0], e[1], e[2], e[3])));\n" for n in samples),
        "--memory-limit-mib", "2048")
    elapsed = time.perf_counter() - start
    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.splitlines()
    assert json.loads(lines[0]) == [128] * 48, lines[0]
    for name, line in zip(samples, lines[1:]):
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


tensors = {
    "model.norm.weight": tensor("weights-00002.bin", bf16s([1.0, -2.0, 0.5, 4.0]), "bfloat16", [4]),
    "model.layers.0.input_layernorm.weight": tensor("weights-00001.bin", bf16s([0.25] * 4), "bfloat16", [4]),
    "model.layers.0.self_attn.q_proj.weight": tensor("weights-00001.bin", words(1, M * N // 8), "uint32", [M, N // 8]),
    "model.layers.0.self_attn.q_proj.scales": tensor("weights-00001.bin", bf16s([0.5] * M), "bfloat16", [M, 1]),
    "model.layers.0.self_attn.q_proj.biases": tensor("weights-00001.bin", bf16s([-1.0] * M), "bfloat16", [M, 1]),
}
for e in range(2):
    for k, part in enumerate(PARTS):
        name = f"model.layers.0.mlp.experts.{e}.{part}"
        if part.endswith("weight"):
            tensors[name] = tensor("weights-00002.bin", words(10 * e + k, M * N // 8), "uint32", [M, N // 8])
        else:
            tensors[name] = tensor("weights-00002.bin", bf16s([e + k / 8] * M), "bfloat16", [M, 1])


def write_model(directory, tensors):
    """Writes the files and returns the manifest, with each expert's nine tensors adjacent."""
    directory.mkdir(parents=True, exist_ok=True)
    blobs, entries, experts = {}, {}, {}
    for name, t in tensors.items():
        blob = blobs.setdefault(t["file"], bytearray(b"PAD"))  # odd start: offsets are not aligned
        code = "<I" if t["dtype"] == "uint32" else "<H"
        data = b"".join(struct.pack(code, v) for v in t["data"])
        entries[name] = {"file": t["file"], "offset": len(blob), "nbytes": len(data), "dtype": t["dtype"],
                         "shape": t["shape"]}
        blob.extend(data)
    for e in range(2):
        names = [f"model.layers.0.mlp.experts.{e}.{p}" for p in PARTS]
        first, last = entries[names[0]], entries[names[-1]]
        experts[f"0.{e}"] = {"file": first["file"], "offset": first["offset"],
                             "length": last["offset"] + last["nbytes"] - first["offset"], "tensors": names}
    files = {}
    for file, blob in blobs.items():
        (directory / file).write_bytes(blob)
        files[file] = {"bytes": len(blob), "sha256": "unchecked"}
    return {"format": "accelana-weights", "format_version": 1, "converter_version": 1,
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
assert lines[1] == f"[{MODEL / 'weights-00002.bin'}, bf16, [{M}, 1], {last['offset']}]", lines[1]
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

# Untrusted entries are refused before any read uses them.
expert_name = "model.layers.0.mlp.experts.0.up_proj.scales"


def changed(edit):
    manifest = copy.deepcopy(MANIFEST)
    edit(manifest)
    return manifest


def swap_order(m):
    names = m["experts"]["0.1"]["tensors"]
    names[0], names[1] = names[1], names[0]


REFUSALS = [
    (lambda m: m.update(format="other"), "not accelana-weights"),
    (lambda m: m.update(format_version=2), "unsupported format_version"),
    (lambda m: m.update(model_type="gpt_oss"), "unsupported model_type"),
    (lambda m: m.update(bits=8), "unsupported bits"),
    (lambda m: m.update(group_size=32), "unsupported group_size"),
    (lambda m: m["tensors"][expert_name].update(file="../weights-00002.bin"), "bad file"),
    (lambda m: m["tensors"][expert_name].update(file="sub/weights-00002.bin"), "bad file"),
    (lambda m: m["tensors"][expert_name].update(file=".."), "bad file"),
    (lambda m: m["tensors"][expert_name].update(file="weights-00009.bin"), "unlisted file"),
    (lambda m: m["tensors"][expert_name].update(dtype="int8"), "unsupported dtype"),
    (lambda m: m["tensors"][expert_name].update(nbytes=6), "nbytes does not match"),
    (lambda m: m["tensors"][expert_name].update(offset=-2), "negative offset"),
    (lambda m: m["files"]["weights-00002.bin"].update(bytes=100), "bytes outside the file"),
    (lambda m: m["tensors"].pop(expert_name), "missing tensor"),
    (swap_order, "expert tensor order"),
    (lambda m: m["experts"]["0.0"].update(length=10), "outside its expert"),
    (lambda m: m["experts"]["0.0"].update(file="weights-00001.bin"), "outside its expert"),
]
for i, (edit, message) in enumerate(REFUSALS):
    directory = WORK / f"bad{i}"
    directory.mkdir()
    for file in MANIFEST["files"]:
        (directory / file).write_bytes((MODEL / file).read_bytes())
    (directory / "manifest.json").write_text(json.dumps(changed(edit)))
    result = run(f"let dir = {lana_string(directory)};\nlet m = accelana_manifest(dir);\n"
                 "print(array_length(accelana_experts(m, dir, 0)));\n")
    assert result.returncode != 0 and message in result.stderr, (message, result.stdout, result.stderr[-500:])
print("ACCELANA_MANIFEST_PASS")
