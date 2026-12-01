"""gptq_matmul on one real checkpoint tensor: layer 0 self_attn.k_proj of the pinned GPTQ-Int4 checkpoint.

Not part of tests/cases.json: it downloads about 528 KB by HTTP range reads.
Usage: gptq_checkpoint_sample.py CLI HEADER_JSON CACHE_DIR
HEADER_JSON is the checkpoint's raw safetensors JSON header (9,080,000 bytes); the
tensor ranges are fetched into CACHE_DIR once and reused.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from gpu import BACKEND, GPU

CLI, HEADER, CACHE = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
URL = (
    "https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/resolve/"
    "9b534e4318b7ebc3c961a839f13eb18b1833f441/model.safetensors"
)
NAME = "model.layers.0.self_attn.k_proj"
N, M = 2048, 512
EXPECTED = {
    "qweight": ("I32", [N // 8, M]),
    "qzeros": ("I32", [N // 128, M // 8]),
    "scales": ("F16", [N // 128, M]),
    "g_idx": ("I32", [N]),
}

raw_header = HEADER.read_bytes()
assert len(raw_header) == 9_080_000, len(raw_header)
header = json.loads(raw_header)
base = 8 + len(raw_header)
CACHE.mkdir(parents=True, exist_ok=True)
tensors = {}
for part, (dtype, shape) in EXPECTED.items():
    entry = header[f"{NAME}.{part}"]
    assert entry["dtype"] == dtype and entry["shape"] == shape, (part, entry)
    start, end = entry["data_offsets"]
    path = CACHE / f"{NAME}.{part}.bin"
    if not path.exists() or path.stat().st_size != end - start:
        data = subprocess.run(
            ["curl", "-sfL", "-r", f"{base + start}-{base + end - 1}", URL], capture_output=True, check=True
        ).stdout
        assert len(data) == end - start, (part, len(data))
        path.write_bytes(data)
    tensors[part] = np.frombuffer(path.read_bytes(), dtype={"I32": "<u4", "F16": "<f2"}[dtype]).reshape(shape)

# The batch-2 loader rules, which gptq_matmul relies on.
assert np.array_equal(tensors["g_idx"], np.arange(N) // 128), "g_idx is not i // 128"
assert np.all(tensors["qzeros"] == 0x77777777), "qzeros is not the symmetric zero"
assert np.all(np.isfinite(tensors["scales"])), "non-finite scale"
qweight, scales = tensors["qweight"], tensors["scales"]

# Independent decode with the stored zero: W = scale * (q - (z + 1)), z = 7.
shifts = (4 * np.arange(8, dtype=np.uint32))[None, :, None]
nibbles = ((qweight[:, None, :] >> shifts) & 15).reshape(N, M).astype(np.float64)
weights = (nibbles - 8) * np.repeat(scales.astype(np.float64), 128, axis=0)

T = 3
x = np.random.default_rng(2048).normal(0, 1, (T, N)).astype(np.float32)
with tempfile.TemporaryDirectory(prefix="lana-gptq-sample-") as directory:
    work = pathlib.Path(directory)
    (work / "data.json").write_text(
        json.dumps({"x": x.tolist(), "q": qweight.tolist(), "s": scales.astype(np.float64).tolist()})
    )
    metal = GPU
    program = (
        f'let d = result_value(json_parse(read_text("{work / "data.json"}")));\n'
        'let x = tensor(d["x"], dtype: "f32");\n'
        'let q = tensor(d["q"], dtype: "u32");\n'
        'let s = tensor(d["s"], dtype: "f16");\n'
        "print(gptq_matmul(x, q, s));\n"
    )
    if metal:
        program += (
            'let token = grant(capability("gpu"), "use");\n'
            'print(to_cpu(gptq_matmul(to_device(x, "gpu", token), to_device(q, "gpu", token), '
            'to_device(s, "gpu", token))));\n'
        )
    (work / "sample.lana").write_text(program)
    result = subprocess.run([CLI, "run", str(work / "sample.lana")], capture_output=True, text=True, timeout=600)
assert result.returncode == 0, result.stderr
outputs = [np.array(json.loads(line), dtype=np.float64) for line in result.stdout.splitlines()]

x64 = x.astype(np.float64)
reference = x64 @ weights
terms = np.abs(x64) @ np.abs(weights)
U = 2.0**-24
bounds = [("cpu", U * np.abs(reference) + 2.0**-50 * terms + 2.0**-149)]
if metal:
    bounds.append((BACKEND, (N + 1) * U * terms + 2 * float(np.finfo(np.float32).tiny)))
for (name, bound), actual in zip(bounds, outputs):
    assert actual.shape == reference.shape, (name, actual.shape)
    ratio = np.abs(actual - reference) / bound
    assert ratio.max() <= 1, (name, ratio.max())
    print(f"{name}: worst error {ratio.max():.2e} of the bound over {actual.size} outputs")
print("GPTQ_CHECKPOINT_SAMPLE_PASS")
