"""A KV cache composed in Lana source (D042): an immutable cache grown by concat, with the
model-specific limits (f16 range of cached values, capacity) enforced by harness functions,
not by the built-ins. Incremental decoding must reproduce whole-sequence attention bit for bit.
"""
import json
import pathlib
import subprocess
import sys
import tempfile
from gpu import BACKEND, GPU

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-kv-cache-"))
METAL = GPU
STEPS, HEADS, KV_HEADS, D = 6, 32, 4, 128

# Harness functions: Qwen's policy lives here, in source, outside the backend.
HARNESS = """fn kv_check(cache, rows, capacity) {
    if (shape(cache)[0] + shape(rows)[0] > capacity) { return "limit"; }
    if (max(rows) > 65504) { return "overflow"; }
    if (min(rows) < -65504) { return "overflow"; }
    return "ok";
}
fn kv_append(cache, rows, capacity) {
    let status = kv_check(cache, rows, capacity);
    assert(status == "ok", status);
    return concat(cache, cast(rows, "f16"), 0);
}
"""


def run(source):
    path = WORK / "program.lana"
    path.write_text(source)
    return subprocess.run([CLI, "run", str(path)], capture_output=True, text=True, timeout=300)


def program(device):
    """Decode STEPS tokens one at a time into a growing cache, then run the whole sequence once."""
    to = (lambda e: f'to_device({e}, "gpu", token)') if device == BACKEND else (lambda e: e)
    return HARNESS + (
        'let token = grant(capability("gpu"), "use");\n'
        f'let d = result_value(json_parse(read_text("{WORK / "kv.json"}")));\n'
        f'let empty = {to(f"reshape(tensor([], dtype: \"f32\"), [0, {KV_HEADS}, {D}])")};\n'
        'let keys = empty;\nlet values = empty;\n'
        # Empty cache rows are f32 above; the first append casts the new rows to f16 and joins them.
        'keys = cast(keys, "f16");\nvalues = cast(values, "f16");\n'
        "let step = 0;\n"
        f"while (step < {STEPS}) {{\n"
        f'    keys = kv_append(keys, {to("tensor([d[\"k\"][step]], dtype: \"f32\")")}, {STEPS});\n'
        f'    values = kv_append(values, {to("tensor([d[\"v\"][step]], dtype: \"f32\")")}, {STEPS});\n'
        f'    let q = {to("tensor([d[\"q\"][step]], dtype: \"f32\")")};\n'
        f'    print(to_cpu(attention(q, keys, values, {to("tensor([step], dtype: \"f32\")")})));\n'
        "    step = step + 1;\n"
        "}\n"
        # The whole sequence in one call, from the same f16-rounded keys and values.
        f'let all_k = cast({to("tensor(d[\"k\"], dtype: \"f32\")")}, "f16");\n'
        f'let all_v = cast({to("tensor(d[\"v\"], dtype: \"f32\")")}, "f16");\n'
        f'print(to_cpu(attention({to("tensor(d[\"q\"], dtype: \"f32\")")}, all_k, all_v, '
        f'{to("tensor(d[\"p\"], dtype: \"f32\")")})));\n'
        # Capacity: a full cache rejects one more row and is left unchanged.
        f'print(kv_check(keys, {to("tensor([d[\"k\"][0]], dtype: \"f32\")")}, {STEPS}));\n'
        "print(shape(keys));\n"
        # Reset: a fresh cache replays the first two steps exactly.
        f'let again = kv_append(cast(empty, "f16"), {to("tensor([d[\"k\"][0], d[\"k\"][1]], dtype: \"f32\")")}, {STEPS});\n'
        f'let again_v = kv_append(cast(empty, "f16"), {to("tensor([d[\"v\"][0], d[\"v\"][1]], dtype: \"f32\")")}, {STEPS});\n'
        f'print(to_cpu(attention({to("tensor([d[\"q\"][1]], dtype: \"f32\")")}, again, again_v, '
        f'{to("tensor([1], dtype: \"f32\")")})));\n'
        # Overflow: a value outside the f16 range is rejected before the cast, never stored as infinity.
        f'print(kv_check(keys, {to("tensor([d[\"k\"][0]], dtype: \"f32\") * 70000")}, 100));\n'
    )


try:
    import numpy as np
except ImportError:
    np = None
rows = (lambda shape, salt: [[[((t * 131 + h * 17 + e + salt) % 97) / 24.0 - 2.0 for e in range(D)]
                              for h in range(shape)] for t in range(STEPS)])
data = {"q": rows(HEADS, 1), "k": rows(KV_HEADS, 2), "v": rows(KV_HEADS, 3), "p": list(range(STEPS))}
(WORK / "kv.json").write_text(json.dumps(data))
for device in ["cpu", BACKEND] if METAL else ["cpu"]:
    result = run(program(device))
    assert result.returncode == 0, (device, result.stderr)
    lines = result.stdout.strip().splitlines()
    assert len(lines) == STEPS + 5, (device, lines[-5:])
    incremental = [json.loads(line)[0] for line in lines[:STEPS]]
    whole = json.loads(lines[STEPS])
    # Bit for bit: the printed twelve digits identify each f32 exactly.
    assert incremental == whole, f"{device}: incremental decoding differs from the whole sequence"
    assert lines[STEPS + 1] == "limit" and lines[STEPS + 2] == f"[{STEPS}, {KV_HEADS}, {D}]", (device, lines[STEPS + 1:STEPS + 3])
    assert json.loads(lines[STEPS + 3])[0] == whole[1], f"{device}: a reset cache does not replay step 1"
    assert lines[STEPS + 4] == "overflow", (device, lines[STEPS + 4])
    if np is not None:
        # The whole-sequence rows against numpy f64 attention on the same f16-rounded keys and values.
        q = np.array(data["q"]); k = np.array(data["k"]).astype(np.float16).astype(np.float64)
        v = np.array(data["v"]).astype(np.float16).astype(np.float64)
        for t in range(STEPS):
            for h in range(HEADS):
                kk, vv = k[: t + 1, h // (HEADS // KV_HEADS)], v[: t + 1, h // (HEADS // KV_HEADS)]
                w = np.exp(kk @ q[t, h] / np.sqrt(D) - (kk @ q[t, h] / np.sqrt(D)).max())
                assert np.allclose(whole[t][h], (w / w.sum()) @ vv, rtol=1e-4, atol=1e-5), (device, t, h)
    print(f"kv cache {device}: {STEPS} incremental steps equal the whole sequence; limit, reset and overflow pass")

# A non-finite value cannot be range-checked: the reduction rejects it, so nothing is cached.
result = run(HARNESS + 'let inf = tensor([100000000000000000000000000000000000000], dtype: "f32") * 10;\n'
             f'print(kv_append(cast(reshape(tensor([], dtype: "f32"), [0, 1]), "f16"), reshape(inf, [1, 1]), 4));\n')
assert result.returncode != 0 and "LANA_ERR_INVALID_PARAMETERS" in result.stderr, result.stderr[-300:]
print("KV_CACHE_PASS")
