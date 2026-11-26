"""tensor_cache and cache_get (D047) from Lana source: cached experts multiply exactly like the stacked
form, an expert removed from the cache while queued work still reads it gives the right result,
the cache totals count it, and the error contract. Uses only the standard library.
"""
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-tensor-cache-"))


def run(source, *flags):
    path = WORK / "program.lana"
    path.write_text(source)
    return subprocess.run([CLI, "run", str(path), *flags], capture_output=True, text=True, timeout=120)


def error(source):
    result = run(source)
    assert result.returncode != 0, result.stdout
    return re.search(r"LANA_ERR_[A-Z_]+", result.stderr).group(0)


# Four experts of a [256 -> 8] GPTQ projection, stacked as the Qwen checkpoint is: every expert's
# qweight u32 [32, 8], then every expert's scales f16 [2, 8].
E, ROWS, M, GROUPS = 4, 32, 8, 2
QBYTES, SBYTES = ROWS * M * 4, GROUPS * M * 2
words = [(i * 2654435761 + 12345) % (1 << 32) for i in range(E * ROWS * M)]
scales = [[0.25, 0.5, 1.0, 2.0][i % 4] for i in range(E * GROUPS * M)]
blob = struct.pack(f"<{len(words)}I", *words) + struct.pack(f"<{len(scales)}e", *scales)
weights = WORK / "experts.bin"
weights.write_bytes(blob)
P = json.dumps(str(weights))
S0 = E * QBYTES  # where the scales start


def program(dev):
    def fetch(expert):
        return (f'cache_get(c, w, "u32", [{ROWS}, {M}], {expert * QBYTES})',
                f'cache_get(c, w, "f16", [{GROUPS}, {M}], {S0 + expert * SBYTES})')
    q0, s0 = fetch(0)
    q1, s1 = fetch(1)
    return (
        'let token = grant(capability("gpu"), "use");\n'
        f'let dev = "{dev}";\n'
        f"let w = {P};\n"
        "fn place(x, dev, token) {\n"
        '    if (dev == "metal") { return to_device(x, "metal", token); }\n'
        "    return x;\n"
        "}\n"
        # Exact inputs: small integers, so every product and sum is exact on every device.
        "let values = [];\n"
        "let i = 0;\n"
        "while (i < 256) { array_push(values, i - 128); i = i + 1; }\n"
        'let x = place(reshape(tensor(values, dtype: "f32"), [1, 256]), dev, token);\n'
        'let slot = place(tensor([[0]], dtype: "f32"), dev, token);\n'
        f'let qs = place(read_tensor(w, "u32", [{E}, {ROWS}, {M}], 0), dev, token);\n'
        f'let ss = place(read_tensor(w, "f16", [{E}, {GROUPS}, {M}], {S0}), dev, token);\n'
        # Room for exactly one expert.
        f"let c = tensor_cache({QBYTES + SBYTES}, dev, token);\n"
        f"let q = {q0};\n"
        f"let s = {s0};\n"
        "let y0 = gptq_matmul(x, [q], [s], slot);\n"
        # Expert 1 removes expert 0 before y0 is read; only the queued work still holds it.
        f"q = {q1};\n"
        f"s = {s1};\n"
        "let y1 = gptq_matmul(x, [q], [s], slot);\n"
        "print(to_cpu(y0));\n"
        'print(to_cpu(gptq_matmul(x, qs, ss, place(tensor([[0]], dtype: "f32"), dev, token))));\n'
        "print(to_cpu(y1));\n"
        'print(to_cpu(gptq_matmul(x, qs, ss, place(tensor([[1]], dtype: "f32"), dev, token))));\n'
        f"let again = {q1};\n"
        "print(device(again));\n"
    )


devices = ["cpu"] + (["metal"] if sys.platform == "darwin" else [])
for dev in devices:
    result = run(program(dev), "--stats")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == lines[1], f"{dev}: cached expert 0 differs from the stacked form"
    assert lines[2] == lines[3], f"{dev}: cached expert 1 differs from the stacked form"
    assert lines[0] != lines[2], "the two experts should differ"
    assert lines[4] == dev, lines[4]
    cache = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))["cache"]
    # Four misses, two removals (expert 0's tensors), one hit (expert 1's qweight).
    assert cache == {"hits": 1, "misses": 4, "bytes_loaded": 2 * (QBYTES + SBYTES), "evictions": 2}, cache
    print(f"{dev}: removed expert used by queued work matches; cache {cache}")

# D048: one array-form call fetches both experts' four tensors; the misses are read together.
for dev in devices:
    source = (
        'let token = grant(capability("gpu"), "use");\n'
        f'let dev = "{dev}";\n'
        f"let w = {P};\n"
        "fn place(x, dev, token) {\n"
        '    if (dev == "metal") { return to_device(x, "metal", token); }\n'
        "    return x;\n"
        "}\n"
        "let values = [];\n"
        "let i = 0;\n"
        "while (i < 256) { array_push(values, i - 128); i = i + 1; }\n"
        'let x = place(reshape(tensor(values, dtype: "f32"), [1, 256]), dev, token);\n'
        f'let qs = place(read_tensor(w, "u32", [{E}, {ROWS}, {M}], 0), dev, token);\n'
        f'let ss = place(read_tensor(w, "f16", [{E}, {GROUPS}, {M}], {S0}), dev, token);\n'
        f"let c = tensor_cache({2 * (QBYTES + SBYTES)}, dev, token);\n"
        # Expert 1 twice: the second use is a hit inside the same call.
        'let xs = cache_get(c, w, ["u32", "f16", "u32", "f16", "u32"], '
        f'[[{ROWS}, {M}], [{GROUPS}, {M}], [{ROWS}, {M}], [{GROUPS}, {M}], [{ROWS}, {M}]], '
        f'[0, {S0}, {QBYTES}, {S0 + SBYTES}, {QBYTES}]);\n'
        "print(array_length(xs));\n"
        "let e = 0;\n"
        "while (e < 2) {\n"
        '    let slot = place(tensor([[e]], dtype: "f32"), dev, token);\n'
        "    print(to_cpu(gptq_matmul(x, [xs[2 * e]], [xs[2 * e + 1]], "
        'place(tensor([[0]], dtype: "f32"), dev, token))));\n'
        "    print(to_cpu(gptq_matmul(x, qs, ss, slot)));\n"
        "    e = e + 1;\n"
        "}\n"
        "print(device(xs[4]));\n"
    )
    result = run(source, "--stats")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "5", lines[0]
    assert lines[1] == lines[2], f"{dev}: array-form expert 0 differs from the stacked form"
    assert lines[3] == lines[4], f"{dev}: array-form expert 1 differs from the stacked form"
    assert lines[5] == dev, lines[5]
    cache = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))["cache"]
    assert cache == {"hits": 1, "misses": 4, "bytes_loaded": 2 * (QBYTES + SBYTES), "evictions": 0}, cache
    print(f"{dev}: array form matches the stacked form; cache {cache}")

# The error contract.
head = f'let token = grant(capability("gpu"), "use");\nlet c = tensor_cache(64, "cpu", token);\nlet w = {P};\n'
cases = [
    ('cache_get(c, w, "u32", [32], 0)', "LANA_ERR_OOM"),  # larger than the whole budget
    ('cache_get(3, w, "u32", [4], 0)', "LANA_ERR_TYPE"),
    ('cache_get(c, 3, "u32", [4], 0)', "LANA_ERR_TYPE"),
    ('cache_get(c, w, "f64", [4], 0)', "LANA_ERR_TYPE"),
    ('cache_get(c, w, "u32", 4, 0)', "LANA_ERR_INVALID_PARAMETERS"),
    ('cache_get(c, w, "u32", [4], -4)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'cache_get(c, w, "u32", [4], {len(blob) - 8})', "LANA_ERR_INVALID_PARAMETERS"),  # past the end
    (f'cache_get(c, {json.dumps(str(WORK / "missing.bin"))}, "u32", [4], 0)', "LANA_ERR_IO"),
    ('cache_get(c, w, ["u32"], [[4], [4]], [0, 16])', "LANA_ERR_INVALID_PARAMETERS"),  # lengths differ
    ('cache_get(c, w, [], [], [])', "LANA_ERR_INVALID_PARAMETERS"),
    ('cache_get(c, w, "u32", [[4]], [0])', "LANA_ERR_INVALID_PARAMETERS"),  # dtype not an array
    ('cache_get(c, w, ["u32"], [4], [0])', "LANA_ERR_INVALID_PARAMETERS"),  # shape not a shape
    ('cache_get(c, w, ["f64"], [[4]], [0])', "LANA_ERR_TYPE"),
    ('cache_get(c, w, ["u32", "u32"], [[4], [32]], [0, 16])', "LANA_ERR_OOM"),  # second over budget
    ('tensor_cache(0, "cpu", token)', "LANA_ERR_INVALID_PARAMETERS"),
    ('tensor_cache(1.5, "cpu", token)', "LANA_ERR_INVALID_PARAMETERS"),
    ('tensor_cache(64, "tpu", token)', "LANA_ERR_INVALID_PARAMETERS"),
    ('tensor_cache("64", "cpu", token)', "LANA_ERR_TYPE"),
]
for call, code in cases:
    got = error(head + f"let x = {call};\n")
    assert got == code, f"{call}: {got}, expected {code}"
    print(f"{call} -> {got}")
if sys.platform == "darwin":
    # After revocation a hit is allowed and a miss is refused.
    source = (
        'let token = grant(capability("gpu"), "use");\n'
        'let c = tensor_cache(64, "metal", token);\n'
        f"let w = {P};\n"
        'let a = cache_get(c, w, "u32", [4], 0);\n'
        "revoke(token);\n"
        'let hit = cache_get(c, w, "u32", [4], 0);\n'
        "print(to_cpu(hit)[0]);\n"
        'let miss = cache_get(c, w, "u32", [4], 16);\n'
    )
    result = run(source)
    assert result.returncode != 0 and "LANA_ERR_CAPABILITY" in result.stderr, result.stderr
    assert result.stdout.strip() == str(words[0]), result.stdout
    print("revoked: hit allowed, miss -> LANA_ERR_CAPABILITY")
print("TENSOR_CACHE_PASS")
