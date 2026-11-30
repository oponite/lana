"""topk (D043) against an independent Python selection, plus its error contract.

Values are multiples of 1/4, so they are exact in f32 and print exactly, and many rows tie.
"""
import json
import pathlib
import random
import subprocess
import sys
import tempfile
from gpu import BACKEND, GPU

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-topk-"))
METAL = GPU


def run(source):
    path = WORK / "program.lana"
    path.write_text(source)
    return subprocess.run([CLI, "run", str(path)], capture_output=True, text=True, timeout=300)


def reference(rows, k):
    """Value descending, lower position first on ties."""
    picked = [sorted(range(len(row)), key=lambda i: (-row[i], i))[:k] for row in rows]
    return [[row[i] for i in p] for row, p in zip(rows, picked)], [[float(i) for i in p] for p in picked]


# Error contract: a wrong dtype or a non-number k is LANA_ERR_TYPE; other invalid input is
# LANA_ERR_INVALID_PARAMETERS.
X = 'tensor([[1, 2, 3], [4, 5, 6]], dtype: "f32")'
FAILURES = [
    ('topk(tensor([[1, 2, 3]]), 1)', "LANA_ERR_TYPE"),
    ('topk(tensor([[1, 2, 3]], dtype: "f16"), 1)', "LANA_ERR_TYPE"),
    ('topk(tensor([[1, 2, 3]], dtype: "u32"), 1)', "LANA_ERR_TYPE"),
    (f'topk({X}, "2")', "LANA_ERR_TYPE"),
    (f'topk({X}, 4)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'topk({X}, -1)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'topk({X}, 1.5)', "LANA_ERR_INVALID_PARAMETERS"),
    ('topk(reshape(tensor([1], dtype: "f32"), []), 0)', "LANA_ERR_INVALID_PARAMETERS"),
]
for expression, error in FAILURES:
    result = run(f"print({expression});\n")
    assert result.returncode != 0 and error in result.stderr, (expression, result.stderr[-300:])

# A NaN anywhere, even in a row whose top-k would not include it, rejects the call.
# inf - inf is NaN; f32 arithmetic publishes it, as on the host.
nan = run('let inf = tensor([100000000000000000000000000000000000000], dtype: "f32") * 10;\n'
          'let x = reshape(concat(tensor([9, 1, 2], dtype: "f32"), inf - inf, 0), [2, 2]);\n'
          'print(x[0, 0]);\nprint(topk(x, 1));\n')
assert nan.returncode != 0 and nan.stdout.strip() == "9" and "LANA_ERR_INVALID_PARAMETERS" in nan.stderr, (
    nan.stdout, nan.stderr[-300:])
if METAL:
    nan = run('let inf = tensor([100000000000000000000000000000000000000], dtype: "f32") * 10;\n'
              'let x = reshape(concat(tensor([9, 1, 2], dtype: "f32"), inf - inf, 0), [2, 2]);\n'
              'print(topk(to_device(x, "gpu", grant(capability("gpu"), "use")), 1));\n')
    assert nan.returncode != 0 and "LANA_ERR_INVALID_PARAMETERS" in nan.stderr, nan.stderr[-300:]

# +0 and -0 are equal, so the lower position comes first whatever its sign.
signed = run('let x = tensor([0, 0, 1], dtype: "f32") * tensor([-1, 1, 1], dtype: "f32");\n'
             'print(topk(x, 3)[1]);\n'
             + ('print(to_cpu(topk(to_device(x, "gpu", grant(capability("gpu"), "use")), 3)[1]));\n' if METAL else ""))
assert signed.returncode == 0 and set(signed.stdout.split("\n")[:-1]) == {"[2, 0, 1]"}, (signed.stdout, signed.stderr)

rng = random.Random(43)
cases = [
    ("router", [[rng.randint(-40, 40) / 4 for _ in range(128)] for _ in range(5)], 8),
    ("all equal", [[1.5] * 16, [-2.0] * 16], 5),
    ("k zero", [[1.0, 2.0]], 0),
    ("k full", [[rng.randint(-3, 3) / 4 for _ in range(9)] for _ in range(3)], 9),
]
for name, rows, k in cases:
    (WORK / "topk.json").write_text(json.dumps(rows))
    program = (
        f'let x = tensor(result_value(json_parse(read_text("{WORK / "topk.json"}"))), dtype: "f32");\n'
        f"let r = topk(x, {k});\nprint(r[0]);\nprint(r[1]);\nprint(dtype(r[1]));\nprint(device(r[0]));\n"
    )
    if METAL:
        program += (
            'let token = grant(capability("gpu"), "use");\n'
            f'let g = topk(to_device(x, "gpu", token), {k});\n'
            "print(to_cpu(g[0]));\nprint(to_cpu(g[1]));\nprint(device(g[0]));\nprint(device(g[1]));\n"
        )
    result = run(program)
    assert result.returncode == 0, (name, result.stderr)
    lines = result.stdout.strip().splitlines()
    values, indices = reference(rows, k)
    assert json.loads(lines[0]) == values and json.loads(lines[1]) == indices, (name, lines[:2])
    assert lines[2:4] == ["f32", "cpu"], (name, lines[2:4])
    if METAL:
        assert lines[4:6] == lines[0:2], f"{name}: Metal differs from the CPU"
        assert lines[6:8] == [BACKEND, BACKEND], (name, lines[6:8])
    print(f"topk {name}: matches the reference")

# Higher rank: the last axis is selected in every leading position.
result = run('let x = reshape(tensor([3, 1, 2, 2, 9, 0, 5, 5, 4, 7, 7, 8], dtype: "f32"), [2, 2, 3]);\n'
             'print(shape(topk(x, 2)[0]));\nprint(topk(x, 2)[1]);\n')
assert result.stdout.strip().splitlines() == ["[2, 2, 2]", "[[[0, 2], [1, 0]], [[0, 1], [2, 0]]]"], result.stdout

if METAL:
    # D040: revoking gpu stops topk on a Metal tensor.
    result = run('let token = grant(capability("gpu"), "use");\n'
                 'let x = to_device(tensor([[1, 2, 3]], dtype: "f32"), "gpu", token);\n'
                 'revoke(token);\nprint(topk(x, 1));\n')
    assert result.returncode != 0 and "LANA_ERR_CAPABILITY" in result.stderr, result.stderr[-300:]
print("TOPK_PASS")
