"""Storage-only u32 tensors (D039): supported operations, including exact gather and concat (D053),
and LANA_ERR_TYPE rejections."""
import pathlib
import subprocess
import sys
import tempfile
from gpu import BACKEND, GPU

CLI = sys.argv[1]

SUPPORTED = """let w = tensor([[0, 4294967295], [2004318071, 7]], dtype: "u32");
print(w);
print(dtype(w));
print(shape(w));
print(ndim(w));
print(device(w));
print(w[1, 0]);
print(w[0:1, 1]);
print(reshape(w, [4]));
print(gather(w, tensor([1, -2, 1]), 0));
print(concat(w, w[0:1, 0:2], 0));
"""
SUPPORTED_EXPECTED = [
    "[[0, 4294967295], [2004318071, 7]]",
    "u32",
    "[2, 2]",
    "2",
    "cpu",
    "2004318071",
    "[4294967295]",
    "[0, 4294967295, 2004318071, 7]",
    "[[2004318071, 7], [0, 4294967295], [2004318071, 7]]",
    "[[0, 4294967295], [2004318071, 7], [0, 4294967295]]",
]
if GPU:
    SUPPORTED += """let token = grant(capability("gpu"), "use");
let g = to_device(w, "gpu", token);
print(device(g));
print(g[1, 0]);
print(to_cpu(reshape(g, [1, 4])));
print(to_cpu(gather(g, to_device(tensor([1, -2, 1], dtype: "f32"), "gpu", token), 0)));
print(to_cpu(concat(g, g[1:2, 0:2], 0)));
print(to_cpu(reshape(g[1], [1, 2])));
"""
    SUPPORTED_EXPECTED += [BACKEND, "2004318071", "[[0, 4294967295, 2004318071, 7]]",
                           "[[2004318071, 7], [0, 4294967295], [2004318071, 7]]",
                           "[[0, 4294967295], [2004318071, 7], [2004318071, 7]]",
                           "[[2004318071, 7]]"]

U = 'tensor([[1]], dtype: "u32")'
FAILURES = [
    ('tensor([1.5], dtype: "u32")', "LANA_ERR_INVALID_PARAMETERS"),
    ('tensor([-1], dtype: "u32")', "LANA_ERR_INVALID_PARAMETERS"),
    ('tensor([4294967296], dtype: "u32")', "LANA_ERR_INVALID_PARAMETERS"),
    (f"{U} + 1", "LANA_ERR_TYPE"),
    (f"{U} * {U}", "LANA_ERR_TYPE"),
    (f"{{prediction: {U}, uncertainty: {U}}} + {{prediction: {U}, uncertainty: {U}}}", "LANA_ERR_TYPE"),
    (f"sum({U})", "LANA_ERR_TYPE"),
    (f"exp({U})", "LANA_ERR_TYPE"),
    (f"transpose({U})", "LANA_ERR_TYPE"),
    (f"matmul({U}, {U})", "LANA_ERR_TYPE"),
    (f"gather(tensor([[1]]), {U}, 0)", "LANA_ERR_TYPE"),
    (f'cast({U}, "f64")', "LANA_ERR_TYPE"),
    ('cast(tensor([1]), "u32")', "LANA_ERR_TYPE"),
    ('zeros([2], "u32")', "LANA_ERR_TYPE"),
    ('matmul(tensor([[1]]), tensor([[1]]), out_dtype: "u32")', "LANA_ERR_TYPE"),
    (f"povm([{U}])", "LANA_ERR_TYPE"),
    (f'concat({U}, tensor([[1]], dtype: "f32"), 0)', "LANA_ERR_TYPE"),
]


def run(source):
    with tempfile.TemporaryDirectory(prefix="lana-u32-") as directory:
        path = pathlib.Path(directory) / "u32.lana"
        path.write_text(source)
        return subprocess.run([CLI, "run", str(path)], capture_output=True, text=True, timeout=60)


result = run(SUPPORTED)
assert result.returncode == 0, result.stderr
assert result.stdout.splitlines() == SUPPORTED_EXPECTED, result.stdout
for expression, error in FAILURES:
    result = run(f"print({expression});\n")
    assert result.returncode != 0 and error in result.stderr, (expression, result.stderr)
# A self-containing array must not hang the u32 check.
result = run("let a = [];\narray_push(a, a);\nprint(povm(a));\n")
assert result.returncode != 0, result.stdout
print("TENSOR_U32_PASS")
