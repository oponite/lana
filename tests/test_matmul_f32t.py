"""matmul(x, transpose(w)) with an f32 weight on Metal (D056): one SIMD group per output, as for an
f16 weight, instead of sgemm's tiles. Checked against numpy f64 within the f32 summation bound, for
an inner width that is a multiple of 4 and one that is not, and with each row independent of how
many rows the call holds (D046). macOS only; numpy is a test-only reference dependency.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

if sys.platform != "darwin":
    print("MATMUL_F32T_SKIP: Metal only")
    sys.exit(0)
try:
    import numpy as np
except ImportError:
    print("MATMUL_F32T_SKIP: numpy reference requires numpy")
    sys.exit(0)

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-f32t-"))
U = 2.0**-24
rng = np.random.default_rng(56)

for k, n in [(2048, 128), (37, 9)]:
    x = rng.normal(0, 1, (3, k)).astype(np.float32)
    w = (rng.normal(0, 1, (n, k)) * 10.0 ** rng.uniform(-3, 1, (n, k))).astype(np.float32)
    (WORK / "data.json").write_text(json.dumps({"x": x.tolist(), "w": w.tolist()}))
    source = (
        'let token = grant(capability("gpu"), "use");\n'
        f'let d = result_value(json_parse(read_text({json.dumps(str(WORK / "data.json"))})));\n'
        'let x = to_device(tensor(d["x"], dtype: "f32"), "metal", token);\n'
        'let w = to_device(tensor(d["w"], dtype: "f32"), "metal", token);\n'
        "print(to_cpu(matmul(x, transpose(w))));\n"
        'print(to_cpu(matmul(to_device(tensor([d["x"][1]], dtype: "f32"), "metal", token), transpose(w))));\n'
    )
    path = WORK / "program.lana"
    path.write_text(source)
    result = subprocess.run([CLI, "run", str(path)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.splitlines()
    got = np.array(json.loads(lines[0]), dtype=np.float64)
    one = np.array(json.loads(lines[1]), dtype=np.float64)
    x64, w64 = x.astype(np.float64), w.astype(np.float64)
    ref = x64 @ w64.T
    bound = (k + 1) * U * (np.abs(x64) @ np.abs(w64).T) + 2 * float(np.finfo(np.float32).tiny)
    ratio = (np.abs(got - ref) / bound).max()
    assert ratio <= 1, (k, n, ratio)
    assert np.array_equal(one[0], got[1]), (k, n, "row depends on the row count")
    print(f"matmul f32t k={k} n={n}: worst error {ratio:.2e} of the bound")
print("MATMUL_F32T_PASS")
