"""read_tensor (D044): raw little-endian tensor bytes, against values written by Python, plus its
error contract. Uses only the standard library.
"""
import json
import pathlib
import struct
import subprocess
import sys
import tempfile

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-read-tensor-"))


def run(source, *flags):
    path = WORK / "program.lana"
    path.write_text(source)
    return subprocess.run([CLI, "run", str(path), *flags], capture_output=True, text=True, timeout=120)


# A 7-byte header, then f32, f16 and u32 data, so every read starts at an unaligned offset.
f32 = [1.5, -2.25, 1e-40, 3.4e38, -0.0, 7.0]  # 1e-40 is an f32 subnormal
f16 = [0.5, -65504.0, 6e-8, 1.0]  # 6e-8 rounds to an f16 subnormal
u32 = [0, 1, 0x88888888, 0xFFFFFFFF]
bf16 = [0x3FC0, 0xC000, 0x3C00]  # 1.5, -2, 2^-7 (D052)
blob = (b"HEADER!" + struct.pack("<6f", *f32) + struct.pack("<4e", *f16) + struct.pack("<4I", *u32)
        + struct.pack("<3H", *bf16))
data = WORK / "weights.bin"
data.write_bytes(blob)
P = str(data)
O32, O16, OU, OB = 7, 7 + 24, 7 + 24 + 8, 7 + 24 + 8 + 16

result = run(
    f'print(read_tensor("{P}", "f32", [2, 3], {O32}));\n'
    f'print(read_tensor("{P}", "f16", [4], {O16}));\n'
    f'print(read_tensor("{P}", "u32", [2, 2], {OU}));\n'
    f'print(dtype(read_tensor("{P}", "f16", [4], {O16})));\n'
    f'print(read_tensor("{P}", "u32", [], {OU + 8}));\n'
    f'print(shape(read_tensor("{P}", "f32", [0, 5], {len(blob)})));\n'
    # A read result is an ordinary tensor: it can go to the GPU path and back.
    f'print(sum(read_tensor("{P}", "f32", [2], {O32})));\n'
    f'print(read_tensor("{P}", "bf16", [3], {OB}));\n'
    f'print(dtype(read_tensor("{P}", "bf16", [3], {OB})));\n'
)
assert result.returncode == 0, result.stderr
lines = result.stdout.strip().splitlines()
f32_rounded = [struct.unpack("<f", struct.pack("<f", v))[0] for v in f32]
f16_rounded = [struct.unpack("<e", struct.pack("<e", v))[0] for v in f16]


def close(printed, expected):
    """Twelve printed significant digits identify each stored f32 or f16 value."""
    return len(printed) == len(expected) and all(abs(a - b) <= abs(b) * 1e-11 for a, b in zip(printed, expected))


got = json.loads(lines[0])
assert close(got[0] + got[1], f32_rounded), (got, f32_rounded)
assert close(json.loads(lines[1]), f16_rounded), (lines[1], f16_rounded)
assert json.loads(lines[2]) == [[0, 1], [0x88888888, 0xFFFFFFFF]], lines[2]
assert lines[3:7] == ["f16", "2290649224", "[0, 5]", "-0.75"], lines[3:]
assert json.loads(lines[7]) == [1.5, -2, 0.0078125] and lines[8] == "bf16", lines[7:]

# Error contract: types first, then shape and offset, then the file.
FAILURES = [
    (f'read_tensor(5, "f32", [1], 0)', "LANA_ERR_TYPE"),
    (f'read_tensor("{P}", 5, [1], 0)', "LANA_ERR_TYPE"),
    (f'read_tensor("{P}", "f64", [1], 0)', "LANA_ERR_TYPE"),
    (f'read_tensor("{P}", "complex", [1], 0)', "LANA_ERR_TYPE"),
    (f'read_tensor("{P}", "f32", "x", 0)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{P}", "f32", [-1], 0)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{P}", "f32", [1.5], 0)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{P}", "f32", ["1"], 0)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{P}", "f32", [1], -1)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{P}", "f32", [1], 0.5)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{P}", "f32", [1], "0")', "LANA_ERR_INVALID_PARAMETERS"),
    # One byte short, and an offset past the end.
    (f'read_tensor("{P}", "u32", [4], {len(blob) - 15})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{P}", "u32", [1], {len(blob) + 1})', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{P}", "f32", [4294967296, 4294967296], 0)', "LANA_ERR_INVALID_PARAMETERS"),
    (f'read_tensor("{WORK / "missing.bin"}", "f32", [1], 0)', "LANA_ERR_IO"),
    (f'read_tensor("{WORK}", "f32", [1], 0)', "LANA_ERR"),
]
for expression, error in FAILURES:
    result = run(f"print({expression});\n")
    assert result.returncode != 0 and error in result.stderr, (expression, result.stderr[-300:])
result = run(f'print(read_tensor("{P}", "f32", [1]));\n')
assert result.returncode != 0 and "read_tensor" in result.stderr, result.stderr[-300:]

# The tensor counts against the memory limit: 2 MiB of data under a 1 MiB limit.
big = WORK / "big.bin"
big.write_bytes(bytes(2 * 1024 * 1024))
result = run(f'print(shape(read_tensor("{big}", "f32", [524288], 0)));\n', "--memory-limit-mib", "1")
assert result.returncode != 0 and "LANA_ERR_OOM" in result.stderr, result.stderr[-300:]
result = run(f'print(shape(read_tensor("{big}", "f32", [524288], 0)));\n')
assert result.returncode == 0 and result.stdout.strip() == "[524288]", result.stderr[-300:]
print("READ_TENSOR_PASS")
