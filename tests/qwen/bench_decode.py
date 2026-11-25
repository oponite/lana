"""Decode and prefill speed of the pinned Qwen3-30B-A3B GPTQ-Int4 model on Metal, all weights
resident (batch 11, unit 7). Not part of tests/cases.json: it needs the converted 15.6 GB copy
(`python3 tests/qwen/checkpoint.py`). Machine-local evidence, not conformance.

Usage: python3 tests/qwen/bench_decode.py <lana-cli> [decode-tokens, default 32]

Two runs with --stats: one generates 1 token, the other 1 + N. Each warms up with one untimed
generation, then times a 1-token generation (prefill of the 5-token prompt plus one logits row)
and a (1 + N)-token one; decode time per token is their difference over N. The stats difference
over N gives dispatches and device waits per decode token.
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import checkpoint  # noqa: E402

CLI = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-qwen-bench-"))
LAYERS = 48
WORDS = ["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"]
PROMPT, _, _ = checkpoint.prompt_ids(WORDS)
CONFIG = {"heads": 32, "kv_heads": 4, "head_dim": 128, "rope_base": 1000000,
          "capacity": len(PROMPT) + N + 1, "top_k": 8}
DIR = checkpoint.STACKED
FILES = {"layers": [[str(DIR / f"layer{l}.bin"), str(DIR / f"layer{l}.json")] for l in range(LAYERS)],
         "model": [str(DIR / "model.bin"), str(DIR / "model.json")]}


def program(max_new):
    source = (ROOT / "tests/qwen/qwen_layer.lana").read_text() + (ROOT / "tests/qwen/qwen_model.lana").read_text()
    return source + (
        'let token = grant(capability("gpu"), "use");\n'
        'let dev = "metal";\n'
        f"let files = result_value(json_parse({json.dumps(json.dumps(FILES))}));\n"
        "fn qwen_load(entry, dev, token) {\n"
        "    let index = result_value(json_parse(read_text(entry[1])));\n"
        "    let w = map_new();\n"
        "    let names = map_keys(index);\n"
        "    let n = 0;\n"
        "    while (n < array_length(names)) {\n"
        "        let e = index[names[n]];\n"
        "        w[names[n]] = qwen_place(read_tensor(entry[0], e[0], e[1], e[2]), dev, token);\n"
        "        n = n + 1;\n"
        "    }\n"
        "    return w;\n"
        "}\n"
        "let layers = [];\n"
        "let l = 0;\n"
        'while (l < array_length(files["layers"])) { array_push(layers, qwen_load(files["layers"][l], dev, token)); '
        "l = l + 1; }\n"
        'let m = qwen_load(files["model"], dev, token);\n'
        f"let c = result_value(json_parse({json.dumps(json.dumps(CONFIG))}));\n"
        f"let prompt = {json.dumps(PROMPT)};\n"
        "qwen_generate(prompt, 1, [], layers, m, c, dev, token);\n"
        "let t0 = now();\n"
        "let one = qwen_generate(prompt, 1, [], layers, m, c, dev, token);\n"
        "let t1 = now();\n"
        f"let many = qwen_generate(prompt, {max_new}, [], layers, m, c, dev, token);\n"
        "let t2 = now();\n"
        'print(format("TIMES {} {}", t1 - t0, t2 - t1));\n'
        "print(many[0]);\n"
    )


def run(max_new):
    (WORK / "bench.lana").write_text(program(max_new))
    result = subprocess.run([CLI, "run", str(WORK / "bench.lana"), "--memory-limit-mib", "17408", "--stats"],
                            capture_output=True, text=True, timeout=7200)
    assert result.returncode == 0, result.stderr[-1500:]
    one, many = map(float, re.search(r"TIMES (\S+) (\S+)", result.stdout).groups())
    stats = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))["device"]
    return one, many, stats, result.stdout


_, _, base, _ = run(1)
one, many, stats, out = run(1 + N)
decode = (many - one) / N
per_token = {k: (stats[k] - base[k]) / N for k in ("dispatches", "waits", "reads")}
print(f"qwen bench: prompt {len(PROMPT)} tokens, {N} decode tokens, all weights resident")
print(f"qwen bench: 1-token generation {one:.3f} s (prompt {len(PROMPT) / one:.1f} tokens/s including one logits row)")
print(f"qwen bench: decode {decode * 1000:.1f} ms per token = {1 / decode:.2f} tokens/s")
print(f"qwen bench: per decode token {per_token}")
print(f"qwen bench: tokens {out.splitlines()[-1]}")
