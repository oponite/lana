"""Expert streaming (D047) on the pinned Qwen3-30B-A3B GPTQ-Int4 model on Metal. Machine-local: it
needs the converted copy (`python3 tests/qwen/checkpoint.py`), so it is not in tests/cases.json.

1. Streaming with caches of 8, 32 and 48 experts per layer gives the same tokens and bit-identical
   logits rows as the run with every weight resident.
2. Each streamed run fits a memory limit of the non-expert weights (about 1.7 GB) plus its cache
   plus 0.5 GiB; the largest of those limits refuses the resident model, and a limit below the
   non-expert weights refuses streaming too, with LANA_ERR_OOM.
4. Each run's cache totals equal a least-recently-used simulation of the same requests, built from
   the picks the run logged.

Usage: python3 tests/qwen/test_stream.py <lana-cli> [decode-tokens, default 8]
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from collections import OrderedDict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import checkpoint  # noqa: E402

CLI = sys.argv[1]
NEW = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-qwen-stream-"))
LAYERS = 48
PROMPT, _, _ = checkpoint.prompt_ids(["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"])
CONFIG = {"heads": 32, "kv_heads": 4, "head_dim": 128, "rope_base": 1000000,
          "capacity": len(PROMPT) + NEW + 1, "top_k": 8}
DIR = checkpoint.STACKED
FILES = {"layers": [[str(DIR / f"layer{l}.bin"), str(DIR / f"layer{l}.json")] for l in range(LAYERS)],
         "model": [str(DIR / "model.bin"), str(DIR / "model.json")]}
NAMES = ["gate.q", "gate.s", "up.q", "up.s", "down.q", "down.s"]
LOW_LIMIT, RESIDENT_LIMIT = 1024, 17408


def limit(experts):
    # MiB: 1.73 GB of non-expert weights, 48 layers of experts at 2,433,024 bytes each, 512 spare.
    return 1650 + 512 + -(-experts * 48 * 2433024 // (1 << 20))


def program(experts):
    source = (ROOT / "tests/qwen/qwen_layer.lana").read_text() + (ROOT / "tests/qwen/qwen_model.lana").read_text()
    return source + (
        'let token = grant(capability("gpu"), "use");\n'
        'let dev = "metal";\n'
        f"let files = result_value(json_parse({json.dumps(json.dumps(FILES))}));\n"
        "let layers = [];\n"
        "let l = 0;\n"
        'while (l < array_length(files["layers"])) { '
        f'array_push(layers, qwen_load_layer(files["layers"][l], dev, token, {experts})); l = l + 1; }}\n'
        'let m = qwen_load_layer(files["model"], dev, token, 0);\n'
        f"let c = result_value(json_parse({json.dumps(json.dumps(CONFIG))}));\n"
        f"let r = qwen_generate({json.dumps(PROMPT)}, {NEW}, [], layers, m, c, dev, token);\n"
        'print(format("TOKENS {}", json_stringify(r[0])));\n'
        "let i = 0;\n"
        "while (i < array_length(r[1])) { print(to_cpu(r[1][i])); i = i + 1; }\n"
        + ("" if experts == 0 else
           "l = 0;\n"
           "while (l < array_length(layers)) {\n"
           '    let log = layers[l]["stream"][5];\n'
           "    let j = 0;\n"
           '    while (j < array_length(log)) { print(format("PICKS {}", l)); print(log[j]); j = j + 1; }\n'
           "    l = l + 1;\n"
           "}\n")
    )


def run(experts, limit):
    path = WORK / f"stream{experts}.lana"
    path.write_text(program(experts))
    return subprocess.run([CLI, "run", str(path), "--memory-limit-mib", str(limit), "--stats"],
                          capture_output=True, text=True, timeout=7200)


def parse(result):
    assert result.returncode == 0, result.stderr[-1500:]
    lines = result.stdout.splitlines()
    tokens = json.loads(re.match(r"TOKENS (.*)", lines[0]).group(1))
    rows = lines[1:1 + NEW]
    picks = [[] for _ in range(LAYERS)]
    rest = lines[1 + NEW:]
    for at in range(0, len(rest), 2):
        layer = int(re.match(r"PICKS (\S+)", rest[at]).group(1))
        picks[layer].append([[int(v) for v in row] for row in json.loads(rest[at + 1])])
    stats = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))
    return tokens, rows, picks, stats


def simulate(picks, experts):
    """Totals for one least-recently-used cache per layer: qwen_experts fetches each call's distinct
    experts in row-major order, six tensors each, through a cache of `experts` experts' bytes."""
    sizes = {}
    for name, (dtype, shape, _) in json.loads((DIR / "layer0.json").read_text()).items():
        if name in NAMES:
            sizes[name] = shape[1] * shape[2] * (2 if dtype == "f16" else 4)
    budget = experts * sum(sizes.values())
    totals = {"hits": 0, "misses": 0, "bytes_loaded": 0, "evictions": 0}
    for calls in picks:
        cache, held = OrderedDict(), 0
        for call in calls:
            seen = []
            for expert in (e for row in call for e in row):
                if expert in seen:
                    continue
                seen.append(expert)
                for name in NAMES:
                    key = (expert, name)
                    if key in cache:
                        cache.move_to_end(key)
                        totals["hits"] += 1
                        continue
                    while held + sizes[name] > budget:
                        _, size = cache.popitem(last=False)
                        held -= size
                        totals["evictions"] += 1
                    cache[key] = sizes[name]
                    held += sizes[name]
                    totals["misses"] += 1
                    totals["bytes_loaded"] += sizes[name]
    return totals


resident = run(0, RESIDENT_LIMIT)
tokens, rows, _, _ = parse(resident)
print(f"resident: tokens {tokens}")
for experts in (8, 32, 48):
    s_tokens, s_rows, picks, stats = parse(run(experts, limit(experts)))
    assert s_tokens == tokens, f"{experts}: tokens {s_tokens} != {tokens}"
    for i, (a, b) in enumerate(zip(s_rows, rows)):
        assert a == b, f"{experts}: logits row {i} differs"
    assert len(s_rows) == len(rows) == NEW
    expected = simulate(picks, experts)
    assert stats["cache"] == expected, f"{experts}: cache {stats['cache']} != simulated {expected}"
    print(f"streamed {experts}/128 under {limit(experts)} MiB: same tokens, {NEW} identical logits rows, "
          f"cache {stats['cache']} = simulation")

refused = run(0, limit(48))
assert refused.returncode != 0 and "LANA_ERR_OOM" in refused.stderr, refused.stderr[-500:]
print(f"resident under {limit(48)} MiB: refused with LANA_ERR_OOM")
low = run(8, LOW_LIMIT)
assert low.returncode != 0 and "LANA_ERR_OOM" in low.stderr, low.stderr[-500:]
print(f"streamed 8/128 under {LOW_LIMIT} MiB: refused with LANA_ERR_OOM")
print("QWEN_STREAM_PASS")
