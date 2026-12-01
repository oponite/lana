"""The Qwen3-MoE runner functions in tests/qwen/qwen3_moe.lana.

Small mode (tests/cases.json): qwen_config reads config.json and generation_config.json, and refuses
each setting the module does not implement. With `real`: qwen_open and qwen_run, called through
the Python bridge from a small program written here, on the Qwen3-30B-A3B-Instruct-2507 q4 model Accelana pulled to ~/.accelana (16 GB, opt-in).
"""
import copy
import json
import pathlib
import subprocess
import sys
import tempfile

CLI = sys.argv[1]
REAL = sys.argv[2:] == ["real"]
ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-qwen-runner-"))
MODULE = (ROOT / "tests/qwen/qwen3_moe.lana").read_text()
CONFIG = {
    "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_act": "silu",
    "head_dim": 128, "hidden_size": 2048, "num_attention_heads": 32, "num_key_value_heads": 4,
    "num_experts": 128, "num_experts_per_tok": 8, "num_hidden_layers": 48, "vocab_size": 151936,
    "max_position_embeddings": 262144, "rms_norm_eps": 1e-06, "rope_theta": 10000000,
    "norm_topk_prob": True, "tie_word_embeddings": False, "decoder_sparse_step": 1,
    "mlp_only_layers": [], "rope_scaling": None, "sliding_window": None, "use_sliding_window": False,
}
GENERATION = {"do_sample": True, "eos_token_id": [151645, 151643], "temperature": 0.7, "top_k": 20, "top_p": 0.8}


def config_of(config, generation):
    directory = pathlib.Path(tempfile.mkdtemp(dir=WORK))
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "generation_config.json").write_text(json.dumps(generation))
    (directory / "qwen3_moe.lana").write_text(MODULE)
    program = directory / "read.lana"
    program.write_text('import "./qwen3_moe.lana" as qwen;\n'
                       f'print(json_stringify(qwen.qwen_config({json.dumps(str(directory))})));\n')
    return subprocess.run([CLI, "run", str(program)], capture_output=True, text=True, timeout=60)


result = config_of(CONFIG, GENERATION)
assert result.returncode == 0, result.stderr
c = json.loads(result.stdout)
assert (c["heads"], c["kv_heads"], c["head_dim"], c["rope_base"], c["top_k"], c["layers"]) == (32, 4, 128, 10000000, 8, 48), c
assert c["stops"] == [151645, 151643] and c["sample_top_k"] == 20, c
assert abs(c["temperature"] - 0.7) < 1e-12 and abs(c["top_p"] - 0.8) < 1e-12, c

# One eos id, and greedy when do_sample is false.
result = config_of(CONFIG, {"do_sample": False, "eos_token_id": 7, "temperature": 0.7})
assert result.returncode == 0, result.stderr
c = json.loads(result.stdout)
assert c["stops"] == [7] and c["temperature"] == 0 and c["top_p"] == 1, c

for key, value, message in [
    ("model_type", "llama", "model_type must be qwen3_moe"),
    ("hidden_act", "gelu", "hidden_act must be silu"),
    ("rms_norm_eps", 1e-5, "rms_norm_eps must be 1e-6"),
    ("norm_topk_prob", False, "norm_topk_prob must be true"),
    ("tie_word_embeddings", True, "tied embeddings are not supported"),
    ("decoder_sparse_step", 2, "decoder_sparse_step must be 1"),
    ("mlp_only_layers", [3], "mlp_only_layers must be empty"),
    ("rope_scaling", {"type": "yarn", "factor": 4.0}, "rope_scaling is not supported"),
    ("use_sliding_window", True, "sliding windows are not supported"),
]:
    config = copy.deepcopy(CONFIG)
    config[key] = value
    result = config_of(config, GENERATION)
    assert result.returncode != 0 and message in result.stderr, (key, result.stderr)

if REAL:
    import time
    sys.path.insert(0, str(ROOT / "integrations/python/src"))
    from lana_integrations.bridge import BridgeRunner
    model = pathlib.Path.home() / ".accelana/models/Qwen/Qwen3-30B-A3B-Instruct-2507/q4"
    # "What is the capital of France? Answer in one word." in Qwen's chat template.
    prompt = [151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 21806, 304, 825, 3409, 13, 151645,
              198, 151644, 77091, 198]
    runner = BridgeRunner(CLI)
    program = WORK / "runner.lana"
    (WORK / "bridge.lana").write_text((ROOT / "integrations/lana/bridge.lana").read_text())
    (WORK / "qwen3_moe.lana").write_text(MODULE)
    program.write_text(
        'import "./bridge.lana" as bridge;\n'
        'import "./qwen3_moe.lana" as qwen;\n'
        "fn option(r, name, fallback) { if (map_has(r, name)) { return r[name]; } return fallback; }\n"
        "let r = bridge.read_request();\n"
        'let token = grant(capability("gpu"), "use");\n'
        'let model = qwen.qwen_open(r["model_dir"], "gpu", token, r["experts"]);\n'
        "let c = model[2];\n"
        'c["temperature"] = option(r, "temperature", c["temperature"]);\n'
        'let out = qwen.qwen_run(r["prompt"], r["max_new"], model[0], model[1], c, "gpu", token);\n'
        'let response = map_new(); response["tokens"] = out[0]; response["reason"] = out[1];\n'
        "bridge.write_response(response);\n")
    start = time.time()
    out = runner.run(program, {"model_dir": str(model), "prompt": prompt, "max_new": 8, "experts": 32,
                               "temperature": 0}, memory_limit_mib=8192, timeout_seconds=600)
    assert out["ok"] and out["result"] == {"tokens": [59604, 151645], "reason": "stop"}, out
    print(f"greedy: Paris in {time.time() - start:.1f} s")
    sampled = [runner.run(program, {"model_dir": str(model), "prompt": prompt, "max_new": 3, "experts": 32},
                          seed=5, memory_limit_mib=8192, timeout_seconds=600)["result"] for _ in range(2)]
    assert sampled[0] == sampled[1], sampled
    limited = runner.run(program, {"model_dir": str(model), "prompt": prompt[:-3], "max_new": 2, "experts": 32,
                                   "temperature": 0}, memory_limit_mib=8192, timeout_seconds=600)
    assert limited["result"]["reason"] == "length" and len(limited["result"]["tokens"]) == 2, limited
print("QWEN_RUNNER_PASS")
