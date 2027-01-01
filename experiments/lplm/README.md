# LPLM versus a single-block Transformer

This local experiment compares a Lana model that uses explicit event graphs with a small Transformer trained from scratch. Both predict the next sentence in a fixed, synthetic grammar.

LPLM reached **74.2%** exact accuracy on held-out role combinations. The Transformer reached **67.4%**. A simple word-count-and-copy baseline also reached **74.2%**, so this result does not show that graphs improve prediction. LPLM trained faster but took longer per CPU prediction.

Read [results/REPORT.md](results/REPORT.md) for the measurements, methods, and limits. These results cover one machine, one data seed, and one training seed.

## Run the experiment

1. From the Lana repository root, create a Python 3.13 environment:

   ```sh
   python3.13 -m venv experiments/lplm/.venv
   ```

2. Install the pinned dependencies:

   ```sh
   experiments/lplm/.venv/bin/python -m pip install -r experiments/lplm/requirements.txt
   ```

3. Run the experiment:

   ```sh
   experiments/lplm/run.sh
   ```

The default Lana executable is `target/lana/bin/lana`. If it is missing, build it with the repository's build workflow. Set `LANA_BIN` to use another compatible Lana 4.x executable. The run records the executable's hash and version, platform, dependencies, and dirty source state.

The run trains on prefixes of 100, 1,000, and 10,000 examples. For each prefix, it trains the Transformer for up to 20 epochs and keeps the checkpoint with the highest exact validation accuracy. CPU training uses four threads. Timings use 15 repetitions. Change these budgets with `--epochs N --repeats N`; at least five repetitions are required.

MPS or CUDA inference and graph kernels run when available. Without a GPU, the CPU experiment still works. Unsupported hybrid GPU role selection warns, falls back to CPU, and records the reason.

To run only the correctness tests:

```sh
cd experiments/lplm
.venv/bin/python -m unittest discover -s tests -v
```

## What runs where

| Work | Implementation |
| --- | --- |
| Parse text; build, match, and bind graphs; apply the receipt rule | `lana/*.lana`, through the Rust VM |
| Update counts, calculate probabilities, predict, and generate text | Lana |
| Generate data, enforce the shared output format, evaluate, time, and plot | Python |
| Train and run one Transformer block with three output heads | PyTorch |
| Select active-event role edges for hybrid inference; run batched reachability | CPU/MPS/CUDA PyTorch tensor operations in `gpu/relational.py` |
| Worker protocol and file transport | Existing Lana Python/Rust integration |

Both models use the same 10,000 raw-text training examples and no pretrained components. They predict `(continuation class, agent ID, theme ID)`, including null participants. The lexical baseline counts outcomes and copies participants from known grammar positions. It tests whether graphs are needed. Oracle results use supplied graphs and are reported separately.

## Supported language

The parser accepts period-separated GIVE, SHOW, TAKE, SLEEP, and RAIN clauses from the fixed vocabulary in `contract.py`. It supports multiple events, shared entities, events with zero to three arguments, and one optional adjective. Unsupported input is reported explicitly.

Each object noun denotes one object identity. The grammar cannot distinguish two separate books.

The declared rule `GIVE(a,b,x) → RECEIVED(b,x)` records the semantic edges supporting the conclusion. A predicted future event is not treated as a proven fact.

The implementation uses ordinary arrays and maps for categorical probabilities. It does not change Lana `STATE`, syntax, bytecode, or VM semantics. Experimental dependencies stay in `.venv`; production files and dependencies are unchanged by the experiment.

## Evidence and limits

`data/manifest.json` records seeds, split hashes, and vocabulary. Generated JSONL files and model checkpoints support inspection and replay.

Raw inputs are unique across splits. The compositional test reserves whole predicate–participant combinations that never appear in training. Full input templates also differ across splits. Basic clause grammar and output rules remain shared, so this tests new role combinations within a known grammar.

`results/` holds test outcomes, JSON measurements, charts, and the report. Warm end-to-end timings cover the full raw-text path. Kernel and oracle timings have separate scopes. Memory figures are sampled process-tree RSS with caches; they do not measure isolated model memory or exact device-wide peak memory.

There is no energy estimate or CUDA hardware result on the measured MPS machine. Reachability and attention perform different operations, so their kernel timings do not establish equivalent language ability.

Running the experiment regenerates `results/REPORT.md` from `report.py` and overwrites edits to that report.
