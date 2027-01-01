# Relational necessity experiment

From the repository root:

```sh
bash experiments/lplm/run_relational_necessity.sh
```

Uses the existing `experiments/lplm/.venv`, dependencies in `../requirements.txt`,
and the compatible Lana executable selected by `LANA_BIN` (default
`target/lana/bin/lana`). Runs 11 automated tests, five independent CPU seeds,
25 training jobs, held-out evaluations, benchmarks, and report/chart generation.
Default Transformer budget is 20 epochs, selected on validation accuracy;
`--epochs N --repeats N` records explicit budget changes. No GPU optimization.

Correctness only, from `experiments/lplm`:

```sh
.venv/bin/python -m unittest discover -s relational_necessity -p 'test_*.py' -v
```

Files:

- `data.py`: balanced matched pairs, disjoint context templates, participant
  combination holdouts, typed multi-hop chains, rejected surface probes.
- `model.lana`: experiment-only dispatch reusing the original Lana parser,
  trainer, binding and matching; role-label corruption; bounded typed queries.
- `models.py`: original worker and Transformer adapters; unordered Naive Bayes;
  learned verb-conditioned positional copy baseline.
- `evaluate.py`: complete-event, role, matched-pair, NLL and seed-paired scoring.
- `run.py`: fresh-process jobs, retained datasets/checkpoints, measurements.
- `report.py`: source-backed report, five figures and paired intervals.
- `test_relational.py`: dataset, ablation, binding, query and replay tests.

Outputs are isolated in `../results/relational_necessity/`. The previous
experiment, source files, datasets and report are preserved. Re-execution replaces
only this new experiment's generated artifacts. The runner records source and
binary hashes; `manifest.json` records full partition hashes. `runs/` retains
per-seed training histories, model checkpoints and raw timing samples.

The primary prediction is the complete `(predicate, agent, theme)` event.
Deterministic typed event-path queries are a separately labelled diagnostic;
queries do not imply future reading or ownership. The unchanged LPLM continuation
predictor selects the last event and does not use multi-hop query conclusions.
The report distinguishes supported active grammar, unsupported alternative
surfaces, parser-free oracle diagnostics, and depth extrapolation.
