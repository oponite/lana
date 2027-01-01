# Gate 4 matched baselines

Run the same data, seeds, task instances, checkpoints, and test manifests for:

- dense model;
- conventional sparse/MoE model;
- retrieval plus dense model;
- modular learned model where available;
- continual-learning baseline for revision tasks.

Use quality-, compute-, memory-, and data-matched reports. A resource claim is
valid only when quality is within one percentage point and direct resident
learned-state bytes, p95 latency, and VM instructions are each within ten
percent. GHOST must then show the preregistered task benefit. Stored capacity
alone is not a superiority result.

Baseline configurations are selected from validation data before the held-out
test is opened. The final report includes quality/resource Pareto frontiers and
states when no matched cell exists.
