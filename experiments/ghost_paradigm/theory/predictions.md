# Preregistered predictions

This file is part of benchmark version `ghost-paradigm-1`. It must be written
before final evaluation and is not changed after test data is opened.

P1. As total learned capacity grows, active and resident learned state grow
substantially more slowly while quality remains stable.

P2. Matched irrelevant learned units do not cause proportional loss of useful
accuracy or active computation.

P3. Related accumulated knowledge reduces examples required to learn a new
held-out task.

P4. Existing typed units solve withheld combinations through learned
composition without a dedicated end-to-end specialist.

P5. Revising one domain improves that domain while preserving unrelated domains
and historical versions.

P6. Adaptive inference spends less computation on easy inputs and escalates on
uncertain or difficult inputs without losing the quality of an always-expensive
policy.

Every prediction maps to the experiment named in `config.json` and to one or
more thresholds in `../results/thresholds.json`.
