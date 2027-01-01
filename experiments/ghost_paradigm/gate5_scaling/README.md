# Gate 5 positive knowledge scaling

Accumulate the same related curriculum at 0, 10, 25, 50, and 100 skills. At
each checkpoint, evaluate the same fixed held-out probe pool using fresh
serialized adaptation copies.

Compare related memory, size-matched unrelated memory, no prior memory, dense,
MoE, retrieval, and fresh learners. All arms receive the same curriculum
examples and checkpoints. Probe tasks never enter the curriculum.

Record zero-shot, 10-shot, 25-shot, and 50-shot quality, examples to target,
training time, active parameters, latency, and resident learned-state bytes.
Use paired related-versus-unrelated savings and its preregistered confidence
interval. If extra memory improves both related and unrelated arms equally, the
knowledge-organization claim does not pass.
