# LPLM architecture

LPLM v1 stores meaning as explicit records. It uses supplied rules to draw
conclusions, tracks the evidence behind them, and counts examples to predict
what might happen next.

Its architecture is **a symbolic reasoning engine plus a frequency-based
learner**. It has no neural embeddings, attention layers, backpropagation, or
learned grammar.

This document covers [v1/](v1/). The earlier
[Transformer comparison](README.md) and
[relational necessity experiment](relational_necessity/README.md) are separate.
Their results and GPU paths do not describe v1.

## Main parts

| Part | What it does | File |
| --- | --- | --- |
| Language interface | Reads supported sentence patterns and turns records back into text | [language.lana](v1/language.lana) |
| Knowledge store | Stores entities, events, relationships, and their IDs | [core.lana](v1/core.lana) |
| Reasoning engine | Applies rules, tracks evidence, handles corrections, and runs hypothetical branches | [reason.lana](v1/reason.lana) |
| Learner | Counts supported examples and predicts the next relationship | [learning.lana](v1/learning.lana) |
| JSON interface | Runs actions against one scenario's knowledge | [main.lana](v1/main.lana) |
| Python runner | Compiles the Lana program and runs independent CPU scenarios | [runner.py](v1/runner.py) |

```text
Supported text → language interface ─┐
                                    ↓
Structured JSON ─────────────→ knowledge store
                                    ↕
                             reasoning engine
                                    ↓
                           supported knowledge
                              /           \
                         answers       examples
                            |             ↓
                            |           learner
                            |             ↓
                            |         predictions
                              \           /
                               text / JSON
```

The parts share one scenario's state. A caller can enter structured knowledge
directly, ask questions without training, or train without parsing text.
Predictions never become accepted facts automatically.

## How meaning is stored

For example, the parser can turn this sentence into a record:

```text
Alice gave Bob a book.

relationship: GIVE
roles: agent=Alice_ID, recipient=Bob_ID, theme=book_ID
event: giving_event_ID
time: caller_supplied_scope
context: factual_context_ID
```

The relationship name is called a predicate. A complete record is called a
proposition. Its identity includes the predicate, role bindings, event, exact
time, and context. Role order does not matter. Shared IDs connect records;
matching names alone do not establish identity.

The store uses arrays and maps. Evidence and positive or negative support are
kept separately from the proposition itself. Keeping a record does not mean
LPLM currently accepts it.

The text parser supports a small handwritten grammar. Callers identify the
people and objects being discussed. It does not resolve arbitrary references
or overlapping time periods.

## How conclusions are accepted and corrected

Each assertion records its proposition, positive or negative support, source,
evidence label, and whether it is uncertain. LPLM accepts these labels from the
caller; it does not check whether the outside observation is true.

| Support | Status |
| --- | --- |
| Definite support for one side, with no definite opposition | Accepted on that side |
| Definite support for both sides | Disputed; neither side can support another conclusion |
| Only uncertain support | Uncertain |
| No support | Unknown |

Rules are supplied explicitly. A declared successful-transfer rule can derive
that Bob received the book from the giving event. LPLM records the rule and
premises behind the conclusion. It does not learn that rule from the sentence.

Rules cannot invent new entities or events. Their premises must share the same
event and exact time. Circular rule dependencies are rejected; dependency depth
is limited to 64. A missing positive fact does not establish a negative fact.

Withdrawing evidence or explicitly resolving a dispute updates affected answers
and clears their cached results. Other valid support can keep a conclusion
accepted. Historical records remain available. Later conflicting text does not
silently replace earlier evidence.

Queries examine only the rules needed for the requested predicate. The cache
holds at most 32 predicate-query entries. Reasoning has explicit work budgets;
running out produces an error rather than a misleading answer.

## How hypothetical branches work

A branch freezes its parent's accepted independent support and rules. It
recomputes derived conclusions inside the branch. An explicit assumption can
override inherited support there; an ordinary assertion can dispute it.

Later changes outside the branch do not change its snapshot. Branch conclusions
do not become factual knowledge automatically. Branches can nest eight levels.

## What the learner learns

The caller supplies examples: an ordered history of accepted facts, a target
proposition, and a condition string. The learner stores each example and its
support, then counts outcomes for that exact history and condition:

```text
Probability of an outcome
    = eligible examples with that outcome / all eligible matching examples
```

History matching includes proposition identity, acceptance status, and positive
or negative support. A prediction describes one possible next proposition;
its future event and time are left unspecified.

Corrections deactivate or replace individual examples. Before predicting after
a change, the learner recounts using only active examples whose history and
target still have accepted support on their original sides. It validates the
new counts before using them.

Unseen histories return `unknown`. There is no smoothing or invented prior.
The learner does not generalize to unseen entities or grammar. Prediction
probabilities describe observed frequencies, not confidence that a fact is true.

## Where it runs

Python compiles `v1/main.lana` and sends JSON through the existing `BridgeRunner`.
Representation, reasoning, language handling, and learning run in Lana on the
Rust VM, using the CPU.

Each scenario starts with fresh knowledge. Its actions share that knowledge.
Parallel workers run separate scenarios in separate processes.

Each scenario has a 120-second process timeout, a 256 MiB VM heap cap, and
50,000,000 VM instructions. The heap cap does not limit total process memory.
A failed scenario returns an error without a partial scenario result.
GPU execution is not implemented for v1.

LPLM is an experimental library. It does not change Lana's language or VM.
Lana's authority order remains [semantics](../../docs/papers/semantics.md),
[SPEC](../../docs/spec/SPEC.md), [BYTECODE](../../docs/spec/BYTECODE.md), then
[VM](../../docs/spec/VM.md). LPLM's acceptance statuses and evidence records are
separate from Lana's information forms and computational provenance.

## Limits and checks

This implementation supports explicit knowledge, bounded reasoning, evidence
corrections, isolated hypotheticals, and exact-history learning. General language
understanding, real-world prediction quality, and large-scale performance are
not established. A trainable mechanism for broad language generalization remains
unspecified.

See the [v1 README](v1/README.md) for operation contracts,
[demo](v1/demo.json) for a complete scenario, and
[tests](v1/tests/test_v1.py) for executable checks. Run from the repository root:

```sh
python3 tools/build.py build
python3 experiments/lplm/v1/runner.py experiments/lplm/v1/demo.json
python3 -m unittest discover -s experiments/lplm/v1/tests -v
```

These commands were not rerun for this documentation change. Earlier benchmark
results do not qualify the v1 library.
