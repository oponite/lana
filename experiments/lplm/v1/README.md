# LPLM v1 experimental library

A CPU-first implementation of the supplied predicate–argument architecture.
The semantic library, acceptance policy, inference, revision, language handling,
and categorical learning run in Lana. Python compiles the entry point and uses
the existing `BridgeRunner` transport to schedule isolated CPU processes.
There are no new dependencies, Lana built-ins, syntax, opcodes, or VM changes.
The earlier `../lana/` benchmark remains a separate experiment; only its token
splitter is reused.

## Run

From the repository root:

```sh
python3 tools/build.py build
python3 experiments/lplm/v1/runner.py experiments/lplm/v1/demo.json
python3 -m unittest discover -s experiments/lplm/v1/tests -v
```

Set `LANA_BIN` to select another compatible built Lana CLI. Compilation uses
the compiler's default resource limits. Each scenario has a 120-second process
timeout, a 256 MiB VM heap cap, and 50,000,000 VM instructions. These limits are
resource controls, not a claim about total process RSS.

The runner accepts a JSON object with an `actions` array. It also accepts an
array of independent scenario objects; `--workers 2` runs two CPU processes
concurrently and returns results in input order. Scenarios do not share mutable
knowledge. A failed scenario returns the bridge error envelope and makes the
command exit nonzero; it publishes no partial scenario result.

`demo.json` demonstrates parsing, successful-transfer inference, learning,
generation, a dispute, resolution, and an isolated counterfactual. Its final
prediction gives READ probability 2/3 and RECEIVE probability 1/3 under the
declared training examples. These frequencies are illustrative, not calibrated
claims about people.

## Files and boundaries

| File | Responsibility |
| --- | --- |
| `core.lana` | Typed ID namespaces, immutable proposition records, role binding/composition, canonical keys, structural indexes |
| `reason.lana` | Assertions, rule registration, demand-driven reasoning, evidence inspection, contexts, revision, bounded cache |
| `language.lana` | Controlled grammar and deterministic realization with explicit knowledge status |
| `learning.lana` | Empirical conditional distributions over finite successor structures |
| `main.lana` | JSON action adapter; each request starts with a fresh knowledge state |
| `runner.py` | Existing CLI/bridge integration and independent CPU scenario scheduling |
| `tests/test_v1.py` | Positive and failure acceptance tests at the CLI/process boundary |

Lana authority remains `docs/papers/semantics.md`, then `SPEC.md`, `BYTECODE.md`,
and `VM.md`; syntax changes additionally require `SYNTAX.md`. Library policy
does not change these authorities. LPLM's acceptance mode is distinct from the
Lana `Information` form of its records. No `STATE` probability is used as belief
confidence, and semantic justification records are separate from Lana's
computational provenance DAG.

## Representation contract

Entities, predicates, events, propositions, assertions, rules, and contexts
have separate, zero-based numeric ID namespaces. Repeating an entity label
creates a distinct entity. Repeating a predicate name resolves the registered
definition. Each `event` call creates a distinct occurrence. A derived property
can refer to the event that supports it without creating another occurrence.

Arguments are arrays of `[role, tagged_argument]` pairs. Roles are nonempty
strings and have no fixed vocabulary or arity. Tagged arguments are
`{"kind":"entity","id":0}` or `{"kind":"value","value":true}`. Values
are JSON scalars, with string, number, Boolean, and null distinguished.
Variables exist only in rule patterns: `{"kind":"variable","name":"x"}`.

A proposition's canonical key includes its predicate, sorted role/argument
pairs, event ID or null, explicit time string, and context ID. Role order is
irrelevant; identity, polarity-independent content, event, time, and context
remain significant. Time matching is exact; there is no temporal-interval or
coreference solver. An empty time string means the caller's declared discourse
scope. Callers must resolve overlapping temporal scopes before asserting a
conflict. Canonical records copy their arguments so later caller mutation cannot
change their identity.

`bind` rejects an already-bound role. `compose` combines argument bindings,
preserves entity IDs, accepts identical overlapping bindings, and rejects
incompatible overlaps. It does not merge contexts or events. `query` is a
structural inventory, including propositions whose assertions were withdrawn.
Use `query_relationship` for current acceptance and support status.

## Acceptance, uncertainty, and evidence

An assertion names a proposition, Boolean polarity, source, evidence label, and
explicit-uncertainty flag. The policy is **unopposed definite support**:

- Valid active definite assertions can support acceptance within their context.
- Accepted rule premises can support deterministic conclusions.
- Positive and negative definite support for the same proposition produces
  `disputed`, with neither polarity accepted for use as a premise.
- Explicitly uncertain assertions are retained as candidates. They never
  provide definite support or automatically receive a numerical probability.
  Candidates alone produce `uncertain`; they do not defeat definite support.
- Missing support means `unknown`, never an accepted negative fact.

Accepted factual propositions use Mode A. Other statuses and hypothetical
contexts use Mode B; deterministic rules still operate inside a hypothetical.
Context, acceptance status, support, polarity, and prediction probabilities
remain separate fields.

The library accepts caller-supplied evidence labels; it does not verify the
external truth of an observation. `withdraw` retains the assertion and records
its withdrawal. `resolve_dispute` requires an explicit nonempty selection of
compatible active definite assertions plus a source and evidence label; other
assertions remain recorded but inactive. This policy does not suppress opposing
logical derivations or frozen inherited support. Such conflicts can remain
disputed until their actual supports change.

## Inference and truth maintenance

A rule has a nonempty body of signed patterns and a signed head, plus a name
and version. Variables unify by typed identity across all premises. Every head
variable must occur in the body; rules cannot create fresh entities or events.
Body patterns match at least their named roles, without requiring identical
arity. All premises must share one event identity and exact time; the head
inherits that event, time, and query context. Cross-event rules require a later
explicit rule-language extension.

Predicate dependency cycles are rejected when registering rules. Dependency
depth is capped at 64. Explicit negative premises require accepted negative
facts; failure to prove a positive premise is not negation. Structural paths
alone never authorize conclusions.

Queries evaluate only the requested predicate's dependency slice. Each inferred
support names the rule ID/version and all required premise propositions,
polarities, and alternative justifications. Support changes invalidate cached
results for that predicate and dependent predicates in the affected context.
Independent valid supports survive. Withdrawn derivations remain available as
structural records, but no longer appear as accepted query results.

Propositions and assertions are indexed by context/predicate; rules are indexed
by head predicate. The deterministic FIFO cache holds at most 32 predicate-query
entries. Invalidation is conservative at predicate granularity, not individual
argument binding granularity. Results within an entry are bounded by the VM
heap/instruction limits. Explicit reasoning budgets additionally charge
dependency visits, supporting assertions, and candidate joins; exhaustion is an
error, not a negative answer. A cached answer can require less work than a cold
query. Exact replay means the same ordered operations, policies, and versions
produce the same semantic results; transport timings are excluded.

## Hypothetical contexts

`open_hypothetical` freezes the parent's currently accepted independent supports
and registered rules. Derived conclusions are rederived against those supports;
they are not independent snapshot facts. Future factual revisions do not alter
the frozen branch. New assertions and rules outside the branch cannot silently
enter it. Context nesting is limited to eight levels.

`assume` explicitly overrides inherited support for that proposition inside the
branch and records the assumption. Removing the last overriding assumption
restores inherited support. Ordinary assertions inside the branch do not
override inherited support; they can dispute it. Two incompatible active local
assumptions also remain disputed. Derived proofs retain their assumptions and
context. Closing a branch prevents further execution or mutation there; stored
records remain inspectable through the returned knowledge object. There is no
implicit promotion from a branch to factual knowledge.

## Learning and language

The baseline estimates a categorical maximum-likelihood distribution over a
finite set of supplied successor structures. A successor is a one-proposition
semantic template, including its predicate, arguments, context, and polarity.
Future event identity and temporal scope remain unbound (`null`); a prediction
does not reuse a historical event's identity. The condition key is the caller's
ordered graph history, including acceptance status and polarity, plus an
explicit conditioning string. Training requires accepted factual inputs; no
uncertain, disputed, or hypothetical input is admitted. Training is an explicit
supervised operation; sequence order is supplied by the caller.

Counts divided by their conditional total define probabilities. There is no
smoothing, fabricated prior, neural embedding, or independence assumption.
An unseen history/condition returns `unknown`. The model learns exact identity
combinations; it does not generalize to unseen referents or grammar. Predictions
never add assertions, entities, events, or accepted propositions.

### Corrections and automatic recounting

Each `learn_next` call retains a distinct, zero-based example ID, its copied
history, target, condition, original polarities, and supporting proof snapshots.
The snapshots link to assertion IDs or rule/premise justifications; the knowledge
state retains the corresponding evidence labels. Repeated calls are separate
examples, even when they have identical history and target. The numeric return
remains the cumulative number of registered examples, so a newly learned
example's ID is that return minus one. Models and example IDs belong to their
knowledge state; replay the scenario to reproduce them.

`correct_example` explicitly withdraws one example when `replacement` is null.
Otherwise, `replacement` supplies a complete `history`, `target`, and `condition`.
The replacement must have accepted factual support. It receives a new example
ID and links back through `supersedes`; the original remains recorded but
inactive, with the correction's source, evidence, and replacement ID. The
operation returns `{example: original_id, replacement: new_id_or_null}`.
It does not modify factual assertions. Use `withdraw` or `resolve_dispute` to
revise factual evidence; later text alone does not replace earlier evidence.

Before predicting, the learner automatically recounts if knowledge has changed
or an example was added or corrected. It uses only active examples whose history
and target remain accepted with their original polarities. Missing, uncertain,
disputed, or hypothetical support cannot contribute. A polarity change does not
silently relabel an example. Independent valid support preserves its eligibility;
restoring support can make an active example eligible again. An explicitly
withdrawn or replaced example stays inactive.

Recounting builds and validates replacement counts before publishing them. It
charges each example and its support evaluation against a shared 100,000-unit
reasoning budget; the existing VM limits bound the remaining work. Exhaustion
is an error, with no stale prediction or partial scenario response. With no
revision or example changes, predictions reuse the counts. `observations` in a
prediction counts eligible examples for that history/condition; model `rows`,
`observations`, and `revision` are a cache refreshed at prediction time. The
internal model schema is `lplm_categorical_v2`; old aggregate-only model objects
cannot reconstruct individual examples and are not migrated.

For example, append these actions to `demo.json`'s actions to withdraw one of
its two READ training examples and predict again without manual retraining:

```json
[
  {"op": "correct_example", "model": 0, "example": 0, "replacement": null,
   "source": "audit", "evidence": "duplicate example removed"},
  {"op": "predict_next", "model": 0, "history": [0], "condition": "next"}
]
```

READ changes from 2/3 to 1/2, and RECEIVE from 1/3 to 1/2. Removing an example
does not establish a different outcome. Full recounting favors correctness for
this bounded prototype; large-scale recount latency remains unmeasured.

The language front end accepts one period-terminated clause at a time:

```text
Alice gave Bob a book.
Alice may have given Bob a book.
Alice did not give Bob that book.
Bob read that book.
```

Names use explicit caller-provided entity bindings. `a book` introduces a new
entity and event. `that book` requires an explicit object ID; a negative giving
clause also requires the original event ID. Nouns are lowercase ASCII words.
Unsupported grammar returns `unsupported` without changing knowledge; unresolved
participants or invalid explicit references fail. Natural realization is
available for the supported complete GIVE/RECEIVE/READ structures; other schemas
use a role-preserving textual representation. Output marks disputes, uncertainty,
hypotheticals, and predictions. It makes no uniqueness claim about shared labels;
the response includes proposition/context IDs and evidence.

## JSON adapter operations

See `demo.json` for complete requests. Fields are required unless stated.

| `op` | Fields |
| --- | --- |
| `entity` / `predicate` / `event` | `label` / `name` / `predicate` |
| `bind` | `arguments`, `role`, `argument` |
| `compose` | `left`, `right` |
| `proposition` | `predicate`, `arguments`, `event` (nullable), `time`, `context` |
| `assert` | `proposition`, `polarity`, `source`, `evidence`, `uncertain` |
| `rule` | `name`, `version`, `body`, `head` (patterns have predicate/arguments/polarity) |
| `query` | `predicate`, `arguments` (constant role filters), `context` |
| `infer` | `predicate`, `context`, `limit` |
| `query_relationship` | `predicate`, `arguments`, `context`, `limit` |
| `inspect_evidence` / `generate` | `proposition`, `limit` |
| `open_hypothetical` / `close_hypothetical` | `parent`, `limit` / `context` |
| `assume` | `proposition`, `polarity`, `source`, `evidence` |
| `withdraw` | `assertion`, `source`, `evidence` |
| `resolve_dispute` | `proposition`, `keep` (assertion IDs), `source`, `evidence` |
| `parse` | `text`, `referents`, `context`, `time`, `source`, `evidence`, `event`, `theme` (last two nullable) |
| `model` | none |
| `learn_next` | `model`, `history` (proposition IDs), `target`, `condition` |
| `correct_example` | `model`, `example` (zero-based), `replacement` (null or object with `history`, `target`, `condition`), `source`, `evidence` |
| `predict_next` | `model`, `history`, `condition` |
| `stats` | none |

## Qualification limits

This completes the bounded CPU implementation sequence, including a controlled
end-to-end language path and an empirical relational learner. It does not
establish unrestricted language understanding, predictive quality, large-scale
performance, or universal semantic correctness. CPU concurrency is across
independent scenarios, not parallel mutation of one knowledge graph. GPU kernels
and hardware-aware GPU scheduling remain optional and unimplemented; there is
no device fallback or CPU/GPU equivalence claim. No Transformer comparison is
required or rerun for this library.
