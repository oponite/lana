# Governance

## Authority order

Resolve disagreements in this order:

1. `docs/authority/semantics.md` — mathematical meaning.
2. `docs/authority/SPEC.md` — source syntax and programmer-visible behavior.
3. `docs/authority/BYTECODE.md` — the LABC encoding.
4. `docs/authority/VM.md` — runtime architecture and resource behavior.

Do not invent semantics from an implementation detail. When intentionally
changing the language, change the highest applicable authority first.

## Decision model

Lana is maintained by a single maintainer (BDFL). The maintainer is the final
authority on all decisions.

Maintain language contracts directly in the highest applicable authority before
changing the implementation. Record an implemented design decision in
`DECISIONS.md` when its rationale or compatibility boundary would otherwise be
lost. The decision ledger does not override the authority documents.

## Compatibility promises

- The Rust loader accepts LABC v1-v6; published v1-v2 behavior retains frozen compatibility fixtures.
- Resource limits are 256 MiB and 50,000,000 instructions for programs, and
  512 MiB and 50,000,000 instructions for the compiler (D035).
- `UNKNOWN` is preserved; no operation substitutes a default relationship,
  probability, or policy outcome.
- The 1.x authority documents remain authoritative for unchanged behavior.
