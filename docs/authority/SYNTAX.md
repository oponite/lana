# Lana Syntax Design Principles

This document is the design authority for Lana source syntax. `SPEC.md` is the
current contract — the "what" of existing syntax. This document is the "how to
design new syntax": the principles every new or changed language construct MUST
satisfy. New syntax must satisfy both.

## Language design charter

Simple things must look simple, deep things must remain possible, and unusual
behavior must be inspectable. The following constraints apply to the complete
programmer-visible surface, not only grammar:

1. Ordinary deterministic programs use familiar variables, functions, control
   flow, arrays, maps, modules, and return values.
2. Advanced semantics are opt-in and progressively disclosed.
3. Established programming terminology is preferred over Lana-specific names
   for established concepts.
4. Common operations read as programmer intent; mathematical detail remains
   available through explicit advanced APIs.
5. Functions, control flow, and deterministic values retain conventional
   behavior unless a Lana-specific feature is explicitly used.
6. Lazy, unresolved, deferred, stochastic, and effectful behavior is explicit
   and inspectable.
7. High-level abstractions expose a concrete representation, plan, provenance,
   or explanation where that information exists.
8. Runtime values expose their type, origin, production path, resolution state,
   dependencies, and the consequence of evaluation or measurement where
   applicable.
9. Diagnostics identify the offending value or source, expected contract,
   failure reason, and a correction when one is known.
10. Implementation details do not leak into ordinary source unless they give
    useful control or understanding.
11. STATE participates in the ordinary type system; basic use does not require
    matrix knowledge, while advanced representation remains accessible.
12. Added depth must not make unrelated or beginner code more complex.

Before accepting a new or changed surface, record concise answers to these
questions in the authority change or its review:

1. Can a programmer guess what it does?
2. Does it reuse an established concept and term where appropriate?
3. Does the simple case remain simple?
4. Is advanced behavior discoverable later?
5. Can the programmer inspect and escape to a concrete representation?
6. Is unusual behavior explicit?
7. Is the failure mode actionable?
8. Is it understandable under fatigue?
9. Does it preserve compatibility or state the break directly?
10. Does it add power without making unrelated code harder to understand?

A negative answer requires explicit justification. This review supplements the
twelve syntax rules and Acceptance Principle; it does not override mathematical
or compatibility contracts.

## SYNTAX-1 — Tired-Friendly Readability

Lana syntax MUST remain understandable under low attention and fatigue.

A developer SHOULD be able to infer the meaning of a statement by reading it
left-to-right without mentally decoding punctuation or unusual symbols.

## SYNTAX-2 — One Canonical Form

Each language operation MUST have one canonical syntax.

Lana MUST NOT support multiple equivalent forms for the same operation unless
compatibility requires it.

Recorded exception (D036): a statement may end with `;` or a line break. The
canonical style omits `;`; it is kept for existing source and for placing two
statements on one line.

Example:

```lana
measure(x, result: "probability")
```

rather than also supporting:

```lana
measure(x)
x.measure()
MEASURE(x)
```

## SYNTAX-3 — Explicit Semantic Operations

Operations with non-obvious or probabilistic semantics MUST use explicit
keywords.

Lana MUST NOT overload familiar operators such as `+`, `|`, or `*` to silently
represent operations such as APPEND, TRANSFORM, or MEASURE.

Example:

```lana
append a with b as independent
```

not:

```lana
a + b
```

## SYNTAX-4 — Predictable Grammar

Related operations SHOULD follow a consistent grammatical structure.

Preferred pattern:

```text
operation → target → modifier
```

Examples:

```lana
measure(x, result: "probability")
transform x with invert
append a with b as redundant 0.8
```

A developer who learns one operation SHOULD be able to reasonably predict the
syntax of another.

## SYNTAX-5 — Keywords Over Novel Symbols

Lana SHOULD prefer descriptive keywords over language-specific symbolic syntax.

Novel operators MUST only be introduced when they provide substantial clarity
or expressive value over equivalent keyword syntax.

## SYNTAX-6 — No Unsafe Implicit Defaults

Optional syntax MUST NOT introduce mathematically or semantically meaningful
assumptions unless the default is unambiguous and safe.

If APPEND relationship semantics cannot be safely inferred, the relationship
mode MUST be explicitly supplied.

Example:

```lana
append a with b as independent
```

An ambiguous:

```lana
append a with b
```

MUST produce a compile-time error rather than silently assuming a relationship.

## SYNTAX-7 — Invalid States Should Be Grammatically Difficult

Finite semantic choices SHOULD be represented directly by grammar or typed
constructs rather than arbitrary strings.

Example:

```lana
append a with b as synergistic 0.4
```

The parser SHOULD reject unknown relationship modes before runtime.

## SYNTAX-8 — Minimal Structural Punctuation

Lana SHOULD minimize punctuation required purely for syntax.

A construct MUST NOT require multiple redundant structural markers when one is
sufficient.

Avoid unnecessary combinations such as parentheses, colons, and semicolons for
a single construct.

## SYNTAX-9 — Visually Explicit Type Transitions

When an operation changes the semantic type of a value, syntax SHOULD make the
transition easy to recognize.

Example:

```lana
state_dist possibilities =
    append a with b as independent

state scenario =
    sample possibilities

bit result =
    measure(scenario, result: "probability")
```

Important transitions such as:

```text
STATE → STATE_DIST → STATE → BIT
```

SHOULD remain obvious when reading source code.

## SYNTAX-10 — Compiler-Assisted Recovery

Syntax errors MUST explain how to correct the statement whenever the intended
construct can reasonably be identified.

Errors SHOULD include:

- what is missing or invalid,
- the relevant source location,
- a valid example,
- available alternatives when finite.

Example:

```text
APPEND requires a relationship mode.

    append a with b


Try:
    append a with b as independent

Available modes:
    independent
    redundant <strength>
    complementary
    synergistic <strength>
```

## SYNTAX-11 — Guessability

Common Lana syntax SHOULD be approximately guessable by a developer who
understands the operation but has forgotten its exact grammar.

The language SHOULD optimize for semantic obviousness over terseness.

## SYNTAX-12 — Readability Over Character Count

Lana MUST NOT prefer shorter syntax when the shorter form materially reduces
semantic clarity.

A few additional keywords are acceptable when they make behavior explicit.

## Acceptance Principle

A syntax feature SHOULD pass all five checks:

1. **Scan** — meaning is obvious when visually scanning the statement.
2. **Guess** — a developer can approximately reconstruct the syntax from memory.
3. **Recover** — an incorrect guess produces a useful corrective error.
4. **Safe** — omitted syntax cannot silently change important semantics.
5. **Consistent** — the syntax follows patterns already established elsewhere
   in Lana.

Decimal number literals may use an `e` or `E` exponent followed by an optional
sign and at least one digit, as in `1e-5` or `2.5E+3`. This follows the
notation already emitted by numeric output and rejects incomplete exponents
at the literal rather than treating `e` as a separate name.

## Additive object grammar

The canonical module-top-level declarations are:

```text
value Name [implements I, ...] { value_member* }
class Name [copies Parent] [implements I, ...] { class_member* }
interface Name { interface_method* }
```

An interface lists only `public fn name(self, typed_params...) -> Type
[effects(effect_name, ...)];` promises. It has no fields, static methods,
body, defaults, generic parameters, or inherited interfaces. A value
field is `public|private name: Type;` with no default or `mutable`.
A class field is `[replace] public|private [mutable] name: Type
[= pure_expression];`. A member method is `[replace] public|private
[static] fn name(parameters...) -> Type { body }`. An instance method
starts its parameter list with `self`; a static method omits it.
`init` is one class instance method, written `[replace]
public|private fn init(self, typed_params...) { body }` without a
result type. Other methods require typed non-`self` parameters and
a result type, including `-> null` for no useful value.

The modifier order above is the only accepted order. `replace` is legal
only for a copied class member that exists in the parent blueprint.
`copies` precedes `implements`. Declarations are forbidden inside a
function, method, or other declaration. `value`, `class`,
`interface`, `copies`, `implements`, `replace`, `public`,
`private`, `mutable`, `static`, `new`, and `Self` are contextual:
outside these grammatical positions, existing identifiers retain
their meaning. The parser must report the expected modifier or member
with a source span when a required visibility or result type is absent.

Construction and calls have one canonical spelling:
`Name(args...)` for an accessible value positional constructor,
`new Name(args...)` for a class, `Name.static_method(args...)`
for a static method, and `receiver.method(args...)` for an instance
method. `snapshot(info)` is the explicit Information freeze operation.
No implicit snapshot, resolution, sampling, parent conversion, or
constructor argument-to-field assignment is introduced.
