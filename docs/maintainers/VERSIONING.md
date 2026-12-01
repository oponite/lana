# Versioning

Lana has three independent version axes.

## Language version (semver)

`MAJOR.MINOR.PATCH`, applied to the language and supported integration contract.
Lana's MINOR is not standard semver: a MINOR release may remove a deprecated
feature. Tools that read `^4.2` or `<5` as "never breaks" will be wrong.

- **MAJOR** — a change to the mathematical meaning in
  `docs/authority/semantics.md`, or a break in the LABC loading contract (see
  Compatibility). Compiler changes alone never bump MAJOR.
- **MINOR** — a new feature, including a feature-sized security change, or
  removal of a feature whose deprecation window has ended.
- **PATCH** — bug fixes and security fixes, with no new feature.

## Deprecation window

A feature is removed only after it has been deprecated for two MINOR releases.
During the window the compiler warns on every use and names the replacement.
A feature deprecated in 4.3 warns in 4.3 and 4.4 and may be removed in 4.5.
Removal happens only in a MINOR release, never in a PATCH.

A security fix may remove or change behavior without a deprecation window,
in whichever release carries the fix. Record it in
`docs/maintainers/DECISIONS.md` with its replacement, if one exists.

The 1.x line targets LABC v1. Lana 2.0 introduced LABC v2. Lana 3.0 added the
Rust-owned Core surface in LABC v5. Lana 4.0 retires the C reference backend.
Lana 4.1 adds process-local persistent live code through existing LABC v5 and
`HOST_CALL`; the encoding version does not change.

## LABC version (integer)

The bytecode format version, independent of the language version. It is bumped
only when the encoding changes. The Rust loader accepts LABC v1-v6. Frozen
v1-v2 goldens preserve legacy coverage. The `LABC` magic is unchanged. The
compiler emits the lowest version that supports
the source form: v2-v4 for established forms, v5 for Core distribution and
map refinement, and v6 for object declarations.

## Runtime version

The canonical runtime is the Rust implementation. Lana 4.0 retires the C VM.

## Compatibility

There is no pre-release bytecode compatibility. A published LABC version is a
stable contract; a breaking change requires a new LABC version, not a silent
reinterpretation of an existing one.

The LABC loading contract is: bytecode that loaded and verified under a
published LABC version still loads and verifies. Retiring a host call is not a
break of that contract when its ID stays reserved and every call to it fails
with a documented error, as host ID 97 does (D041). Retiring a host call
follows the deprecation window, unless it is a security fix.
