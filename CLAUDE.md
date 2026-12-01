# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Read `AGENTS.md` first. It holds the authority order, release gates, and change
rules. This file adds only what AGENTS.md does not cover.

## Commands

```bash
python3 tools/build.py build                  # CLI + compiler bytecode + stdlib -> target/lana
python3 tools/build.py build --profile debug  # unoptimized CLI
python3 tests/run.py --no-build               # full regression suite (tests/cases.json)
python3 tests/run.py --list                   # list case names
python3 tests/run.py --no-build --filter 'qwen_layer|topk'   # regex over case names
cargo test --locked --workspace --no-fail-fast
cargo test --locked -p lana-vm <test_name>    # one Rust test
cargo clippy --locked --workspace --all-targets -- -D warnings   # CI gate
cargo fmt --all --check                       # CI gate
git diff --check
```

- `tests/run.py` without `--no-build` rebuilds first. With `--no-build` it uses
  `target/lana/bin/`, so rebuild after any Rust or bootstrap change.
- `tests/test_*.py` scripts are not pytest suites. Each is registered in
  `tests/cases.json` and invoked as `python tests/test_x.py {cli}`; the runner
  checks for a success marker such as `QWEN_LAYER_PASS`. Run them through
  `--filter`, not directly.
- An empty `--filter` match is an error, not a pass.

## Architecture

**Pipeline.** `.lana` source -> self-hosted compiler (itself LABC bytecode) ->
LABC bytecode -> Rust VM.

- `compiler/*.lana` is the compiler, written in Lana. Module order is
  `lexer, syntax, parser, resolver, ir, emitter, main`.
- `compiler/bootstrap/compiler.lasm` is the checked-in compiled compiler.
  `tools/compiler_build.rs` (Cargo build script for `lana-cli` and `lana-wasm`)
  assembles and verifies it into `OUT_DIR/lana-compiler.labc`. The CLI needs that
  file next to it at runtime (`bin/lana-compiler.labc`).
- The `native_compiler_bootstrap` case (`tests/workflows.py`) concatenates the
  compiler modules into one file, strips `import ...;` lines and `alias.`
  prefixes, compiles it twice with the built compiler, and requires both outputs
  to be byte-identical to `compiler.lasm`. Consequences:
  - Editing `compiler/*.lana` without regenerating `compiler.lasm` fails this case.
  - All compiler functions share one flat namespace after bundling. Never reuse a
    function name across compiler modules.
  - Keep `import "..." as x;` on one line with its semicolon, or the strip regex misses it.
  - Compilation runs under 512 MiB / 50,000,000 instructions (D035).

**Rust workspace** (root `Cargo.toml`):

- `vm/rust/lana-bytecode`: LABC assembler, encoder, decoder, verifier, opcodes.
- `vm/rust/lana-vm`: interpreter, heap/GC, state and distributions, tensors.
  `metal.rs` and `backend.rs` hold the Metal GPU backend; `vm/tensors.rs` holds
  tensor built-ins (gptq_matmul, attention, rope, topk, KV cache).
  Feature `net-tls` is on by default; WASM builds use `--no-default-features`.
- `runtime/rust/lana-runtime`: host-side services: datasets (SQLite),
  stores/ledger, effects and execution, live sessions, codecs.
- `tools/rust/lana-cli`: the `lana` binary (`main.rs`), LSP, REPL, packages,
  the Python bridge worker.
- `tools/rust/lana-wasm`, `tools/rust/lana-fuzz` + `fuzz/`: WASM target and
  loader fuzzing.

**Other trees:** `stdlib/*.lana` (installed to `share/lana/stdlib`; tests set
`LANA_STDLIB_DIR`), `integrations/` (Python bridge, MCP, Jupyter, editors),
`tests/conformance/` (frozen LABC v1-v2 fixtures; never edit to make a test pass).

## Conventions

- Spec changes go in `docs/authority/` before code; design decisions are logged
  as `D###` entries in `docs/maintainers/DECISIONS.md`.
- `let x = null` pins the type to null; it cannot later hold a non-null value.
  Use a flag plus a concrete sentinel.
