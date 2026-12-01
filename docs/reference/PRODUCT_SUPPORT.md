# Lana 4.3.0 support matrix

| Interface | Status | Bytecode contract |
| --- | --- | --- |
| `lana` Rust CLI and VM | Canonical production runtime | Executes LABC v1-v5 and v6 immutable values and task-local classes with checked construction and graph transfer; checked methods, interface dispatch, and object source compilation are supported. Compiler emits the lowest supported version. |
| JSON, MCP, Jupyter, and editor adapters | Supported through the Rust CLI | Source and LABC v1-v6 through Rust; JSON export still rejects unsupported opaque values. |
| Python `Lana` worker | Supported for repeated calls | One fresh VM for each `run`; live methods retain a process-local VM and named Information graph until deletion or worker shutdown. No automatic effect retry. |
| Rust `LiveHost` and `lana live` | Supported for process-local sessions | Initial code runs once; host observations update registered roots and pure descendants transactionally. Handles have no durable identity. |
| GPU backend | Supported on Apple Silicon (Metal) and on Linux with NVIDIA GPUs (CUDA, built with CUDA 12; tested on a GTX 1070) | Device tensors require the `gpu` capability; `"gpu"` names the platform's GPU (D058). A build without CUDA reports the GPU unavailable. |
| Lana native-library calls | Supported for bounded scalar signatures | Requires the `ffi` capability on native targets. |
| `lana-wasm` | Source compilation and execution checked in Node on wasm32-unknown-unknown | Embedded compiler and stdlib; portable computation and inline task execution. Native filesystem, sockets, TLS, clock/waits, dynamic libraries and durable host services return unsupported errors. |
| C VM, C ABI, and standalone evidence HTTP server | Retired | Use Rust CLI or JSON bridge. |

`lana version` reports LABC v2 as the default assembly format; this does not
limit v1-v6 loader compatibility. Published v1-v2 goldens preserve coverage.
Run `bash tools/rust/lana-wasm/tests/run-wasm-conformance.sh` for actual WASM
execution. It selects the Rustup compiler and requires the wasm32 target and
wasm-bindgen CLI 0.2.100. Native rlib tests alone do not qualify this interface.

Lana 4.3.0 preserves these supported surfaces and published bytecode formats.
Store I/O errors may report an uncertain complete revision; reopen and inspect
the revision or receipt before retrying. Closed uncertain handles cannot be reused.
