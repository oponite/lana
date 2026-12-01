# Lana Native GPU Backend Feasibility

## 1. Executive Summary

**A native, portable GPU layer is feasible without replacing Lana's runtime.** Start by completing the existing Metal execution path behind a small Rust device interface; add Vulkan after persistent-buffer execution works. Do not start by building a GPU compiler.

The important distinction is between storing numbers on a GPU and calculating with those numbers there. Lana currently does both, but on different paths: ordinary tensor operations read host storage even when labelled Metal; `gpu_matmul` launches a real Metal kernel but stages inputs and reads results back for each matrix. Joining these paths is the smallest useful architectural advance (E2–E5 below).

Evidence scope: inspected working tree on 2026-11-18, HEAD `a2ac979239bccbdfe1fbda46a5161a2f2ccaddf7`. Numerous pre-existing staged changes include the tensor and Metal implementation. This report describes those working files, not the committed release. No build, GPU execution, benchmark, dependency installation, or release qualification was performed. **Confirmed** means source-confirmed unless explicitly stated otherwise. **Inferred** means architectural judgment. **Proposed** means new design. **Unknown** means unverified. This is a targeted architecture audit, not an exhaustive correctness audit of every experimental engine.

## 2. Current Lana Architecture

**Confirmed:** Rust 2021 Cargo workspace contains bytecode, VM, runtime, CLI, fuzz and WASM crates (`Cargo.toml:1–23`). The compiler is Lana source; module compilation parses, resolves and lowers semantic IR before emission (`compiler/main.lana:129–203`, `compiler/ir.lana:1–29`). Mathematical authority precedes syntax, bytecode and VM architecture; new syntax also requires SYNTAX review (`AGENTS.md`, Authority order).

**Confirmed:** Tensor calls execute eagerly through VM host-call handlers. Ordinary matmul does not construct a GPU execution graph (E1–E5). Semantic IR and reverse-mode differentiation exist, but neither is already a GPU scheduling IR. The differentiation tape records dependencies for gradients; it is not permission to reorder effects or discard provenance (`vm/rust/lana-vm/src/vm.rs:3070–3335`; E7).

**Inferred:** Keep parsing, name resolution, bytecode verification, ordinary VM execution, capabilities, provenance and runtime services. Insert device-aware operation dispatch inside the tensor layer. Backend-specific code must not become the source of mathematical semantics.

## 3. Repository Evidence and Component Inventory

Paths and line numbers refer to the inspected working tree. These evidence identifiers support the sections below.

| ID | File, symbol and lines | Responsibility, interface and maturity | Integration/change needed |
|---|---|---|---|
| E1 | `compiler/emitter.lana:86–124`, builtin name mapping; `compiler/main.lana:194–203`; `compiler/ir.lana:1–29`, `lower` | Implemented source-to-semantic-IR path; maps `matmul` to `tensor_matmul`; IR wraps typed statements | Preserve frontend; do not mistake statement IR for tensor graph |
| E2 | `vm/rust/lana-vm/src/value.rs:563–650`, `TensorDtype`, `TensorDevice`, `Tensor` | Five dtypes, CPU/Metal enum, shape/strides/offset, host `Arc<Buffer<u8>>`, optional Metal allocation and reservation | Replace backend-specific storage coupling; preserve immutable view semantics |
| E3 | `vm/rust/lana-vm/src/tensor.rs:156–240`, accessors; `388–430`, `promote_metal`/cast | Compact typed bytes; host scalar conversion; copies host bytes into Metal result storage | Device storage must become authoritative; host access must synchronize explicitly |
| E4 | `vm/rust/lana-vm/src/tensor.rs:1259–1503`, `tensor_matmul`; `backend.rs:255–end`, `backend_gemm` | Shape/batch validation, packing, CPU BLAS/loops, then Metal promotion; macOS Accelerate FFI | Share validation; dispatch before host packing; preserve precision |
| E5 | `vm/rust/lana-vm/src/tensor.rs:1512–1694`, `tensor_gpu_matmul`; `metal.rs:1–180`, `ResidentBuffer`, `pipeline`, `sgemm`; `vm/metal/matmul.metal:8–26` | Real explicit FP32 kernel; cached pipeline, per-call queue and buffers, blocking completion, result copy; non-macOS unsupported stub | Persistent queue, buffer operands, structured errors, event lifetime |
| E6 | `vm/rust/lana-vm/src/vm/tensors.rs:499–585`, transfer/device handlers; `707–762`, matmul handlers | Capability-checked explicit transfer; ordinary and explicit GPU paths separate | Preserve authorization; dispatch using selected device |
| E7 | `docs/authority/SPEC.md:1426–1474` | Immutable tensor, precision, broadcasting, explicit transfer, no silent fallback, memory accounting, AD and replay contracts | Governs backend behavior, including unsupported cases |
| E8 | `vm/rust/lana-vm/src/heap.rs:390`, `Heap`; `661–676`, counters; `737–804`, reservation/buffer | Shared memory accounting and lifetime reservations | Charge device, staging, pending and pooled allocations |
| E9 | `vm/rust/lana-vm/src/tensor.rs:459–627`, reshape/transpose/unary/softmax; `741–901`, broadcast/compare/select/gather; `1053–1217`, elementwise; `1765–1880`, reductions | Implemented host algorithms and view metadata, not general GPU kernels | CPU reference oracle and validation reuse |
| E10 | `vm/rust/lana-vm/Cargo.toml:1–38`; `Cargo.toml`; `.github/workflows/ci.yml:21–63` | Rust dependencies, macOS-only metal 0.29, optional TLS/libloading; Linux build/regression/workspace checks | Add optional portable backend dependency and real hardware CI |
| E11 | `experiments/ai-brains/pyproject.toml:1–35` | Separate Python research package explicitly depends on torch and safetensors | Not proof canonical Lana loads those models |
| E12 | `experiments/banked_state_gpu/native/engine.mm:1–30`, `GpuEngine` | Objective-C++ experiment reuses STATE engine; resident optimizer buffers and Metal kernels | Reference for techniques, not a reusable canonical Rust backend without porting |
| E13 | `vm/rust/lana-vm/src/vm.rs:25905–25981`, dtype tests; `tensor.rs:2526–2540,3181–3315`, matmul tests | Existing source-level unit checks | Extend rather than replace; execution status unverified here |

Runtime `execution.rs` is not the tensor execution engine: its `ExecutionCapability` and record-envelope code concern authorized external actions (`runtime/rust/lana-runtime/src/execution.rs:236–309`). Do not insert GPU dispatch there merely because of its filename. Experimental directories include banked STATE, direct/native variants and ai-brains; their presence is not published model compatibility (E11–E12).

## 4. Execution Path and GPU Integration Points

```mermaid
flowchart TD
 A[Lana source] --> B[Parser and resolver]
 B --> C[Semantic statement IR]
 C --> D[Emitter and verified LABC]
 D --> E[Rust VM host-call dispatch]
 E --> F[Tensor validation and shape rules]
 F --> G[Ordinary matmul: host packing]
 G --> H[Accelerate or portable CPU loops]
 H --> I[Host result; optional Metal copy]
 F --> J[Explicit gpu_matmul: FP32 packing]
 J --> K[Metal shader dispatch and wait]
 K --> L[Copy result to host]
 F -. proposed .-> M[Device operation dispatch]
 M -.-> N[CPU / Metal / Vulkan buffers and kernels]
```

For `matmul(A,B)`, with shapes `[2,3]` and `[3,4]`, validation produces `[2,4]`; packing resolves views, then eight dot products each consume three pairs of numbers. Today ordinary execution computes these through `backend_gemm`; explicit GPU execution performs them in `sgemm`, then copies eight answers back (E4–E5). The proposed path uploads A and B once, leaves the eight results on the selected device, and allows the next operation to consume them directly.

**Confirmed:** Tensor metadata is largely hardware-independent, storage is not. Operations have named helper functions but only GEMM has a narrow CPU backend seam. Metal dispatch waits synchronously. Language task handles exist (`value.rs:656–710`), but they do not establish GPU dependency scheduling. Multiple hardware devices have no identity in `TensorDevice` (E2).

**Inferred:** Internal asynchronous queues can preserve eager public results if errors are surfaced at the correct boundary. First implementation should wait per operation while retaining buffers. Fusion is plausible for pure tensor sequences, but changing reduction order, rounding or provenance requires explicit validation.

## 5. Architectural Gaps

1. **Confirmed:** Device label and actual compute placement diverge: ordinary matmul uses CPU then `promote_metal` (E4). This must be measured and resolved before claiming native resident execution.
2. **Confirmed:** Host storage remains mandatory beside optional Metal storage (E2); reads bypass any general device synchronization interface (E3).
3. **Confirmed:** Explicit GPU dispatch returns a boolean, collapsing compilation, availability and execution failures (E5).
4. **Confirmed:** No adapter identity or capability record exists in the inspected device type (E2).
5. **Unknown:** No canonical transformer loader/generation path was established. Searches of runtime/VM/compiler/stdlib did not locate GGUF, safetensors, RoPE or KV-cache implementations. This is bounded negative evidence, not proof no experiment implements them.
6. **Proposed:** Preserve explicit-device failure semantics. “CPU fallback” means CPU remains selectable; silently moving a requested Metal operation to CPU conflicts with E7.

## 6. GPU Technology Options

External references were checked on 2026-11-18; rolling pages are not a tested compiler/driver combination.

| Approach | Feasibility and fit | Dependencies and memory | Performance, debugging, maintenance |
|---|---|---|---|
| A. Vulkan compute | High architectural fit after storage seam; broad potential vendor coverage | Vulkan loader/driver, SPIR-V compiler; explicit allocations, barriers and staging | High potential, substantial descriptor/synchronization work; per-driver testing essential |
| B. Metal compute | Highest immediate fit: real kernel already exists | Existing metal crate, Apple toolchain/framework; shared/private buffers | Lowest first-step cost; current naive kernel is not competitive GEMM; Apple-only |
| C. CUDA / HIP | High fit behind same seam, optional | Toolkit/runtime and optional cuBLAS/rocBLAS; streams, events, device allocations | Strong optimized-library route; each vendor adds packaging, validation and hardware burden |
| D. Slang | Medium confidence for shared subset | Compiler emits SPIR-V/MSL/CUDA; runtime allocation still Lana's job | Reduces duplicated source, not tuning or driver differences; pin release and test emitted targets |
| E. Custom kernel IR | Feasible but premature | Must build lowering, layout, legality and compiler integration | Largest engineering cost; no evidence current workload needs a new compiler |
| F. Hybrid | Recommended | Small Lana contract, native Metal first, Vulkan second, optional library kernels | Keeps runtime ownership and allows specialization; constrain supported operators to control burden |

[Slang target documentation](https://shader-slang.org/slang/user-guide/targets.html) lists compilation targets and cautions that Metal support is evolving; [upstream compatibility table](https://github.com/shader-slang/slang/blob/master/docs/target-compatibility.md) is feature-specific. Shared syntax does not guarantee equivalent feature availability or performance. Pilot only contiguous FP32 add/GEMM before adopting it.

Weighted design judgment, scores 1–5 (higher better), not measurements: current fit 25%, hardware reach 20%, small-project maintenance 25%, performance potential 20%, extensibility 10%. Maintenance and fit dominate because the goal is a maintainable Lana backend, not maximum theoretical reach.

| Option | Fit | Reach | Maintenance | Performance | Extension | Weighted /5 |
|---|---:|---:|---:|---:|---:|---:|
| Vulkan only | 3 | 4 | 3 | 4 | 4 | 3.50 |
| Metal only | 5 | 1 | 4 | 4 | 3 | 3.55 |
| CUDA + HIP | 3 | 3 | 2 | 5 | 4 | 3.25 |
| Slang kernels + native hosts | 3 | 4 | 3 | 4 | 4 | 3.50 |
| Custom kernel IR | 2 | 4 | 1 | 4 | 5 | 2.80 |
| Staged hybrid | 5 | 4 | 3 | 5 | 5 | 4.30 |

These overlap: Slang and custom IR are compiler strategies, not replacements for device APIs. Hybrid scores assume sequential delivery, not building four backends at once.

## 7. Hardware Compatibility Matrix

| Hardware / OS | Candidate | Required verification |
|---|---|---|
| Apple Silicon / macOS | Native Metal | Actual OS/GPU family, shader compile, limits, supported numerical types |
| AMD / Linux or Windows | Vulkan; optional HIP | Installed compute-capable driver and queried features; HIP exact supported SKU/OS |
| NVIDIA / Linux or Windows | Vulkan; optional CUDA | Driver/API capabilities; CUDA toolkit and GPU architecture compatibility |
| Intel / Linux or Windows | Vulkan | Exact integrated/discrete device, driver, memory properties and features |
| Apple via Vulkan | Portability implementation | Subset and portability enumeration; not equivalent to native Vulkan everywhere |
| CPU / unsupported GPU | Existing CPU backend | Explicit CPU selection; no silent downgrade of requested GPU |

[Vulkan shader feature guide](https://docs.vulkan.org/guide/latest/extensions/shader_features.html) separates storage and arithmetic capabilities: API version alone does not promise FP16, FP64, BF16 or matrix instructions. Query features and reject unsupported dtypes; do not silently cast F64. [MoltenVK](https://github.com/KhronosGroup/MoltenVK) is a portability subset over Metal, not universal Vulkan coverage. [CUDA Linux requirements](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) require a compatible GPU, toolkit and host toolchain. [AMD Windows requirements](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/shared/hipsdk/reference/system-requirements.html) explicitly limit official support to listed devices. No specific SKU is certified by this investigation.

## 8. Proposed Backend Interface

**Proposed Rust pseudocode**, not a new public language API. Reuse `TensorDtype`, `Heap::reserve`, `LanaError` and existing tensor shape validation. Initially implement as an internal enum plus methods; a dynamic plugin ABI is unnecessary.

```rust
struct DeviceId { backend: BackendKind, ordinal: u32 }
struct Capabilities {
    storage_dtypes: Vec<TensorDtype>,
    arithmetic_dtypes: Vec<TensorDtype>,
    max_buffer_bytes: u64,
    buffer_alignment: u64,
    max_workgroup: [u32; 3],
}
struct TensorView<'a> {
    buffer: &'a DeviceBuffer, dtype: TensorDtype,
    shape: &'a [usize], strides: &'a [usize], offset_elements: usize,
}
enum Op<'a> {
    Matmul { a: TensorView<'a>, b: TensorView<'a>, out: TensorView<'a> },
    // Add only implemented operators.
}
trait DeviceBackend {
    fn id(&self) -> DeviceId;
    fn capabilities(&self) -> &Capabilities;
    fn allocate(&self, heap: &Heap, bytes: usize) -> Result<DeviceBuffer, BackendError>;
    fn upload(&self, dst: &DeviceBuffer, bytes: &[u8]) -> Result<(), BackendError>;
    fn execute(&self, op: Op<'_>) -> Result<(), BackendError>;
    fn download(&self, src: &DeviceBuffer, dst: &mut [u8]) -> Result<(), BackendError>;
}
fn discover() -> Vec<DeviceInfo>;
fn open(id: DeviceId) -> Result<Backend, BackendError>;
```

The initial methods complete synchronously. Kernel loading/compilation belongs privately inside each backend with a typed operation key, not a public arbitrary-shader API. Registration is compile-time CPU plus enabled native backends; discovery reports unavailable drivers separately from unsupported operations.

`DeviceBuffer` owns an opaque allocation, device identity, byte length and heap reservation; shared ownership retains allocations for views. Validate all shape products, offsets, dtype widths, bounds, alignment, device IDs and output alias rules before enqueue. Public immutable tensors cannot expose a writable alias; output mutation is internal and unpublished until successful completion.

Later, replace completion with `submit(op, dependencies: &[Event]) -> Result<Event, BackendError>` and `wait(&Event)`. Each event owns references to all operands and staging until completion. Upload must copy borrowed input into owned staging before returning asynchronously. Download must return an owned pending readback, not retain a borrowed mutable slice. Errors distinguish unavailable, unsupported, allocation, compilation, device-lost and execution failures, then map into existing VM errors while retaining diagnostics. Never automatically retry a partially executed write on CPU.

## 9. Memory and Execution Architecture

**Proposed:** Replace mandatory host-plus-optional-Metal storage with a shared allocation enum: `Host(Buffer<u8>)` or `Device(DeviceBuffer)`. Keep shape, strides, dtype and offset in tensor views. Host mirrors, if introduced later, need an explicit validity state; do not maintain two apparently authoritative copies.

[Apple storage documentation](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus) explains unified physical memory. Shared allocation can avoid an explicit transfer, but CPU/GPU access still needs ordering. Lana's current `new_buffer_with_data` copies bytes (E5), so unified memory does not make its current path zero-copy.

For discrete GPUs, prefer device-local weights and intermediates with host staging for ingress/egress. Unified or host-visible memory is a capability, not an assumption. Vulkan memory-type selection and alignment must come from device properties. Start with one queue and one selected device. The identity model permits multiple devices later; cross-device copies remain explicit and peer transfer is optional.

Reuse is safe only after last use completes. A bounded pool must count retained capacity against the heap, including idle buffers. Device loss and cancellation must release or retire resources without allowing pending commands to touch freed memory. Quantization requires a separate block-layout descriptor (scales, packing, alignment), not pretending packed integers are current `TensorDtype` values. In-place execution requires proven unique ownership and no observable aliased view; defer it.

## 10. Inference Kernel Requirements

| Capability | Current source evidence | Required stage |
|---|---|---|
| Matmul / batched matmul | CPU shape/batch implementation; explicit Metal per matrix (E4–E5) | POC; optimize batched execution later |
| Elementwise / broadcasting | Host loops and index mapping (E9) | Small resident chain, then transformer |
| Reductions / softmax | Host implementations (E9) | Transformer GPU kernels |
| Normalization | No dedicated normalization kernel established | Compose reference first; RMSNorm/LayerNorm as selected model needs |
| Attention / causal mask | No canonical fused attention established | Basic composition for transformer; fused attention for competition |
| RoPE | Not located in canonical searched paths | Model-dependent transformer requirement |
| Activations | Unary math including ReLU (E9) | Add exact chosen model activation, e.g. SiLU/GELU |
| Reshape / views / strides | Implemented metadata and host handling (E2/E9) | POC validation; strided kernels or explicit packing |
| Quantized GEMM | Current dtype enum lacks quantized formats (E2) | Competitive memory/bandwidth; optional for small FP32 model |
| KV cache | No canonical cache implementation established | Efficient autoregressive inference; uncached reference can precede it |
| Mixed precision | Compact F16/BF16/F32 storage and rounding; host accumulation policy (E2–E4) | Preserve first; hardware support must be queried |
| Weight loading / tokenization / generation | No established canonical pretrained transformer path; experimental Python dependencies (E11) | Separate model integration work |

**Inferred:** Lana can express small neural computations with current numerical operations; that is stronger than “only scalar arithmetic” but weaker than claiming compatibility with an existing pretrained transformer. A meaningful existing model must be selected with a fixed architecture, weight manifest and tokenizer before compatibility can be assessed. Begin with a fixed dense classifier and supplied weights; then a tiny unquantized causal transformer. Do not infer transformer inference from the probabilistic `infer` API (SPEC:1476 onward).

## 11. Compiler and Optimization Opportunities

| Feature | Evidence/status | Recommendation |
|---|---|---|
| Semantic IR | Confirmed statement lowering (E1) | Preserve; add tensor plan only when needed |
| GPU graph optimization / fusion | Not established in inspected path | Defer until dispatch and residency are measured |
| Constant folding | Not established by this inspection | Do not count it as available GPU infrastructure |
| Shape specialization | Proposed | Cache kernels by dtype/layout/shape class, not every exact shape blindly |
| Kernel caching | Confirmed Metal `OnceLock` pipeline (E5) | Extend key with device, compiler, kernel version and math mode |
| AOT / JIT | Metal source compiled at runtime (E5); language emits bytecode (E1) | Distinguish bytecode AOT from GPU machine-code AOT |
| Async / batched execution | Proposed; current GPU waits (E5) | One queue, then event-based batching |
| Hardware specialization | Existing Accelerate selection (E4) | Add optimized kernels behind unchanged numerical contracts |

Lana-specific opportunities include retaining uncertainty/provenance while computing prediction tensors on device and reusing shape validation across CPU/GPU. STATE density operations have stronger validity constraints than ordinary neural activations (E7); they must not inherit arbitrary fast-math rules. A custom GPU IR becomes justified only after measured repeated patterns cannot be handled cleanly with a small operation plan and existing toolchains.

## 12. Risks, Blockers, and Open Questions

The largest near-term blocker is making device storage authoritative across all consumers, including views, AD, inspection and serialization. Replacing only GEMM leaves host accessors and mirror copies in place (E2–E4). The largest inference blocker is a bounded, supported model/weight/generation contract, not GPU discovery.

Other risks: precision downgrade; mistaken fallback; GPU memory escaping accounting; aliases outliving events; delayed failures exposing partial values; launch overhead overwhelming small operations; per-driver numerical variation; fragmented vendor support. Unknowns include exact hardware available for tests, baseline throughput, desired first model, required context length and numerical tolerances. No benchmark claims are made.

**Proposed validation:** reuse E13 unit tests and `tests/regression/` registration in `tests/cases.json`. Compare CPU reference and GPU with `abs(a-b) <= atol + rtol*abs(a)` using per-operation, dtype and reduction-length budgets fixed before measurements. Illustrative starting FP32 budget for bounded small inputs: atol 1e-5, rtol 1e-4; not a universal contract. Establish separate FP16/BF16 envelopes against existing rounding semantics. Test NaN/Inf, cancellation, zeros, empty dimensions, scalar/rank-one cases, odd/non-tile dimensions, batch broadcasting, offsets, transpose, alias rejection, OOM, unavailable backend and device loss. Require deterministic repeated execution within documented device/runtime scope, not cross-vendor bit equality.

For asynchronous work, test producer-consumer dependencies, early handle drop, staging lifetime, failed event propagation and concurrent streams only when supported. Real GPUs and API validation tools are required; mocked queues cannot establish synchronization safety. Benchmark fixed seeded GEMM shapes (including vector decode-like and larger prefill-like cases), a resident matmul–ReLU–matmul chain, and fixed-model inference. Report warm/cold latency, transfer bytes, allocations, synchronization count, peak memory, GPU kernel time and end-to-end time separately. Compare against current CPU and existing Metal path on the same machine; optional optimized-library baseline must match dtype and workload. No large benchmark is authorized here.

## 13. Phased Implementation Roadmap

All phases below are proposals. Each gate must pass before extending scope.

| Phase | Bounded change and reused parts | Tests / acceptance | Dependencies / risks |
|---|---|---|---|
| 0 | Freeze candidate; trace E2–E6 and all tensor consumers; audit semantic contracts | Existing regressions pass; instrumented baseline proves placement and copies | Current dirty tree must stabilize; no speed claims from labels |
| 1 | Add device identity/capabilities/errors and allocation seam in VM; reuse Heap and dtype rules | CPU behavior unchanged; unavailable backend and allocation accounting tested | Host accessor assumptions may be widespread |
| 2 | Refactor existing Metal GEMM to buffer operands and persistent queue; reuse shader initially | Real GPU dispatch, correct odd shapes, no output published on failure | Existing kernel precision and limits |
| 3 | Authoritative storage plus resident ReLU; update views/readback/inspection consumers | Two matmuls plus ReLU, inputs uploaded once, only final readback; heap bounded | Largest ownership/synchronization risk |
| 4a | Fixed dense inference workload, explicit weights and outputs | End-to-end CPU/GPU agreement and reproducible fixture | No generic model importer |
| 4b | One tiny transformer, exact format/tokenizer, normalization, attention, RoPE if needed, cache | Fixed prompt/logit reference and bounded generation; cache equivalence | Largest feature expansion; separate approval scope |
| 5 | Vulkan implementation of same proven subset; optional Slang pilot | Same tests on actual AMD/NVIDIA/Intel targets; unsupported features explicit | Driver coverage; no claim all GPUs supported |
| 6 | Profile; add pooling, event submission, selective fusion and optimized GEMM | Measured end-to-end improvement without contract regressions | Numerical reorder and lifetime bugs |

New components should initially stay in `vm/rust/lana-vm/src/` alongside `backend.rs`/`metal.rs`; separate crate only when isolation materially simplifies dependencies. Changes eventually reach tensor storage, host-call handlers, heap accounting, tests, Cargo platform features, CI and authority documentation if public behavior changes. CUDA/HIP come after profiling demonstrates a benefit on hardware actually maintained.

## 14. Estimated Engineering Effort

**Proposed planning estimates**, one experienced full-time engineer, existing toolchains/hardware available, tightly bounded operator set, no release certification or training engine redesign:

| Phase | Engineer-weeks |
|---|---:|
| 0: audit and executable baseline | 1–2 |
| 1: contract and CPU preservation | 1–3 |
| 2: resident Metal GEMM | 1–2 |
| 3: resident chain and storage consumers | 3–6 |
| 4a: fixed dense model | 1–2 |
| 4b: one tiny transformer | 6–12 |
| 5: Vulkan subset and three-vendor validation | 4–8 |
| 6: bounded optimization campaign | 4–12 |

Metal dense vertical slice: approximately 7–15 engineer-weeks. Full listed sequence: 21–47 weeks, excluding optional CUDA/HIP, broad quantization and ongoing support. Each vendor backend may add several further weeks plus recurring hardware testing; estimate only after selecting its kernel subset. Competitive general-purpose LLM inference is an open-ended product effort, not promised by these totals.

## 15. Recommended Architecture

**Proposed:** Lana retains semantics, runtime, dispatch, tensor ownership, capability checks, execution policy and provenance. A small internal device layer supplies allocation, operation execution and synchronization. Metal is the first adapter because it already exists; Vulkan is the portable second adapter. CPU remains a first-class explicit target. CUDA/HIP and numerical libraries are optional implementations of selected operations, never owners of Lana execution.

Start with native shader source. Evaluate Slang against two working backends before making it required. Do not build a custom compiler, plugin ABI, multi-device scheduler or general graph optimizer for the first slice. Hardware agnosticism means one semantic contract with explicit capability differences, not identical hardware features everywhere.

## 16. Minimum Viable GPU Proof of Concept

1. Validate the existing explicit `gpu_matmul` on real hardware against CPU; record actual dispatch and numerical output.
2. Adapt that same shader to persistent input/output buffers through the new internal seam.
3. Execute `relu(matmul(A,B))`, then a second matmul without intermediate host copies; read back once.
4. Use fixed FP32 inputs, odd matrix dimensions and one strided-input rejection/packing case; verify output, allocation bounds and error propagation.
5. Report cold/warm time and transfer/allocation counts. Acceptance requires genuine resident execution and correctness, not a speedup at tiny sizes.

The one-operation proof already has source implementation (E5); the new credible proof is avoiding the round trip between operations. No model loader or custom IR is needed to answer that architectural question.

## 17. Final Feasibility Verdict

| Goal | Feasibility / confidence | Evidence and prerequisites | Blocker / minimum credible proof |
|---|---|---|---|
| Native GPU layer preserving Lana | High / high | E1–E9 expose useful seams | Storage consumers; resident chain with unchanged semantics |
| Apple Silicon Metal | High / high | Existing shader and dispatch E5 | Runtime not tested here; execute and verify resident GEMM |
| AMD/NVIDIA/Intel Vulkan | High architectural, Medium delivery / medium | Standard compute API; Rust seam proposed | Exact driver features and hardware access; same kernel on each vendor |
| Optional CUDA/HIP | High architectural / medium | Narrow operation contract accommodates libraries | Packaging/hardware coverage; one matched GEMM per backend |
| Shared kernel source | Medium / medium | Slang target and feature documentation | Target parity/tuning; identical source compiled and tested on two backends |
| Existing neural networks | Medium / medium-low | Useful tensor primitives E9; no established canonical pretrained path | Model importer/operator/cache contract; fixed pretrained model logits and generation |
| Competitive inference | Unknown / low | No comparable measurements | Quantization, bandwidth, fusion, cache and sustained tuning; matched end-to-end benchmark |
| Small independent maintenance | Medium / medium | Incremental reuse limits surface | Too many vendors/models; sustain two backends and one model under hardware CI |

The defensible commitment is a small native resident tensor backend, then one specified inference workload. Broad model compatibility and competitive speed remain separate engineering goals requiring their own evidence.

## Implementation checkpoint: batch 1

The synchronous contiguous FP32 rank-two Metal matmul / ReLU path now executes
through the Rust VM tensor implementation. GPU outputs use their completed
shared Metal allocation as authoritative storage; host consumers read that
allocation rather than a stale mirror. Existing non-accelerated operations
retain their previous execution paths. This is not a claim that all Metal-labelled
operations execute on GPU, or that storage is portable to discrete GPUs yet.

Verified on the Apple M4 Pro:

- `cargo test --locked -p lana-vm --lib`: 322 passed.
- `cargo clippy --locked -p lana-vm --all-targets -- -D warnings`: passed.
- `cargo build --locked -p lana-cli`: passed.
- `python3 tests/test_metal_resident.py target/debug/lana`: passed; real Lana
  source execution produced `[[11], [0]]`, rejected a non-GPU capability and F64 transfer.
- `git diff --check` and `cargo fmt --all --check`: passed.
- Instrumented tensor-chain test: three tensor uploads totalling 56 bytes,
  nine Metal buffer allocations (three inputs, three outputs, three status
  buffers), three dispatches, zero intermediate scalar tensor host reads.
  These are software call counters, not hardware bus-traffic measurements.
- Boundary tests: unit and odd dimensions, zero rows/columns/inner dimension,
  mixed devices, invalid shapes, ReLU NaN/infinity/zero behavior, aliases,
  view lifetime, repeated allocation/release, budget exhaustion and an injected
  submission failure after temporary allocation.

The zero-size tests exposed and fixed a zero-byte Metal allocation abort.
Empty tensors now retain a charged four-byte backing allocation. The explicit
CPU transfer no longer copies a whole base Metal allocation over a packed view.

Limits: source regression uses a short deterministic example; no full release
suite, non-macOS cross-build, device-loss test, performance qualification or
full-model execution was performed. The allocation budget tests exercise Lana's
budget rather than physically exhausting driver memory. Pipeline/queue reuse
and removal of temporary host output allocation remain optimization work.
Batch 2 (operation/precision/quantization contract) has not started.
