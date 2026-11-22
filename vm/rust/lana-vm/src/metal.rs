//! Explicit GPU matmul (docs/authority/SPEC.md tensor contract section 5): one float32 sgemm on the system
//! Metal device. The shader is embedded from `vm/metal/matmul.metal`.

#[cfg(test)]
pub(crate) mod probe {
    thread_local! {
        pub static DISPATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub static READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub static UPLOAD_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub static ALLOCATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub static FAIL_ALLOCATION: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub static FAIL_COMPLETION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        pub static FAIL_CREATION: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub static COMPLETIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub static FAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// The room `fits` sees left in the working set, so a test reaches the cap without
        /// depending on other threads' device memory.
        pub static ROOM: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    }
}

/// D044: whole-run device totals, reported by `lana run --stats`. They never affect results.
pub mod totals {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static DISPATCHES: AtomicU64 = AtomicU64::new(0);
    pub static UPLOADS: AtomicU64 = AtomicU64::new(0);
    pub static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static READS: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn add(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }

    /// `[dispatches, uploads, upload_bytes, reads]`.
    pub fn snapshot() -> [u64; 4] {
        [&DISPATCHES, &UPLOADS, &UPLOAD_BYTES, &READS].map(|c| c.load(Ordering::Relaxed))
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::os::raw::c_void;
    use std::sync::OnceLock;

    use metal::foreign_types::{ForeignType, ForeignTypeRef};
    use metal::objc::{msg_send, sel, sel_impl};
    use metal::*;

    use super::Op;

    // The binding's non-null return type aborts on allocation failure.
    #[allow(unexpected_cfgs)]
    unsafe fn checked_buffer(
        device: &DeviceRef,
        length: u64,
        data: *const c_void,
    ) -> Option<Buffer> {
        let options = MTLResourceOptions::StorageModeShared;
        #[cfg(test)]
        let fail = super::probe::FAIL_ALLOCATION.with(|remaining| {
            let n = remaining.get();
            if n > 0 {
                remaining.set(n - 1);
            }
            n == 1
        });
        #[cfg(not(test))]
        let fail = false;
        // Check the nullable driver pointer before constructing a Rust owner.
        let raw: *mut MTLBuffer = if fail {
            std::ptr::null_mut()
        } else if data.is_null() {
            unsafe { msg_send![device, newBufferWithLength:length options:options] }
        } else {
            unsafe { msg_send![device, newBufferWithBytes:data length:length options:options] }
        };
        if raw.is_null() {
            None
        } else {
            Some(unsafe { Buffer::from_ptr(raw) })
        }
    }

    // Test hook: the n-th (1-based) queue/command/encoder creation returns nil
    // without calling Metal, so no real object is leaked or left unended.
    #[cfg(test)]
    fn creation_fails() -> bool {
        super::probe::FAIL_CREATION.with(|remaining| {
            let n = remaining.get();
            if n > 0 {
                remaining.set(n - 1);
            }
            n == 1
        })
    }
    #[cfg(not(test))]
    fn creation_fails() -> bool {
        false
    }

    // Metal declares these nullable; the binding's non-null return types are
    // undefined behavior on nil, so check the raw pointer first.
    #[allow(unexpected_cfgs)]
    fn checked_queue(device: &DeviceRef) -> Option<CommandQueue> {
        if creation_fails() {
            return None;
        }
        let raw: *mut MTLCommandQueue = unsafe { msg_send![device, newCommandQueue] };
        (!raw.is_null()).then(|| unsafe { CommandQueue::from_ptr(raw) })
    }

    #[allow(unexpected_cfgs)]
    fn checked_command(queue: &CommandQueueRef) -> Option<&CommandBufferRef> {
        if creation_fails() {
            return None;
        }
        let raw: *mut MTLCommandBuffer = unsafe { msg_send![queue, commandBuffer] };
        (!raw.is_null()).then(|| unsafe { CommandBufferRef::from_ptr(raw) })
    }

    #[allow(unexpected_cfgs)]
    fn checked_encoder(command: &CommandBufferRef) -> Option<&ComputeCommandEncoderRef> {
        if creation_fails() {
            return None;
        }
        let raw: *mut MTLComputeCommandEncoder =
            unsafe { msg_send![command, computeCommandEncoder] };
        (!raw.is_null()).then(|| unsafe { ComputeCommandEncoderRef::from_ptr(raw) })
    }

    fn completed(command: &CommandBufferRef) -> bool {
        command.wait_until_completed();
        let status = command.status();
        #[cfg(test)]
        let status = {
            super::probe::COMPLETIONS.with(|v| v.set(v.get() + 1));
            let fail = super::probe::FAIL_COMPLETION.with(|v| v.replace(false));
            if fail {
                MTLCommandBufferStatus::Error
            } else {
                status
            }
        };
        status == MTLCommandBufferStatus::Completed
    }

    pub struct ResidentBuffer {
        buffer: Buffer,
        len: usize,
        /// Nonzero when the kernel reported a rejection: an odd code is `InvalidParameters`
        /// (non-finite result, zero divisor, non-integer id), an even one is `Key` (id out of range).
        pub(crate) status: u32,
    }

    impl std::fmt::Debug for ResidentBuffer {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ResidentBuffer")
                .field("len", &self.len)
                .finish()
        }
    }

    impl ResidentBuffer {
        pub fn new(bytes: &[u8]) -> Option<Self> {
            let (device, _) = pipeline()?;
            let buffer = unsafe {
                checked_buffer(
                    device,
                    bytes.len().max(4) as u64,
                    if bytes.is_empty() {
                        std::ptr::null()
                    } else {
                        bytes.as_ptr() as *const c_void
                    },
                )
            }?;
            #[cfg(test)]
            {
                super::probe::UPLOAD_BYTES.with(|v| v.set(v.get() + bytes.len()));
                super::probe::ALLOCATIONS.with(|v| v.set(v.get() + 1));
            }
            Some(Self {
                buffer,
                len: bytes.len(),
                status: 0,
            })
        }
        pub(crate) fn bytes(&self) -> &[u8] {
            if self.len == 0 {
                return &[];
            }
            // No writer can access a resident buffer after it is published.
            unsafe { std::slice::from_raw_parts(self.buffer.contents() as *const u8, self.len) }
        }
        /// One dispatch. The command buffer and encoder are autoreleased objects, so each dispatch
        /// drains its own pool; without one, a long run (the CLI has no outer pool) grew by about
        /// 70 KB per dispatch until Metal object creation failed.
        pub(crate) fn compute(a: &Self, op: Op<'_>) -> Option<Self> {
            metal::objc::rc::autoreleasepool(|| Self::compute_in_pool(a, op))
        }

        fn compute_in_pool(a: &Self, op: Op<'_>) -> Option<Self> {
            let (device, _) = pipeline()?;
            let count = match op {
                Op::Matmul(_, m, _, n) => m.checked_mul(n)?,
                Op::Unary(_, n) => n,
                Op::Reduce(code, rows, k, _) => {
                    if code == 4 {
                        rows.checked_mul(k)?
                    } else {
                        rows
                    }
                }
                Op::Binary(_, p) => {
                    let ndim = *p.get(1)? as usize;
                    p.get(4..4 + ndim)?
                        .iter()
                        .try_fold(1usize, |total, &s| total.checked_mul(s as usize))?
                }
                Op::Gather(ids, _, words) => (ids.len / 4).checked_mul(words)?,
                Op::CastF16(n) | Op::CastF32F16(n) => n,
                Op::Attention(_, _, _, _, [tokens, heads, _, d, _]) => {
                    tokens.checked_mul(heads)?.checked_mul(d)?
                }
                Op::Rope(_, tokens, heads, pairs) => tokens
                    .checked_mul(heads)?
                    .checked_mul(pairs)?
                    .checked_mul(2)?,
                Op::Concat(_, outer, a_words, b_words) => {
                    outer.checked_mul(a_words.checked_add(b_words)?)?
                }
                Op::MatmulF16T(_, tokens, _, n) => tokens.checked_mul(n)?,
                Op::Gptq(_, _, _, [tokens, _, m, k, _, _]) => {
                    tokens.checked_mul(k.max(1))?.checked_mul(m)?
                }
                Op::Topk(rows, _, k, _) => rows.checked_mul(k)?,
            };
            // Gather counts 16-bit words; every other output is f32.
            let unit = if matches!(op, Op::Gather(..) | Op::CastF32F16(_) | Op::Concat(..)) {
                2
            } else {
                4
            };
            let bytes = count.checked_mul(unit)?;
            let output = unsafe { checked_buffer(device, bytes.max(4) as u64, std::ptr::null()) }?;
            #[cfg(test)]
            super::probe::ALLOCATIONS.with(|v| v.set(v.get() + 1));
            if count == 0 {
                return Some(Self {
                    buffer: output,
                    len: bytes,
                    status: 0,
                });
            }
            if count > u32::MAX as usize {
                return None;
            }
            let (name, b) = match op {
                Op::Matmul(b, m, k, n) => {
                    if [m, k, n].iter().any(|v| *v > u32::MAX as usize)
                        || a.len != m.checked_mul(k)?.checked_mul(4)?
                        || b.len != k.checked_mul(n)?.checked_mul(4)?
                    {
                        return None;
                    }
                    ("sgemm", Some(b))
                }
                Op::Unary(code, n) => {
                    if !matches!(code, 0 | 2 | 3) || a.len != n.checked_mul(4)? {
                        return None;
                    }
                    ("resident_unary", None)
                }
                Op::Reduce(code, rows, k, inner) => {
                    // Softmax writes rows in place, so it reduces only the last axis.
                    if code > 4
                        || inner == 0
                        || (code == 4 && inner != 1)
                        || rows % inner != 0
                        || k > u32::MAX as usize
                        || inner > u32::MAX as usize
                        || a.len != rows.checked_mul(k)?.checked_mul(4)?
                    {
                        return None;
                    }
                    ("resident_reduce", None)
                }
                Op::Binary(b, p) => {
                    // The kernel indexes raw buffers; prove every view stays inside its buffer.
                    let ndim = p[1] as usize;
                    if p.len() != 4 + 3 * ndim || p[0] > 3 {
                        return None;
                    }
                    for (buffer, offset, strides) in [
                        (a, p[2], &p[4 + ndim..4 + 2 * ndim]),
                        (b, p[3], &p[4 + 2 * ndim..]),
                    ] {
                        let last = p[4..4 + ndim]
                            .iter()
                            .zip(strides)
                            .try_fold(offset as u64, |end, (&s, &stride)| {
                                end.checked_add((s as u64 - 1) * stride as u64)
                            })?;
                        if last.checked_add(1)?.checked_mul(4)? > buffer.len as u64 {
                            return None;
                        }
                    }
                    ("resident_binary", Some(b))
                }
                Op::Gather(ids, rows, words) => {
                    if rows > 1 << 24
                        || ids.len / 4 >= 1 << 30
                        || a.len != rows.checked_mul(words)?.checked_mul(2)?
                    {
                        return None;
                    }
                    ("resident_gather", Some(ids))
                }
                Op::CastF16(n) => {
                    if a.len != n.checked_mul(2)? {
                        return None;
                    }
                    ("resident_cast_f16_f32", None)
                }
                Op::CastF32F16(n) => {
                    if a.len != n.checked_mul(4)? {
                        return None;
                    }
                    ("resident_cast_f32_f16", None)
                }
                Op::Attention(k, v, positions, half, [tokens, heads, kv_heads, d, keys]) => {
                    // The kernel holds one output dimension per thread and indexes groups with u32.
                    let kv_bytes = keys
                        .checked_mul(kv_heads)?
                        .checked_mul(d)?
                        .checked_mul(if half { 2 } else { 4 })?;
                    if d > 256
                        || kv_heads == 0
                        || heads % kv_heads != 0
                        || tokens.checked_mul(heads)? > u32::MAX as usize
                        || keys.checked_mul(kv_heads)?.checked_mul(d)? > u32::MAX as usize
                        || a.len != count.checked_mul(4)?
                        || k.len != kv_bytes
                        || v.len != kv_bytes
                        || positions.len != tokens.checked_mul(4)?
                    {
                        return None;
                    }
                    let name = if half {
                        "resident_attention_f16"
                    } else {
                        "resident_attention_f32"
                    };
                    (name, Some(k))
                }
                Op::Rope(table, tokens, _, pairs) => {
                    if a.len != count.checked_mul(4)?
                        || table.len != tokens.checked_mul(pairs)?.checked_mul(8)?
                    {
                        return None;
                    }
                    ("resident_rope", Some(table))
                }
                Op::Concat(b, outer, a_words, b_words) => {
                    if a.len != outer.checked_mul(a_words)?.checked_mul(2)?
                        || b.len != outer.checked_mul(b_words)?.checked_mul(2)?
                    {
                        return None;
                    }
                    ("resident_concat", Some(b))
                }
                Op::MatmulF16T(w, tokens, k, n) => {
                    // The kernel indexes with u32.
                    if tokens.checked_mul(k)? > u32::MAX as usize
                        || n.checked_mul(k)? > u32::MAX as usize
                        || a.len != tokens.checked_mul(k)?.checked_mul(4)?
                        || w.len != n.checked_mul(k)?.checked_mul(2)?
                    {
                        return None;
                    }
                    ("resident_matmul_f16t", Some(w))
                }
                Op::Gptq(qweight, scales, slots, [tokens, n, m, k, experts, per_slot]) => {
                    // The kernel indexes with u32, so every buffer stays below 2^32 elements;
                    // slot rows stay below 2^30 for the status priority, experts exact in f32.
                    let words = experts.checked_mul(n / 8)?.checked_mul(m)?;
                    let x_rows = if per_slot == 1 {
                        tokens.checked_mul(k)?
                    } else {
                        tokens
                    };
                    if n % 128 != 0
                        || (k == 0) != slots.is_none()
                        || (k == 0 && experts != 1)
                        || experts > 1 << 24
                        || tokens.checked_mul(k)? >= 1 << 30
                        || per_slot > 1
                        || (per_slot == 1 && k == 0)
                        || x_rows.checked_mul(n)? > u32::MAX as usize
                        || words > u32::MAX as usize
                        || a.len != x_rows.checked_mul(n)?.checked_mul(4)?
                        || qweight.len != words.checked_mul(4)?
                        || scales.len
                            != experts
                                .checked_mul(n / 128)?
                                .checked_mul(m)?
                                .checked_mul(2)?
                        || slots.is_some_and(|s| {
                            Some(s.len) != tokens.checked_mul(k).and_then(|v| v.checked_mul(4))
                        })
                    {
                        return None;
                    }
                    ("resident_gptq", Some(qweight))
                }
                Op::Topk(rows, width, k, _) => {
                    // The kernel indexes rows with u32; positions stay exact in f32.
                    if width > 1 << 24
                        || k > width
                        || rows.checked_mul(width)? > u32::MAX as usize
                        || a.len != rows.checked_mul(width)?.checked_mul(4)?
                    {
                        return None;
                    }
                    ("resident_topk", None)
                }
            };
            let pipeline = kernel(device, name)?;
            let queue = checked_queue(device)?;
            let status = unsafe { checked_buffer(device, 4, [0u32].as_ptr() as *const c_void) }?;
            #[cfg(test)]
            super::probe::ALLOCATIONS.with(|v| v.set(v.get() + 1));
            let command = checked_command(&queue)?;
            let encoder = checked_encoder(command)?;
            encoder.set_compute_pipeline_state(&pipeline);
            encoder.set_buffer(0, Some(&a.buffer), 0);
            let linear = MTLSize::new(count.div_ceil(256) as u64, 1, 1);
            let count = count as u32;
            match op {
                Op::Matmul(_, m, k, n) => {
                    encoder.set_buffer(1, Some(&b?.buffer), 0);
                    encoder.set_buffer(2, Some(&output), 0);
                    for (index, value) in [m as u32, k as u32, n as u32].iter().enumerate() {
                        encoder.set_bytes(
                            (index + 3) as u64,
                            4,
                            value as *const u32 as *const c_void,
                        );
                    }
                    encoder.dispatch_thread_groups(
                        MTLSize::new(m.div_ceil(16) as u64, n.div_ceil(16) as u64, 1),
                        MTLSize::new(16, 16, 1),
                    );
                }
                Op::Unary(code, _) => {
                    encoder.set_buffer(1, Some(&output), 0);
                    encoder.set_buffer(3, Some(&status), 0);
                    encoder.set_bytes(2, 4, &count as *const u32 as *const c_void);
                    encoder.set_bytes(4, 4, &code as *const u32 as *const c_void);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                }
                Op::Reduce(code, rows, k, inner) => {
                    // shortcut: one 256-thread group per output even when k is small (the MoE combine has k = 8); add a narrow path if it shows in decode time (batch 8).
                    let params = [code, k as u32, inner as u32];
                    encoder.set_buffer(1, Some(&output), 0);
                    encoder.set_bytes(2, 12, params.as_ptr() as *const c_void);
                    encoder.set_buffer(3, Some(&status), 0);
                    // The kernel's group reduction assumes exactly 256 threads per row.
                    encoder.dispatch_thread_groups(
                        MTLSize::new(rows as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                Op::Binary(_, p) => {
                    encoder.set_buffer(1, Some(&b?.buffer), 0);
                    encoder.set_buffer(2, Some(&output), 0);
                    encoder.set_bytes(3, (p.len() * 4) as u64, p.as_ptr() as *const c_void);
                    encoder.set_buffer(4, Some(&status), 0);
                    encoder.set_bytes(5, 4, &count as *const u32 as *const c_void);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                }
                Op::Gather(_, rows, words) => {
                    let params = [rows as u32, words as u32];
                    encoder.set_buffer(1, Some(&b?.buffer), 0);
                    encoder.set_buffer(2, Some(&output), 0);
                    encoder.set_bytes(3, 8, params.as_ptr() as *const c_void);
                    encoder.set_buffer(4, Some(&status), 0);
                    encoder.set_bytes(5, 4, &count as *const u32 as *const c_void);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                }
                Op::CastF16(_) | Op::CastF32F16(_) => {
                    encoder.set_buffer(1, Some(&output), 0);
                    encoder.set_bytes(2, 4, &count as *const u32 as *const c_void);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                }
                Op::Attention(_, v, positions, _, p) => {
                    let params = p.map(|value| value as u32);
                    encoder.set_buffer(1, Some(&b?.buffer), 0);
                    encoder.set_buffer(2, Some(&v.buffer), 0);
                    encoder.set_buffer(3, Some(&positions.buffer), 0);
                    encoder.set_buffer(4, Some(&output), 0);
                    encoder.set_bytes(5, 20, params.as_ptr() as *const c_void);
                    // The kernel's group reduction assumes exactly 256 threads per (query, head).
                    encoder.dispatch_thread_groups(
                        MTLSize::new((p[0] * p[1]) as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                Op::Rope(_, tokens, heads, pairs) => {
                    let params = [tokens as u32, heads as u32, pairs as u32];
                    encoder.set_buffer(1, Some(&b?.buffer), 0);
                    encoder.set_buffer(2, Some(&output), 0);
                    encoder.set_bytes(3, 12, params.as_ptr() as *const c_void);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                }
                Op::Concat(_, outer, a_words, b_words) => {
                    let params = [outer as u32, a_words as u32, b_words as u32];
                    encoder.set_buffer(1, Some(&b?.buffer), 0);
                    encoder.set_buffer(2, Some(&output), 0);
                    encoder.set_bytes(3, 12, params.as_ptr() as *const c_void);
                    encoder.set_bytes(4, 4, &count as *const u32 as *const c_void);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                }
                Op::MatmulF16T(_, tokens, k, n) => {
                    // shortcut: one thread per output with a scalar loop; tile it if logits speed matters (batch 8).
                    let params = [tokens as u32, k as u32, n as u32];
                    encoder.set_buffer(1, Some(&b?.buffer), 0);
                    encoder.set_buffer(2, Some(&output), 0);
                    encoder.set_bytes(3, 12, params.as_ptr() as *const c_void);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                }
                Op::Gptq(_, scales, slots, p) => {
                    // shortcut: one thread per output with a scalar loop; tile it if decode speed matters (batch 8).
                    let params = p.map(|v| v as u32);
                    encoder.set_buffer(1, Some(&b?.buffer), 0);
                    encoder.set_buffer(2, Some(&scales.buffer), 0);
                    encoder.set_buffer(3, Some(&output), 0);
                    encoder.set_bytes(4, 24, params.as_ptr() as *const c_void);
                    // The dense form never reads slots; bind the input so the slot is valid.
                    encoder.set_buffer(5, Some(&slots.unwrap_or(a).buffer), 0);
                    encoder.set_buffer(6, Some(&status), 0);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                }
                Op::Topk(rows, width, k, indices) => {
                    // shortcut: one thread per row with k scans; parallelize the row if wide rows matter.
                    let params = [rows as u32, width as u32, k as u32, u32::from(indices)];
                    encoder.set_buffer(1, Some(&output), 0);
                    encoder.set_bytes(2, 16, params.as_ptr() as *const c_void);
                    encoder.set_buffer(3, Some(&status), 0);
                    encoder.dispatch_thread_groups(
                        MTLSize::new(rows.div_ceil(256) as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
            }
            encoder.end_encoding();
            #[cfg(test)]
            if super::probe::FAIL.with(|flag| flag.replace(false)) {
                return None;
            }

            #[cfg(test)]
            super::probe::DISPATCHES.with(|count| count.set(count.get() + 1));
            command.commit();
            if !completed(command) {
                return None;
            }
            super::totals::add(&super::totals::DISPATCHES, 1);
            Some(Self {
                buffer: output,
                len: bytes,
                status: unsafe { *(status.contents() as *const u32) },
            })
        }
    }

    const SHADER: &str = include_str!("../../../metal/matmul.metal");

    // The only shader compile site: fast math off keeps NaN/Inf and rounding per the batch-2 contract.
    fn library(device: &DeviceRef) -> Option<Library> {
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        device.new_library_with_source(SHADER, &options).ok()
    }

    /// Each kernel's pipeline, compiled once from one library and cached by name.
    fn kernel(device: &DeviceRef, name: &'static str) -> Option<ComputePipelineState> {
        static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
        static KERNELS: OnceLock<
            std::sync::Mutex<std::collections::HashMap<&'static str, ComputePipelineState>>,
        > = OnceLock::new();
        let kernels = KERNELS.get_or_init(Default::default);
        let mut kernels = kernels.lock().ok()?;
        if let Some(pipeline) = kernels.get(name) {
            return Some(pipeline.clone());
        }
        let library = LIBRARY.get_or_init(|| library(device)).as_ref()?;
        let function = library.get_function(name, None).ok()?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .ok()?;
        kernels.insert(name, pipeline.clone());
        Some(pipeline)
    }

    /// The device and compiled pipeline are cached across calls (the VM is
    /// single-threaded). `None` means no Metal device is available.
    fn pipeline() -> Option<&'static (Device, ComputePipelineState)> {
        static PIPELINE: OnceLock<Option<(Device, ComputePipelineState)>> = OnceLock::new();
        PIPELINE
            .get_or_init(|| {
                let device = Device::system_default()?;
                let function = library(&device)?.get_function("sgemm", None).ok()?;
                let pipeline = device
                    .new_compute_pipeline_state_with_function(&function)
                    .ok()?;
                Some((device, pipeline))
            })
            .as_ref()
    }

    pub fn available() -> bool {
        pipeline().is_some()
    }

    /// `[recommended working set, largest buffer, memory in use]` in bytes.
    pub fn limits() -> Option<[u64; 3]> {
        let (device, _) = pipeline()?;
        Some([
            device.recommended_max_working_set_size(),
            device.max_buffer_length(),
            device.current_allocated_size(),
        ])
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    #[derive(Debug)]
    pub struct ResidentBuffer {
        pub(crate) status: u32,
    }
    impl ResidentBuffer {
        pub fn new(_: &[u8]) -> Option<Self> {
            None
        }
        pub(crate) fn bytes(&self) -> &[u8] {
            unreachable!("Metal unavailable")
        }
        pub(crate) fn compute(_: &Self, _: super::Op<'_>) -> Option<Self> {
            None
        }
    }
    pub fn available() -> bool {
        false
    }

    pub fn limits() -> Option<[u64; 3]> {
        None
    }
}

pub use imp::ResidentBuffer;

/// A resident kernel; the buffer named here is the second operand.
// Without Metal the stub never reads the fields.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) enum Op<'a> {
    Matmul(&'a ResidentBuffer, usize, usize, usize),
    /// `tensor_unary_math` code (0 exp, 2 sqrt, 3 relu) and element count.
    Unary(u32, usize),
    /// `tensor_reduce` code (0 sum, 1 mean, 2 max, 3 min) or 4 softmax: `(code, rows, k, inner)`
    /// reduces the middle axis of `[rows / inner, k, inner]` (D044); softmax needs `inner = 1`.
    Reduce(u32, usize, usize, usize),
    /// `[op, ndim, a_offset, b_offset, shape.., a_strides.., b_strides..]` in
    /// elements; op 0..=3 is add, sub, mul, div.
    Binary(&'a ResidentBuffer, &'a [u32]),
    /// Rows of a `[rows, words]` table of 16-bit words, selected by the f32 ids in the buffer.
    Gather(&'a ResidentBuffer, usize, usize),
    /// F16 to F32 conversion of `n` elements.
    CastF16(usize),
    /// F32 to F16 conversion of `n` elements, round-to-nearest-even.
    CastF32F16(usize),
    /// D042 attention: `(k, v, positions, f16 k/v, [tokens, heads, kv_heads, d, keys])`, `d <= 256`.
    Attention(
        &'a ResidentBuffer,
        &'a ResidentBuffer,
        &'a ResidentBuffer,
        bool,
        [usize; 5],
    ),
    /// D042 rope: `(table, tokens, heads, pairs)` with a host-built f32 (cos, sin) table.
    Rope(&'a ResidentBuffer, usize, usize, usize),
    /// D042 concat: `(b, outer, a_words, b_words)` in 16-bit words per outer index.
    Concat(&'a ResidentBuffer, usize, usize, usize),
    /// f32 `[tokens, k]` times the transpose of a row-major f16 `[n, k]` weight: `(weight, tokens, k, n)`.
    MatmulF16T(&'a ResidentBuffer, usize, usize, usize),
    /// D039 GPTQ matmul of f32 `[tokens, n]` by `qweight` u32 `[experts, n/8, m]` and `scales`
    /// f16 `[experts, n/128, m]`, with `[tokens, n, m, k, experts, per_slot]`. `k = 0` is the dense
    /// form (one expert, no slots); otherwise f32 `slots` `[tokens, k]` pick the expert of each row.
    /// `per_slot = 1` (D043) reads x as `[tokens, k, n]`, one input row per output row.
    Gptq(
        &'a ResidentBuffer,
        &'a ResidentBuffer,
        Option<&'a ResidentBuffer>,
        [usize; 6],
    ),
    /// D043 topk over the last axis of f32 `[rows, width]`: `(rows, width, k, indices)` writes
    /// the selected values, or their positions as f32 when `indices` is true.
    Topk(usize, usize, usize, bool),
}

pub fn metal_available() -> bool {
    imp::available()
}

/// `[recommended working set, largest buffer, memory in use]` in bytes, when Metal is present.
pub fn limits() -> Option<[u64; 3]> {
    imp::limits()
}

/// D045: whether a new device allocation of `bytes` fits in one buffer and keeps the device's
/// memory in use within its recommended working set. Without Metal nothing is allocated.
pub(crate) fn fits(bytes: usize) -> bool {
    let Some([working_set, largest, in_use]) = limits() else {
        return true;
    };
    let room = working_set.saturating_sub(in_use);
    #[cfg(test)]
    let room = probe::ROOM.with(|v| v.get()).unwrap_or(room);
    let bytes = bytes as u64;
    bytes <= largest && bytes <= room
}
