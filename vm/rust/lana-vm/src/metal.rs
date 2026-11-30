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
    /// D046: times the CPU waited for queued device work that had not finished.
    pub static WAITS: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn add(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }

    /// `[dispatches, uploads, upload_bytes, reads, waits]`.
    pub fn snapshot() -> [u64; 5] {
        [&DISPATCHES, &UPLOADS, &UPLOAD_BYTES, &READS, &WAITS].map(|c| c.load(Ordering::Relaxed))
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::os::raw::c_void;
    use std::sync::{Arc, Mutex, OnceLock};

    use lana_bytecode::LanaError;

    use metal::foreign_types::{ForeignType, ForeignTypeRef};
    use metal::objc::{msg_send, sel, sel_impl};
    use metal::*;

    use super::{attention_tile, Keep, Op};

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
        // D046: dispatches may overlap; `enqueue` places a barrier before any dispatch that reads
        // a buffer written since the last barrier.
        let raw: *mut MTLComputeCommandEncoder = unsafe {
            msg_send![command, computeCommandEncoderWithDispatchType: MTLDispatchType::Concurrent]
        };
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
        /// D046: the queued dispatches whose failure makes this buffer unreadable, as the
        /// latest slot of each batch involved. Empty for uploads.
        checks: Vec<(Arc<Fence>, usize)>,
        /// The outcome of `checks`, final once every batch involved has completed.
        ready: OnceLock<Result<(), LanaError>>,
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
                checks: Vec::new(),
                ready: OnceLock::new(),
            })
        }
        /// D047: reads `len` bytes of `file` from `offset` straight into new shared device
        /// memory, with no CPU copy. `None` when Metal cannot allocate; `Some(Err)` when the read
        /// fails.
        pub(crate) fn read_file(
            file: &std::fs::File,
            offset: u64,
            len: usize,
        ) -> Option<std::io::Result<Self>> {
            use std::os::unix::fs::FileExt;
            let (device, _) = pipeline()?;
            let buffer = unsafe { checked_buffer(device, len.max(4) as u64, std::ptr::null()) }?;
            // A fresh shared buffer no device work has seen yet.
            let target =
                unsafe { std::slice::from_raw_parts_mut(buffer.contents() as *mut u8, len) };
            if let Err(error) = file.read_exact_at(target, offset) {
                return Some(Err(error));
            }
            #[cfg(test)]
            super::probe::ALLOCATIONS.with(|v| v.set(v.get() + 1));
            Some(Ok(Self {
                buffer,
                len,
                checks: Vec::new(),
                ready: OnceLock::new(),
            }))
        }
        pub(crate) fn len(&self) -> usize {
            self.len
        }
        pub(crate) fn bytes(&self) -> &[u8] {
            if self.len == 0 {
                return &[];
            }
            // D046: wait for the device work; a failed dispatch is reported after this instruction.
            if let Err(error) = self.ready() {
                super::defer(error);
            }
            // No writer can access a resident buffer after its work completes.
            unsafe { std::slice::from_raw_parts(self.buffer.contents() as *const u8, self.len) }
        }
        /// Queues one dispatch (D046). `keep` holds the memory charges of the inputs and output
        /// until the device completes it. Each call drains its own autorelease pool; without one,
        /// a long run (the CLI has no outer pool) grew by about 70 KB per dispatch until Metal
        /// object creation failed. The batch's command buffer and encoder are retained.
        pub(crate) fn compute(a: &Self, op: Op<'_>, keep: Vec<Keep>) -> Option<Self> {
            metal::objc::rc::autoreleasepool(|| Self::compute_in_pool(a, op, keep))
        }

        #[allow(unexpected_cfgs)]
        fn compute_in_pool(a: &Self, op: Op<'_>, keep: Vec<Keep>) -> Option<Self> {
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
                Op::Attention(_, _, _, _, [tokens, heads, _, d, _], _) => {
                    tokens.checked_mul(heads)?.checked_mul(d)?
                }
                Op::Rope(_, tokens, heads, pairs) => tokens
                    .checked_mul(heads)?
                    .checked_mul(pairs)?
                    .checked_mul(2)?,
                Op::Concat(_, outer, a_words, b_words) => {
                    outer.checked_mul(a_words.checked_add(b_words)?)?
                }
                Op::MatmulF16T(_, tokens, _, n) | Op::MatmulF32T(_, tokens, _, n) => {
                    tokens.checked_mul(n)?
                }
                Op::Gptq(_, _, _, _, [tokens, _, m, k, _, _], _) => {
                    tokens.checked_mul(k.max(1))?.checked_mul(m)?
                }
                Op::Topk(rows, _, k, _) => rows.checked_mul(k)?,
                Op::RmsNorm(_, rows, n, _, _) => rows.checked_mul(n)?,
                Op::SiluMul(_, n) => n,
                Op::Strided(p) => {
                    let ndim = *p.get(1)? as usize;
                    p.get(3..3 + ndim)?
                        .iter()
                        .try_fold(*p.first()? as usize, |total, &s| {
                            total.checked_mul(s as usize)
                        })?
                }
            };
            // Gather, concat and the strided copy count 16-bit words; every other output is f32.
            let unit = if matches!(
                op,
                Op::Gather(..) | Op::CastF32F16(_) | Op::Concat(..) | Op::Strided(_)
            ) {
                2
            } else {
                4
            };
            let bytes = count.checked_mul(unit)?;
            let output = unsafe { checked_buffer(device, bytes.max(4) as u64, std::ptr::null()) }?;
            #[cfg(test)]
            super::probe::ALLOCATIONS.with(|v| v.set(v.get() + 1));
            // A result depends on every queued dispatch its inputs depend on (D046). A batch's
            // later slot covers its earlier ones, so one entry per batch is enough.
            let mut checks: Vec<(Arc<Fence>, usize)> = Vec::new();
            for input in op_inputs(a, &op) {
                for (fence, slot) in &input.checks {
                    merge_check(&mut checks, fence, *slot);
                }
            }
            if count == 0 {
                return Some(Self {
                    buffer: output,
                    len: bytes,
                    checks,
                    ready: OnceLock::new(),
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
                    // Short rows take one thread per output (the MoE combine has k = 8).
                    if k <= 32 && code != 4 {
                        ("resident_reduce_narrow", None)
                    } else {
                        ("resident_reduce", None)
                    }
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
                Op::Attention(
                    k,
                    v,
                    positions,
                    half,
                    [tokens, heads, kv_heads, d, keys],
                    blocks,
                ) => {
                    // The kernel holds one output dimension per thread and indexes groups with u32.
                    let row_bytes =
                        kv_heads
                            .checked_mul(d)?
                            .checked_mul(if half { 2 } else { 4 })?;
                    // D049: blocks hold the keys in order; each slice of 256 keys lies in one
                    // block, so every block but the last holds a multiple of 256 rows.
                    let rows_ok = if blocks.is_empty() {
                        k.len == keys.checked_mul(row_bytes)? && v.len == k.len
                    } else {
                        let mut total = 0usize;
                        let mut ok = true;
                        for (i, (bk, bv)) in blocks.iter().enumerate() {
                            let rows = bk.len / row_bytes.max(1);
                            ok &= bk.len == bv.len
                                && bk.len == rows * row_bytes
                                && (i + 1 == blocks.len() || rows % 256 == 0);
                            total = total.checked_add(rows)?;
                        }
                        ok && total == keys
                            && std::ptr::eq(k, blocks[0].0)
                            && std::ptr::eq(v, blocks[0].1)
                    };
                    if d > 256
                        || kv_heads == 0
                        || heads % kv_heads != 0
                        || tokens
                            .checked_mul(heads)?
                            .checked_mul(keys.div_ceil(256).max(1))?
                            > u32::MAX as usize
                        || keys.checked_mul(kv_heads)?.checked_mul(d)? > u32::MAX as usize
                        || a.len != count.checked_mul(4)?
                        || !rows_ok
                        || positions.len != tokens.checked_mul(4)?
                    {
                        return None;
                    }
                    // D051: head sizes 64, 128 and 256 use the matrix units. Otherwise unsplit calls
                    // take all query heads of a KV head in one group when they fit. The choice
                    // depends only on the shape and the split, never on the token count.
                    let split = op.scratch_bytes() > 0;
                    let grouped = heads / kv_heads <= 8;
                    let name = match (attention_tile(d), split, grouped, half) {
                        (true, true, _, true) => match d {
                            64 => "resident_attention_tile_split_f16_64",
                            128 => "resident_attention_tile_split_f16_128",
                            _ => "resident_attention_tile_split_f16_256",
                        },
                        (true, true, _, false) => match d {
                            64 => "resident_attention_tile_split_f32_64",
                            128 => "resident_attention_tile_split_f32_128",
                            _ => "resident_attention_tile_split_f32_256",
                        },
                        (true, false, _, true) => match d {
                            64 => "resident_attention_tile_f16_64",
                            128 => "resident_attention_tile_f16_128",
                            _ => "resident_attention_tile_f16_256",
                        },
                        (true, false, _, false) => match d {
                            64 => "resident_attention_tile_f32_64",
                            128 => "resident_attention_tile_f32_128",
                            _ => "resident_attention_tile_f32_256",
                        },
                        (false, true, _, true) => "resident_attention_split_f16",
                        (false, true, _, false) => "resident_attention_split_f32",
                        (false, false, true, true) => "resident_attention_heads_f16",
                        (false, false, true, false) => "resident_attention_heads_f32",
                        (false, false, false, true) => "resident_attention_f16",
                        (false, false, false, false) => "resident_attention_f32",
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
                Op::Strided(p) => {
                    // The kernel indexes the raw buffer in u32 words; prove the view stays inside it.
                    let ndim = *p.get(1)? as usize;
                    if p.len() != 3 + 2 * ndim
                        || !matches!(p[0], 1 | 2)
                        || a.len / 2 > u32::MAX as usize
                    {
                        return None;
                    }
                    let last = p[3..3 + ndim].iter().zip(&p[3 + ndim..]).try_fold(
                        p[2] as u64,
                        |end, (&s, &stride)| {
                            end.checked_add((s as u64).checked_sub(1)? * stride as u64)
                        },
                    )?;
                    if last.checked_add(1)?.checked_mul(2 * p[0] as u64)? > a.len as u64 {
                        return None;
                    }
                    ("resident_strided", None)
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
                Op::MatmulF32T(w, tokens, k, n) => {
                    // The kernel indexes with u32.
                    if tokens.checked_mul(k)? > u32::MAX as usize
                        || n.checked_mul(k)? > u32::MAX as usize
                        || a.len != tokens.checked_mul(k)?.checked_mul(4)?
                        || w.len != n.checked_mul(k)?.checked_mul(4)?
                    {
                        return None;
                    }
                    ("resident_matmul_f32t", Some(w))
                }
                Op::Gptq(
                    qweight,
                    scales,
                    biases,
                    slots,
                    [tokens, n, m, k, experts, per_slot],
                    list,
                ) => {
                    // The kernel indexes with u32, so every buffer stays below 2^32 elements;
                    // slot rows stay below 2^30 for the status priority, experts exact in f32.
                    // D047: a list holds one [n/8, m] and one [n/128, m] buffer per expert, and
                    // qweight and scales are its first entry. D052: with biases, the weights are
                    // affine ([m, n/8], scales and biases [m, n/64]) and each entry has biases.
                    let group = if biases.is_some() { 64 } else { 128 };
                    let stacked = if list.is_empty() { experts } else { 1 };
                    let words = stacked.checked_mul(n / 8)?.checked_mul(m)?;
                    if !list.is_empty()
                        && (list.len() != experts
                            || k == 0
                            || list.iter().any(|(q, s, b)| {
                                q.len != qweight.len
                                    || s.len != scales.len
                                    || b.map(|b| b.len) != biases.map(|b| b.len)
                            }))
                    {
                        return None;
                    }
                    let x_rows = if per_slot == 1 {
                        tokens.checked_mul(k)?
                    } else {
                        tokens
                    };
                    if n % group != 0
                        || biases.is_some_and(|b| b.len != scales.len)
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
                            != stacked
                                .checked_mul(n / group)?
                                .checked_mul(m)?
                                .checked_mul(2)?
                        || slots.is_some_and(|s| {
                            Some(s.len) != tokens.checked_mul(k).and_then(|v| v.checked_mul(4))
                        })
                    {
                        return None;
                    }
                    if biases.is_some() {
                        ("resident_affine", Some(qweight))
                    } else if m % 4 == 0 {
                        ("resident_gptq4", Some(qweight))
                    } else {
                        ("resident_gptq", Some(qweight))
                    }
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
                    if width <= 4096 {
                        ("resident_topk_simd", None)
                    } else {
                        ("resident_topk", None)
                    }
                }
                Op::RmsNorm(w, rows, n, _, half) => {
                    if n == 0
                        || n > u32::MAX as usize
                        || rows > u32::MAX as usize
                        || a.len != count.checked_mul(4)?
                        || w.len != n.checked_mul(if half { 2 } else { 4 })?
                    {
                        return None;
                    }
                    ("resident_rms_norm", Some(w))
                }
                Op::SiluMul(u, n) => {
                    if a.len != n.checked_mul(4)? || u.len != a.len {
                        return None;
                    }
                    ("resident_silu_mul", Some(u))
                }
            };
            let pipeline = kernel(device, name)?;
            // Split attention's partials: a scratch buffer the queued work keeps until it completes.
            let mut keep = keep;
            let scratch = op.scratch_bytes();
            let (split, combine) = if scratch > 0 {
                let partial = unsafe { checked_buffer(device, scratch as u64, std::ptr::null()) }?;
                keep.push(Arc::new(partial.clone()));
                (
                    Some(partial),
                    Some(kernel(device, "resident_attention_combine")?),
                )
            } else {
                (None, None)
            };
            let reads: Vec<&BufferRef> = op_inputs(a, &op).iter().map(|b| &*b.buffer).collect();
            let (fence, slot) = enqueue(
                device,
                keep,
                &reads,
                &output,
                |encoder, status, status_offset| {
                    encoder.set_compute_pipeline_state(&pipeline);
                    encoder.set_buffer(0, Some(&a.buffer), 0);
                    let linear = MTLSize::new(count.div_ceil(256) as u64, 1, 1);
                    let count = count as u32;
                    match op {
                        Op::Matmul(_, m, k, n) => {
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&output), 0);
                            for (index, value) in [m as u32, k as u32, n as u32].iter().enumerate()
                            {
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
                            encoder.set_buffer(3, Some(status), status_offset);
                            encoder.set_bytes(2, 4, &count as *const u32 as *const c_void);
                            encoder.set_bytes(4, 4, &code as *const u32 as *const c_void);
                            encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                        }
                        Op::Reduce(code, rows, k, inner) => {
                            let params = [code, k as u32, inner as u32];
                            encoder.set_buffer(1, Some(&output), 0);
                            encoder.set_bytes(2, 12, params.as_ptr() as *const c_void);
                            encoder.set_buffer(3, Some(status), status_offset);
                            if k <= 32 && code != 4 {
                                let rows = rows as u32;
                                encoder.set_bytes(4, 4, &rows as *const u32 as *const c_void);
                                encoder.dispatch_thread_groups(
                                    MTLSize::new((rows as u64).div_ceil(256), 1, 1),
                                    MTLSize::new(256, 1, 1),
                                );
                            } else {
                                // The kernel's group reduction assumes exactly 256 threads per row.
                                encoder.dispatch_thread_groups(
                                    MTLSize::new(rows as u64, 1, 1),
                                    MTLSize::new(256, 1, 1),
                                );
                            }
                        }
                        Op::Binary(_, p) => {
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&output), 0);
                            encoder.set_bytes(3, (p.len() * 4) as u64, p.as_ptr() as *const c_void);
                            encoder.set_buffer(4, Some(status), status_offset);
                            encoder.set_bytes(5, 4, &count as *const u32 as *const c_void);
                            encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                        }
                        Op::Gather(_, rows, words) => {
                            let params = [rows as u32, words as u32];
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&output), 0);
                            encoder.set_bytes(3, 8, params.as_ptr() as *const c_void);
                            encoder.set_buffer(4, Some(status), status_offset);
                            encoder.set_bytes(5, 4, &count as *const u32 as *const c_void);
                            encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                        }
                        Op::CastF16(_) | Op::CastF32F16(_) => {
                            encoder.set_buffer(1, Some(&output), 0);
                            encoder.set_bytes(2, 4, &count as *const u32 as *const c_void);
                            encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                        }
                        Op::Attention(_, v, positions, half, p, blocks) => {
                            let flag = usize::from(!blocks.is_empty());
                            let params =
                                [p[0], p[1], p[2], p[3], p[4], flag].map(|value| value as u32);
                            let partial = split.as_ref();
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&v.buffer), 0);
                            encoder.set_buffer(3, Some(&positions.buffer), 0);
                            encoder.set_buffer(4, Some(partial.unwrap_or(&output)), 0);
                            encoder.set_bytes(5, 24, params.as_ptr() as *const c_void);
                            if blocks.is_empty() {
                                encoder.set_buffer(6, Some(&positions.buffer), 0);
                            } else {
                                // D049: each slice's first key and value row; the kernel reaches
                                // the blocks only through this table.
                                let row_bytes = (p[2] * p[3] * if half { 2 } else { 4 }) as u64;
                                let mut table: Vec<u64> = Vec::new();
                                for (bk, bv) in blocks {
                                    let rows = bk.len as u64 / row_bytes;
                                    for start in (0..rows).step_by(256) {
                                        table.push(bk.buffer.gpu_address() + start * row_bytes);
                                        table.push(bv.buffer.gpu_address() + start * row_bytes);
                                    }
                                }
                                let table = device.new_buffer_with_data(
                                    table.as_ptr() as *const c_void,
                                    (table.len().max(2) * 8) as u64,
                                    MTLResourceOptions::StorageModeShared,
                                );
                                encoder.set_buffer(6, Some(&table), 0);
                                for (bk, bv) in blocks {
                                    encoder.use_resource(&bk.buffer, MTLResourceUsage::Read);
                                    encoder.use_resource(&bv.buffer, MTLResourceUsage::Read);
                                }
                            }
                            // Tile kernels run one 32-thread simdgroup per (query, KV head, 8-head
                            // tile), times the slices when split. The others' group reduction
                            // assumes exactly 256 threads per group: one group per (query, head,
                            // slice) when split, per (query, KV head) for grouped heads, otherwise
                            // per (query, head).
                            let slices = p[4].div_ceil(256);
                            let (groups, threads) = if attention_tile(p[3]) {
                                let items = p[0] * p[2] * (p[1] / p[2]).div_ceil(8);
                                (
                                    if partial.is_some() {
                                        items * slices
                                    } else {
                                        items
                                    },
                                    32,
                                )
                            } else if partial.is_some() {
                                (p[0] * p[1] * slices, 256)
                            } else if p[1] / p[2] <= 8 {
                                (p[0] * p[2], 256)
                            } else {
                                (p[0] * p[1], 256)
                            };
                            encoder.dispatch_thread_groups(
                                MTLSize::new(groups as u64, 1, 1),
                                MTLSize::new(threads, 1, 1),
                            );
                            if let Some(partial) = partial {
                                let scope: u64 = 1; // MTLBarrierScopeBuffers
                                let _: () =
                                    unsafe { msg_send![encoder, memoryBarrierWithScope: scope] };
                                encoder.set_compute_pipeline_state(combine.as_ref()?);
                                encoder.set_buffer(0, Some(partial), 0);
                                encoder.set_buffer(1, Some(&positions.buffer), 0);
                                encoder.set_buffer(2, Some(&output), 0);
                                encoder.set_bytes(3, 24, params.as_ptr() as *const c_void);
                                encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                            }
                        }
                        Op::Rope(_, tokens, heads, pairs) => {
                            let params = [tokens as u32, heads as u32, pairs as u32];
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&output), 0);
                            encoder.set_bytes(3, 12, params.as_ptr() as *const c_void);
                            encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                        }
                        Op::Strided(p) => {
                            encoder.set_buffer(1, Some(&output), 0);
                            encoder.set_bytes(2, (p.len() * 4) as u64, p.as_ptr() as *const c_void);
                            encoder.set_bytes(3, 4, &count as *const u32 as *const c_void);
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
                        Op::MatmulF16T(_, tokens, k, n) | Op::MatmulF32T(_, tokens, k, n) => {
                            let params = [tokens as u32, k as u32, n as u32];
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&output), 0);
                            encoder.set_bytes(3, 12, params.as_ptr() as *const c_void);
                            // One SIMD group per output, eight per 256-thread group.
                            encoder.dispatch_thread_groups(
                                MTLSize::new((tokens * n).div_ceil(8) as u64, 1, 1),
                                MTLSize::new(256, 1, 1),
                            );
                        }
                        Op::Gptq(_, scales, biases, slots, p, list) => {
                            let mut params = [0u32; 7];
                            for (param, v) in params.iter_mut().zip(p) {
                                *param = v as u32;
                            }
                            params[6] = u32::from(!list.is_empty());
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&scales.buffer), 0);
                            encoder.set_buffer(3, Some(&output), 0);
                            encoder.set_bytes(4, 28, params.as_ptr() as *const c_void);
                            // The dense form never reads slots; bind the input so the slot is valid.
                            encoder.set_buffer(5, Some(&slots.unwrap_or(a).buffer), 0);
                            encoder.set_buffer(6, Some(status), status_offset);
                            if list.is_empty() {
                                encoder.set_buffer(7, Some(&a.buffer), 0);
                            } else {
                                // D047: each expert's qweight and scales device addresses; the
                                // kernel reaches those buffers only through this table.
                                // D052: affine entries add the biases address.
                                let table: Vec<u64> = list
                                    .iter()
                                    .flat_map(|(q, s, b)| {
                                        [q.buffer.gpu_address(), s.buffer.gpu_address()]
                                            .into_iter()
                                            .chain(b.map(|b| b.buffer.gpu_address()))
                                    })
                                    .collect();
                                let table = device.new_buffer_with_data(
                                    table.as_ptr() as *const c_void,
                                    (table.len() * 8) as u64,
                                    MTLResourceOptions::StorageModeShared,
                                );
                                encoder.set_buffer(7, Some(&table), 0);
                                for (q, s, b) in list {
                                    encoder.use_resource(&q.buffer, MTLResourceUsage::Read);
                                    encoder.use_resource(&s.buffer, MTLResourceUsage::Read);
                                    if let Some(b) = b {
                                        encoder.use_resource(&b.buffer, MTLResourceUsage::Read);
                                    }
                                }
                            }
                            // The GPTQ kernels never read buffer 8; bind scales so the slot is valid.
                            encoder.set_buffer(8, Some(&biases.unwrap_or(scales).buffer), 0);
                            // GPTQ: one 256-thread group per 16 outputs of a row (64 partial sums,
                            // 4 outputs per thread) when m is a multiple of 4, otherwise per 32 (8).
                            // Affine (D052): eight outputs per 64-thread group.
                            let rows = p[0] * p[3].max(1);
                            let per_group = if biases.is_some() {
                                8
                            } else if p[2] % 4 == 0 {
                                16
                            } else {
                                32
                            };
                            // Affine groups are two SIMD groups of four outputs each.
                            let threads = if biases.is_some() { 64 } else { 256 };
                            encoder.dispatch_thread_groups(
                                MTLSize::new((rows * p[2].div_ceil(per_group)) as u64, 1, 1),
                                MTLSize::new(threads, 1, 1),
                            );
                        }
                        Op::Topk(rows, width, k, indices) => {
                            let params = [rows as u32, width as u32, k as u32, u32::from(indices)];
                            encoder.set_buffer(1, Some(&output), 0);
                            encoder.set_bytes(2, 16, params.as_ptr() as *const c_void);
                            encoder.set_buffer(3, Some(status), status_offset);
                            // One 32-lane SIMD group per row up to 4,096 wide; otherwise the group
                            // reduction assumes exactly 256 threads per row.
                            encoder.dispatch_thread_groups(
                                MTLSize::new(rows as u64, 1, 1),
                                MTLSize::new(if width <= 4096 { 32 } else { 256 }, 1, 1),
                            );
                        }
                        Op::RmsNorm(_, rows, n, eps, half) => {
                            let params = [n as u32, eps, u32::from(half)];
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&output), 0);
                            encoder.set_bytes(3, 12, params.as_ptr() as *const c_void);
                            // The kernel's group reduction assumes exactly 256 threads per row.
                            encoder.dispatch_thread_groups(
                                MTLSize::new(rows as u64, 1, 1),
                                MTLSize::new(256, 1, 1),
                            );
                        }
                        Op::SiluMul(..) => {
                            encoder.set_buffer(1, Some(&b?.buffer), 0);
                            encoder.set_buffer(2, Some(&output), 0);
                            encoder.set_bytes(3, 4, &count as *const u32 as *const c_void);
                            encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
                        }
                    }
                    Some(())
                },
            )?;
            // The dispatch is queued; a failure here only drops its result.
            #[cfg(test)]
            if super::probe::FAIL.with(|flag| flag.replace(false)) {
                return None;
            }
            #[cfg(test)]
            super::probe::DISPATCHES.with(|count| count.set(count.get() + 1));
            merge_check(&mut checks, &fence, slot);
            Some(Self {
                buffer: output,
                len: bytes,
                checks,
                ready: OnceLock::new(),
            })
        }

        /// D046: waits for the device work that writes this buffer. The error is the one of the
        /// earliest failed dispatch in request order that this buffer depends on.
        pub(crate) fn ready(&self) -> Result<(), LanaError> {
            let outcome = *self.ready.get_or_init(|| {
                // Completing the newest batch completes the ones before it in the same wait.
                if let Some((fence, _)) = self.checks.iter().max_by_key(|(fence, _)| fence.seq) {
                    fence.finish();
                }
                // The earliest batch first, so its failure is the one reported.
                self.checks
                    .iter()
                    .try_for_each(|(fence, slot)| fence.result(*slot))
            });
            if outcome.is_err() {
                // The caller reports it, so it is no longer unreported.
                super::reported();
            }
            outcome
        }
    }

    /// D046: queued device work. One command buffer and one compute encoder hold every queued
    /// dispatch, and each dispatch owns one 4-byte slot of the batch's status buffer. The
    /// encoder's default serial dispatch type runs dispatches in request order, so each one sees
    /// the outputs of the ones before it.
    struct Batch {
        command: CommandBuffer,
        encoder: ComputeCommandEncoder,
        status: Buffer,
        ops: usize,
        /// Committed to the device: no more dispatches; it runs while the CPU encodes the next.
        committed: bool,
        /// Buffers written by dispatches since the last barrier, by address.
        written: Vec<usize>,
        /// Memory charges of queued inputs and outputs, released when the batch completes.
        keep: Vec<Keep>,
    }

    impl Batch {
        fn commit(&mut self) {
            if !self.committed {
                self.encoder.end_encoding();
                self.command.commit();
                self.committed = true;
            }
        }
    }

    impl Drop for Batch {
        fn drop(&mut self) {
            // An encoder must end before release; a batch dropped unsubmitted never runs.
            if self.command.status() == MTLCommandBufferStatus::NotEnqueued {
                self.encoder.end_encoding();
            }
        }
    }

    /// One batch: open while dispatches are queued, then the status of each dispatch, or
    /// `Err` when the command buffer failed. The lock is held while encoding and while
    /// submitting, so a reader on another thread waits for the result.
    pub(crate) struct Fence {
        /// Creation order on its thread; the queue runs batches in this order.
        seq: u64,
        open: Mutex<Option<Batch>>,
        done: OnceLock<Result<Vec<u32>, ()>>,
    }

    impl Fence {
        /// Completes this batch and, first, every earlier batch this thread committed, so their
        /// memory charges are released in order.
        fn finish(&self) -> &Result<Vec<u32>, ()> {
            if let Some(done) = self.done.get() {
                return done;
            }
            // D046: one wait per blocking read; the batches before it complete in the same wait.
            let finished = self
                .open
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_some_and(|batch| {
                    batch.committed
                        && matches!(
                            batch.command.status(),
                            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                        )
                });
            if !finished {
                super::totals::add(&super::totals::WAITS, 1);
            }
            loop {
                let earlier = COMMITTED.with(|c| {
                    let mut c = c.borrow_mut();
                    match c.front() {
                        Some(front) if front.seq < self.seq => c.pop_front(),
                        _ => None,
                    }
                });
                match earlier {
                    Some(fence) => {
                        fence.complete();
                    }
                    None => break,
                }
            }
            self.complete()
        }

        fn complete(&self) -> &Result<Vec<u32>, ()> {
            if let Some(done) = self.done.get() {
                return done;
            }
            let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(batch) = open.take() {
                let result = submit(batch);
                if let Some(error) = first_error(&result, usize::MAX) {
                    super::note_failure(error);
                }
                let _ = self.done.set(result);
            }
            drop(open);
            self.done.get().unwrap_or(&Err(()))
        }

        /// `Ok` when dispatches `0..=slot` all succeeded; waits for the batch first.
        fn result(&self, slot: usize) -> Result<(), LanaError> {
            match first_error(self.finish(), slot) {
                Some(error) => Err(error),
                None => Ok(()),
            }
        }

        /// Whether the batch already completed with dispatches `0..=slot` successful.
        fn passed(&self, slot: usize) -> bool {
            self.done
                .get()
                .is_some_and(|done| first_error(done, slot).is_none())
        }
    }

    /// The error of the earliest failed dispatch in `0..=slot`: an odd status is
    /// `InvalidParameters` (non-finite result, zero divisor, non-integer id), an even nonzero one
    /// `Key` (id out of range), and a failed command buffer `UnsupportedOperation`.
    fn first_error(done: &Result<Vec<u32>, ()>, slot: usize) -> Option<LanaError> {
        let Ok(statuses) = done else {
            return Some(LanaError::UnsupportedOperation);
        };
        let code = statuses
            .iter()
            .take(slot.saturating_add(1))
            .find(|c| **c != 0)?;
        Some(if code & 1 == 0 {
            LanaError::Key
        } else {
            LanaError::InvalidParameters
        })
    }

    fn submit(mut batch: Batch) -> Result<Vec<u32>, ()> {
        batch.commit();
        if !completed(&batch.command) {
            return Err(());
        }
        super::totals::add(&super::totals::DISPATCHES, batch.ops as u64);
        let words =
            unsafe { std::slice::from_raw_parts(batch.status.contents() as *const u32, batch.ops) };
        Ok(words.to_vec())
    }

    /// Status slots per batch. A full batch is committed without waiting, so the device runs it
    /// while the CPU encodes the next.
    const BATCH_OPS: usize = 64;

    static FENCES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    thread_local! {
        // One queue per thread, created on first use; a failed creation is retried next time.
        static QUEUE: std::cell::RefCell<Option<CommandQueue>> = const { std::cell::RefCell::new(None) };
        static OPEN: std::cell::RefCell<Option<Arc<Fence>>> = const { std::cell::RefCell::new(None) };
        /// Batches this thread committed and nobody has completed yet, oldest first.
        static COMMITTED: std::cell::RefCell<std::collections::VecDeque<Arc<Fence>>> =
            const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    }

    fn open_batch(device: &DeviceRef) -> Option<Batch> {
        let zeros = [0u32; BATCH_OPS];
        let status = unsafe {
            checked_buffer(
                device,
                (BATCH_OPS * 4) as u64,
                zeros.as_ptr() as *const c_void,
            )
        }?;
        #[cfg(test)]
        super::probe::ALLOCATIONS.with(|v| v.set(v.get() + 1));
        let queue = QUEUE.with(|q| {
            let mut q = q.borrow_mut();
            if q.is_none() {
                *q = Some(checked_queue(device)?);
            }
            q.clone()
        })?;
        let command = checked_command(&queue)?.to_owned();
        let encoder = checked_encoder(&command)?.to_owned();
        Some(Batch {
            command,
            encoder,
            status,
            ops: 0,
            committed: false,
            written: Vec::new(),
            keep: Vec::new(),
        })
    }

    /// Encodes one dispatch into this thread's open batch, opening one when none is open or the
    /// open one was submitted or is full. `None` when a Metal object cannot be created or
    /// `encode` rejects; nothing is then queued.
    // The binding's msg_send! expands a cfg the crate does not declare.
    #[allow(unexpected_cfgs)]
    fn enqueue(
        device: &DeviceRef,
        keep: Vec<Keep>,
        reads: &[&BufferRef],
        writes: &BufferRef,
        encode: impl FnOnce(&ComputeCommandEncoderRef, &BufferRef, u64) -> Option<()>,
    ) -> Option<(Arc<Fence>, usize)> {
        let mut current = OPEN.with(|open| open.borrow().clone());
        if let Some(fence) = &current {
            let mut open = fence.open.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(batch) = open.as_mut().filter(|batch| batch.ops == BATCH_OPS) {
                batch.commit();
                drop(open);
                COMMITTED.with(|c| c.borrow_mut().push_back(fence.clone()));
                current = None;
            }
        }
        let fence = match current {
            Some(fence) if fence.done.get().is_none() => fence,
            _ => {
                let fence = Arc::new(Fence {
                    seq: FENCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                    open: Mutex::new(Some(open_batch(device)?)),
                    done: OnceLock::new(),
                });
                OPEN.with(|open| *open.borrow_mut() = Some(fence.clone()));
                fence
            }
        };
        let mut open = fence.open.lock().unwrap_or_else(|e| e.into_inner());
        // Another thread submitted this batch since it was looked up: start a new one.
        let Some(batch) = open.as_mut().filter(|batch| !batch.committed) else {
            drop(open);
            OPEN.with(|open| *open.borrow_mut() = None);
            return enqueue(device, keep, reads, writes, encode);
        };
        let slot = batch.ops;
        // Results are fresh buffers and inputs never change, so the only hazard is reading a
        // buffer an earlier dispatch in this batch wrote; status slots are distinct per dispatch.
        if reads
            .iter()
            .any(|r| batch.written.contains(&(r.as_ptr() as usize)))
        {
            let scope: u64 = 1; // MTLBarrierScopeBuffers
            let _: () = unsafe { msg_send![&*batch.encoder, memoryBarrierWithScope: scope] };
            batch.written.clear();
        }
        encode(&batch.encoder, &batch.status, (slot * 4) as u64)?;
        batch.written.push(writes.as_ptr() as usize);
        batch.ops += 1;
        batch.keep.extend(keep);
        drop(open);
        Some((fence, slot))
    }

    /// Submits this thread's open batch and waits for it and every batch committed before it.
    pub(crate) fn flush() {
        if let Some(fence) = OPEN.with(|open| open.borrow_mut().take()) {
            fence.finish();
        }
        while let Some(fence) = COMMITTED.with(|c| c.borrow_mut().pop_front()) {
            fence.complete();
        }
    }

    /// Adds a dependency on dispatches `0..=slot` of `fence`, keeping one entry per batch (the
    /// later slot covers the earlier) and dropping batches that already completed successfully.
    fn merge_check(checks: &mut Vec<(Arc<Fence>, usize)>, fence: &Arc<Fence>, slot: usize) {
        if fence.passed(slot) {
            return;
        }
        match checks.iter_mut().find(|(f, _)| Arc::ptr_eq(f, fence)) {
            Some(entry) => entry.1 = entry.1.max(slot),
            None => checks.push((fence.clone(), slot)),
        }
    }

    /// The inputs a dispatch reads.
    fn op_inputs<'a>(a: &'a ResidentBuffer, op: &Op<'a>) -> Vec<&'a ResidentBuffer> {
        let mut inputs = vec![a];
        match *op {
            Op::Matmul(b, ..)
            | Op::Binary(b, _)
            | Op::Gather(b, ..)
            | Op::Rope(b, ..)
            | Op::Concat(b, ..)
            | Op::MatmulF16T(b, ..)
            | Op::MatmulF32T(b, ..)
            | Op::RmsNorm(b, ..)
            | Op::SiluMul(b, _) => inputs.push(b),
            Op::Attention(k, v, positions, .., blocks) => {
                inputs.extend([k, v, positions]);
                inputs.extend(blocks.iter().skip(1).flat_map(|&(bk, bv)| [bk, bv]));
            }
            Op::Gptq(qweight, scales, biases, slots, _, list) => {
                inputs.extend([qweight, scales]);
                inputs.extend(biases);
                inputs.extend(slots);
                for &(q, s, b) in list.iter().skip(1) {
                    inputs.extend([q, s]);
                    inputs.extend(b);
                }
            }
            Op::Unary(..)
            | Op::Reduce(..)
            | Op::CastF16(_)
            | Op::CastF32F16(_)
            | Op::Topk(..)
            | Op::Strided(_) => {}
        }
        inputs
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

#[cfg(target_os = "linux")]
#[path = "cuda.rs"]
mod imp;

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod imp {
    #[derive(Debug)]
    pub struct ResidentBuffer {}
    impl ResidentBuffer {
        pub fn new(_: &[u8]) -> Option<Self> {
            None
        }
        pub(crate) fn read_file(
            _: &std::fs::File,
            _: u64,
            _: usize,
        ) -> Option<std::io::Result<Self>> {
            None
        }
        pub(crate) fn len(&self) -> usize {
            unreachable!("Metal unavailable")
        }
        pub(crate) fn bytes(&self) -> &[u8] {
            unreachable!("Metal unavailable")
        }
        pub(crate) fn compute(_: &Self, _: super::Op<'_>, _: Vec<super::Keep>) -> Option<Self> {
            None
        }
        pub(crate) fn ready(&self) -> Result<(), lana_bytecode::LanaError> {
            Ok(())
        }
    }
    pub fn available() -> bool {
        false
    }

    pub fn limits() -> Option<[u64; 3]> {
        None
    }

    pub(crate) fn flush() {}
}

pub(crate) use imp::flush;
pub use imp::ResidentBuffer;

/// A memory charge held by queued device work until it completes (D046).
pub(crate) type Keep = std::sync::Arc<dyn std::any::Any + Send + Sync>;

thread_local! {
    /// D046: the first failure read on this thread, reported after the reading instruction.
    static READ_FAILURE: std::cell::Cell<Option<lana_bytecode::LanaError>> = const { std::cell::Cell::new(None) };
    /// The first failure in a batch completed on this thread and not yet reported; reported
    /// before an instruction with an outside effect.
    static UNREPORTED: std::cell::Cell<Option<lana_bytecode::LanaError>> = const { std::cell::Cell::new(None) };
}

// Without Metal no batch fails.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn defer(error: lana_bytecode::LanaError) {
    READ_FAILURE.with(|cell| {
        if cell.get().is_none() {
            cell.set(Some(error));
        }
    });
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn note_failure(error: lana_bytecode::LanaError) {
    UNREPORTED.with(|cell| {
        if cell.get().is_none() {
            cell.set(Some(error));
        }
    });
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn reported() {
    UNREPORTED.with(|cell| cell.set(None));
}

/// D046: the failure a device read on this thread observed during the last instruction.
pub fn take_read_failure() -> Option<lana_bytecode::LanaError> {
    let error = READ_FAILURE.with(|cell| cell.take());
    if error.is_some() {
        UNREPORTED.with(|cell| cell.set(None));
    }
    error
}

/// D046: before an instruction with an outside effect, submits this thread's queued device work
/// and returns the first failure not yet reported, so no failed result is acted on unseen.
pub fn settle() -> Option<lana_bytecode::LanaError> {
    imp::flush();
    READ_FAILURE.with(|cell| cell.take());
    UNREPORTED.with(|cell| cell.take())
}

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
    /// D042 attention: `(k, v, positions, f16 k/v, [tokens, heads, kv_heads, d, keys], blocks)`,
    /// `d <= 256`. A nonempty block list (D049) holds the keys and values in order, every block
    /// but the last a multiple of 256 rows, and the first two fields are its first entry.
    Attention(
        &'a ResidentBuffer,
        &'a ResidentBuffer,
        &'a ResidentBuffer,
        bool,
        [usize; 5],
        &'a [(&'a ResidentBuffer, &'a ResidentBuffer)],
    ),
    /// D042 rope: `(table, tokens, heads, pairs)` with a host-built f32 (cos, sin) table.
    Rope(&'a ResidentBuffer, usize, usize, usize),
    /// D042 concat: `(b, outer, a_words, b_words)` in 16-bit words per outer index.
    Concat(&'a ResidentBuffer, usize, usize, usize),
    /// f32 `[tokens, k]` times the transpose of a row-major f16 `[n, k]` weight: `(weight, tokens, k, n)`.
    MatmulF16T(&'a ResidentBuffer, usize, usize, usize),
    /// D056: the same with a row-major f32 `[n, k]` weight.
    MatmulF32T(&'a ResidentBuffer, usize, usize, usize),
    /// D039 GPTQ matmul of f32 `[tokens, n]` by `qweight` u32 `[experts, n/8, m]` and `scales`
    /// f16 `[experts, n/128, m]`, with `[tokens, n, m, k, experts, per_slot]`. `k = 0` is the dense
    /// form (one expert, no slots); otherwise f32 `slots` `[tokens, k]` pick the expert of each row.
    /// `per_slot = 1` (D043) reads x as `[tokens, k, n]`, one input row per output row.
    /// A nonempty list (D047) holds each expert's `[n/8, m]` qweight and `[n/128, m]` scales
    /// buffers instead of the stacked form, and the first two fields are its first entry.
    /// With biases (D052), `(w, scales, biases, ...)` are affine in MLX's layout: u32
    /// `[experts, m, n/8]` and bf16 `[experts, m, n/64]`, and each list entry carries its biases.
    Gptq(
        &'a ResidentBuffer,
        &'a ResidentBuffer,
        Option<&'a ResidentBuffer>,
        Option<&'a ResidentBuffer>,
        [usize; 6],
        &'a [(
            &'a ResidentBuffer,
            &'a ResidentBuffer,
            Option<&'a ResidentBuffer>,
        )],
    ),
    /// D043 topk over the last axis of f32 `[rows, width]`: `(rows, width, k, indices)` writes
    /// the selected values, or their positions as f32 when `indices` is true.
    Topk(usize, usize, usize, bool),
    /// D046 rms_norm of f32 `[rows, n]`: `(weight, rows, n, eps f32 bits, f16 weight)`.
    RmsNorm(&'a ResidentBuffer, usize, usize, u32, bool),
    /// D046 silu_mul: `(u, n)` with `g` the first operand.
    SiluMul(&'a ResidentBuffer, usize),
    /// D053 strided copy of a view of the first operand into a contiguous buffer:
    /// `[words per element, ndim, offset, shape.., strides..]` in elements.
    Strided(&'a [u32]),
}

/// Largest split-attention partial buffer: calls whose partials would exceed it (long prompts,
/// which already have many rows to run in parallel) walk the slices in one group per row.
const ATTENTION_SPLIT_BYTES: usize = 16 << 20;

/// D051: head sizes the matrix-unit attention kernels are built for.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn attention_tile(d: usize) -> bool {
    matches!(d, 64 | 128 | 256)
}

impl Op<'_> {
    /// Device scratch the dispatch allocates besides its output, charged like the output. Only
    /// attention over more than one 256-key slice splits, with `[m, z, a[0..d]]` per (row, slice).
    pub(crate) fn scratch_bytes(&self) -> usize {
        let Op::Attention(_, _, _, _, [tokens, heads, _, d, keys], _) = *self else {
            return 0;
        };
        let slices = keys.div_ceil(256);
        let bytes = tokens
            .checked_mul(heads)
            .and_then(|rows| rows.checked_mul(slices))
            .and_then(|groups| groups.checked_mul(d + 2))
            .and_then(|floats| floats.checked_mul(4));
        match bytes {
            Some(bytes) if slices > 1 && bytes <= ATTENTION_SPLIT_BYTES => bytes,
            _ => 0,
        }
    }
}

pub fn metal_available() -> bool {
    imp::available()
}

/// D058: this build's GPU backend, as `device(t)` reports it and as `to_device` accepts it besides
/// `"gpu"`: Metal on macOS, CUDA elsewhere.
pub fn backend_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cuda"
    }
}

/// D058: the device a name selects. `"gpu"` and this build's backend name select the GPU; the
/// other backend's name is a GPU this build does not have.
pub(crate) fn parse_device(
    name: &str,
) -> Result<crate::value::TensorDevice, lana_bytecode::LanaError> {
    match name {
        "cpu" => Ok(crate::value::TensorDevice::Cpu),
        "gpu" => Ok(crate::value::TensorDevice::Metal),
        _ if name == backend_name() => Ok(crate::value::TensorDevice::Metal),
        "metal" | "cuda" => Err(lana_bytecode::LanaError::UnsupportedOperation),
        _ => Err(lana_bytecode::LanaError::InvalidParameters),
    }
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
