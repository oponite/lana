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
        pub(crate) fn compute(a: &Self, op: Op<'_>) -> Option<Self> {
            let (device, _) = pipeline()?;
            let count = match op {
                Op::Matmul(_, m, _, n) => m.checked_mul(n)?,
                Op::Unary(_, n) => n,
                Op::Reduce(code, rows, k) => {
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
                Op::CastF16(n) => n,
                Op::MatmulF16T(_, tokens, _, n) => tokens.checked_mul(n)?,
                Op::Gptq(_, _, _, [tokens, _, m, k, _]) => {
                    tokens.checked_mul(k.max(1))?.checked_mul(m)?
                }
            };
            // Gather counts 16-bit words; every other output is f32.
            let unit = if matches!(op, Op::Gather(..)) { 2 } else { 4 };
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
                Op::Reduce(code, rows, k) => {
                    if code > 4
                        || k > u32::MAX as usize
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
                Op::Gptq(qweight, scales, slots, [tokens, n, m, k, experts]) => {
                    // The kernel indexes with u32, so every buffer stays below 2^32 elements;
                    // slot rows stay below 2^30 for the status priority, experts exact in f32.
                    let words = experts.checked_mul(n / 8)?.checked_mul(m)?;
                    if n % 128 != 0
                        || (k == 0) != slots.is_none()
                        || (k == 0 && experts != 1)
                        || experts > 1 << 24
                        || tokens.checked_mul(k)? >= 1 << 30
                        || tokens.checked_mul(n)? > u32::MAX as usize
                        || words > u32::MAX as usize
                        || a.len != tokens.checked_mul(n)?.checked_mul(4)?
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
            };
            let function = library(device)?.get_function(name, None).ok()?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .ok()?;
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
                Op::Reduce(code, rows, k) => {
                    let params = [code, k as u32];
                    encoder.set_buffer(1, Some(&output), 0);
                    encoder.set_bytes(2, 8, params.as_ptr() as *const c_void);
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
                Op::CastF16(_) => {
                    encoder.set_buffer(1, Some(&output), 0);
                    encoder.set_bytes(2, 4, &count as *const u32 as *const c_void);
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
                    encoder.set_bytes(4, 20, params.as_ptr() as *const c_void);
                    // The dense form never reads slots; bind the input so the slot is valid.
                    encoder.set_buffer(5, Some(&slots.unwrap_or(a).buffer), 0);
                    encoder.set_buffer(6, Some(&status), 0);
                    encoder.dispatch_thread_groups(linear, MTLSize::new(256, 1, 1));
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

    pub fn sgemm(m: usize, k: usize, n: usize, a: *const f32, b: *const f32, c: *mut f32) -> bool {
        if m == 0 || n == 0 {
            return true; // nothing to write
        }
        if m > u32::MAX as usize || k > u32::MAX as usize || n > u32::MAX as usize {
            return false;
        }
        let Some((device, pipeline)) = pipeline() else {
            return false;
        };
        let Some(queue) = checked_queue(device) else {
            return false;
        };
        let a_bytes = (m * k * std::mem::size_of::<f32>()) as u64;
        let b_bytes = (k * n * std::mem::size_of::<f32>()) as u64;
        let c_bytes = (m * n * std::mem::size_of::<f32>()) as u64;
        let dims: [u32; 3] = [m as u32, k as u32, n as u32];
        let Some(buf_a) = (unsafe {
            checked_buffer(
                device,
                a_bytes.max(4),
                if a_bytes == 0 {
                    std::ptr::null()
                } else {
                    a as *const c_void
                },
            )
        }) else {
            return false;
        };
        let Some(buf_b) = (unsafe {
            checked_buffer(
                device,
                b_bytes.max(4),
                if b_bytes == 0 {
                    std::ptr::null()
                } else {
                    b as *const c_void
                },
            )
        }) else {
            return false;
        };
        let Some(buf_c) = (unsafe { checked_buffer(device, c_bytes.max(4), std::ptr::null()) })
        else {
            return false;
        };
        let Some(buf_dims) = (unsafe {
            checked_buffer(
                device,
                std::mem::size_of_val(&dims) as u64,
                dims.as_ptr() as *const c_void,
            )
        }) else {
            return false;
        };

        let Some(command_buffer) = checked_command(&queue) else {
            return false;
        };
        let Some(encoder) = checked_encoder(command_buffer) else {
            return false;
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&buf_a), 0);
        encoder.set_buffer(1, Some(&buf_b), 0);
        encoder.set_buffer(2, Some(&buf_c), 0);
        encoder.set_buffer(3, Some(&buf_dims), 0);
        encoder.set_buffer(4, Some(&buf_dims), 4);
        encoder.set_buffer(5, Some(&buf_dims), 8);

        let threads = MTLSize::new(16, 16, 1);
        let groups = MTLSize::new(m.div_ceil(16) as u64, n.div_ceil(16) as u64, 1);
        encoder.dispatch_thread_groups(groups, threads);
        encoder.end_encoding();
        command_buffer.commit();
        if !completed(command_buffer) {
            return false;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(buf_c.contents() as *const f32, c, m * n);
        }
        true
    }

    pub fn available() -> bool {
        pipeline().is_some()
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
    pub fn sgemm(_: usize, _: usize, _: usize, _: *const f32, _: *const f32, _: *mut f32) -> bool {
        false
    }
    pub fn available() -> bool {
        false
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
    /// `tensor_reduce` code (0 sum, 1 mean, 2 max, 3 min) or 4 softmax over the last axis of `[rows, k]`.
    Reduce(u32, usize, usize),
    /// `[op, ndim, a_offset, b_offset, shape.., a_strides.., b_strides..]` in
    /// elements; op 0..=3 is add, sub, mul, div.
    Binary(&'a ResidentBuffer, &'a [u32]),
    /// Rows of a `[rows, words]` table of 16-bit words, selected by the f32 ids in the buffer.
    Gather(&'a ResidentBuffer, usize, usize),
    /// F16 to F32 conversion of `n` elements.
    CastF16(usize),
    /// f32 `[tokens, k]` times the transpose of a row-major f16 `[n, k]` weight: `(weight, tokens, k, n)`.
    MatmulF16T(&'a ResidentBuffer, usize, usize, usize),
    /// D039 GPTQ matmul of f32 `[tokens, n]` by `qweight` u32 `[experts, n/8, m]` and `scales`
    /// f16 `[experts, n/128, m]`, with `[tokens, n, m, k, experts]`. `k = 0` is the dense form
    /// (one expert, no slots); otherwise f32 `slots` `[tokens, k]` pick the expert of each row.
    Gptq(
        &'a ResidentBuffer,
        &'a ResidentBuffer,
        Option<&'a ResidentBuffer>,
        [usize; 5],
    ),
}

/// One row-major float32 general matrix multiply: `c = a . b` where `a` is
/// `m x k`, `b` is `k x n`, and `c` is `m x n`. Returns `false` when no Metal
/// device is available or a Metal call fails; the caller maps that to
/// `LanaError::UnsupportedOperation`.
pub fn metal_sgemm(
    m: usize,
    k: usize,
    n: usize,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
) -> bool {
    imp::sgemm(m, k, n, a, b, c)
}

pub fn metal_available() -> bool {
    imp::available()
}
