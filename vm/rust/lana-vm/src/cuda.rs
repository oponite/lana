//! D058: the CUDA backend, the same interface as the Metal one in metal.rs (`ResidentBuffer`,
//! `available`, `limits`, `flush`). The driver (`libcuda.so.1`) is loaded at run time, so a machine
//! without it reports the GPU unavailable; kernels come from PTX compiled by build.rs.
//!
//! Buffers are device memory. Data moves by explicit copies on a per-thread copy stream that never
//! waits for queued compute: uploads and file reads go in before `new`/`read_file` return (file
//! reads through a pinned staging buffer), and a CPU read copies the finished buffer back once.
//! Managed memory, used first, cost about 3 GB of page migration per real-model run (D058).
//! Allocations come from the device's stream-ordered pool: a free is queued on the compute stream
//! after the work already there, so it never waits for the device (cuMemFree would). Work
//! is queued on one compute stream for the process, so every dispatch sees the results of the ones
//! before it, from any thread. As on Metal (D046), a
//! batch of up to 64 dispatches shares a status buffer; a batch is closed by recording an event, and
//! a read waits for the event of the newest batch it depends on.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use lana_bytecode::LanaError;

use super::{Keep, Op};

type CuResult = i32;
type CuDevice = i32;
type CuPtr = u64;
type Handle = *mut c_void;

const SUCCESS: CuResult = 0;
const NOT_READY: CuResult = 600;
/// CU_STREAM_NON_BLOCKING: the stream never synchronizes with the legacy default stream.
const STREAM_NON_BLOCKING: u32 = 1;
/// CUmemPool_attribute values.
const POOL_RELEASE_THRESHOLD: i32 = 4;
const POOL_RESERVED_CURRENT: i32 = 5;
const POOL_USED_CURRENT: i32 = 7;
/// File reads stage through a pinned buffer of this size per thread.
const STAGE_BYTES: usize = 8 << 20;
const EVENT_DISABLE_TIMING: u32 = 2;
const BATCH_OPS: usize = 64;

static PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lana_kernels.ptx"));

/// The driver entry points Lana uses, loaded once.
struct Api {
    _lib: libloading::Library,
    ctx_set_current: unsafe extern "C" fn(Handle) -> CuResult,
    module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const i8) -> CuResult,
    mem_alloc: unsafe extern "C" fn(*mut CuPtr, usize, Handle) -> CuResult,
    mem_alloc_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> CuResult,
    memcpy_htod: unsafe extern "C" fn(CuPtr, *const c_void, usize, Handle) -> CuResult,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuPtr, usize, Handle) -> CuResult,
    stream_create: unsafe extern "C" fn(*mut Handle, u32) -> CuResult,
    stream_synchronize: unsafe extern "C" fn(Handle) -> CuResult,
    mem_free: unsafe extern "C" fn(CuPtr, Handle) -> CuResult,
    pool_get_attribute: unsafe extern "C" fn(Handle, i32, *mut c_void) -> CuResult,
    mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    launch: unsafe extern "C" fn(
        Handle,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    event_create: unsafe extern "C" fn(*mut Handle, u32) -> CuResult,
    event_record: unsafe extern "C" fn(Handle, Handle) -> CuResult,
    event_query: unsafe extern "C" fn(Handle) -> CuResult,
    event_synchronize: unsafe extern "C" fn(Handle) -> CuResult,
    event_destroy: unsafe extern "C" fn(Handle) -> CuResult,
}

/// The process's CUDA context, module, and stream.
struct Driver {
    api: Api,
    ctx: Handle,
    module: Handle,
    stream: Handle,
    pool: Handle,
    total: usize,
    functions: Mutex<std::collections::HashMap<&'static str, usize>>,
}

// The handles are owned by the driver, which allows their use from any thread once the context is
// current there (`current`).
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

fn driver() -> Option<&'static Driver> {
    static DRIVER: OnceLock<Option<Driver>> = OnceLock::new();
    DRIVER.get_or_init(|| unsafe { open() }).as_ref()
}

unsafe fn open() -> Option<Driver> {
    if PTX.is_empty() {
        return None;
    }
    let lib = libloading::Library::new("libcuda.so.1").ok()?;
    macro_rules! sym {
        ($name:literal) => {
            *lib.get(concat!($name, "\0").as_bytes()).ok()?
        };
    }
    let init: unsafe extern "C" fn(u32) -> CuResult = sym!("cuInit");
    let device_get: unsafe extern "C" fn(*mut CuDevice, i32) -> CuResult = sym!("cuDeviceGet");
    let retain: unsafe extern "C" fn(*mut Handle, CuDevice) -> CuResult =
        sym!("cuDevicePrimaryCtxRetain");
    let module_load: unsafe extern "C" fn(*mut Handle, *const c_void) -> CuResult =
        sym!("cuModuleLoadData");
    let total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult =
        sym!("cuDeviceTotalMem_v2");
    let default_pool: unsafe extern "C" fn(*mut Handle, CuDevice) -> CuResult =
        sym!("cuDeviceGetDefaultMemPool");
    let pool_set: unsafe extern "C" fn(Handle, i32, *mut c_void) -> CuResult =
        sym!("cuMemPoolSetAttribute");
    let api = Api {
        ctx_set_current: sym!("cuCtxSetCurrent"),
        module_get_function: sym!("cuModuleGetFunction"),
        mem_alloc: sym!("cuMemAllocAsync"),
        mem_alloc_host: sym!("cuMemAllocHost_v2"),
        memcpy_htod: sym!("cuMemcpyHtoDAsync_v2"),
        memcpy_dtoh: sym!("cuMemcpyDtoHAsync_v2"),
        stream_create: sym!("cuStreamCreate"),
        stream_synchronize: sym!("cuStreamSynchronize"),
        mem_free: sym!("cuMemFreeAsync"),
        pool_get_attribute: sym!("cuMemPoolGetAttribute"),
        mem_get_info: sym!("cuMemGetInfo_v2"),
        launch: sym!("cuLaunchKernel"),
        event_create: sym!("cuEventCreate"),
        event_record: sym!("cuEventRecord"),
        event_query: sym!("cuEventQuery"),
        event_synchronize: sym!("cuEventSynchronize"),
        event_destroy: sym!("cuEventDestroy_v2"),
        _lib: lib,
    };
    let mut device = 0;
    let mut ctx = std::ptr::null_mut();
    let mut module = std::ptr::null_mut();
    let mut stream = std::ptr::null_mut();
    let mut total = 0usize;
    if init(0) != SUCCESS
        || device_get(&mut device, 0) != SUCCESS
        || retain(&mut ctx, device) != SUCCESS
        || (api.ctx_set_current)(ctx) != SUCCESS
        || total_mem(&mut total, device) != SUCCESS
    {
        return None;
    }
    // The pool keeps freed memory for reuse instead of returning it at every synchronization;
    // `limits` counts what it holds unused as free.
    let mut pool = std::ptr::null_mut();
    let mut keep_all = u64::MAX;
    if default_pool(&mut pool, device) != SUCCESS
        || pool_set(
            pool,
            POOL_RELEASE_THRESHOLD,
            &mut keep_all as *mut u64 as *mut c_void,
        ) != SUCCESS
    {
        return None;
    }
    // The PTX must be NUL-terminated for cuModuleLoadData.
    let mut ptx = PTX.to_vec();
    ptx.push(0);
    if module_load(&mut module, ptx.as_ptr() as *const c_void) != SUCCESS
        || (api.stream_create)(&mut stream, STREAM_NON_BLOCKING) != SUCCESS
    {
        return None;
    }
    Some(Driver {
        api,
        ctx,
        module,
        stream,
        pool,
        total,
        functions: Mutex::new(std::collections::HashMap::new()),
    })
}

/// The driver with its context current on this thread.
fn current() -> Option<&'static Driver> {
    thread_local! {
        static CURRENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    let d = driver()?;
    if !CURRENT.with(|c| c.get()) {
        if unsafe { (d.api.ctx_set_current)(d.ctx) } != SUCCESS {
            return None;
        }
        CURRENT.with(|c| c.set(true));
    }
    Some(d)
}

impl Driver {
    fn function(&self, name: &'static str) -> Option<Handle> {
        let mut functions = self.functions.lock().unwrap();
        if let Some(&f) = functions.get(name) {
            return Some(f as Handle);
        }
        let mut f = std::ptr::null_mut();
        let cname = std::ffi::CString::new(name).ok()?;
        if unsafe { (self.api.module_get_function)(&mut f, self.module, cname.as_ptr()) } != SUCCESS
        {
            return None;
        }
        functions.insert(name, f as usize);
        Some(f)
    }

    /// Device memory of at least 4 bytes, usable in `stream`'s order (elsewhere once that stream
    /// is synchronized); `None` when the device cannot allocate.
    fn alloc(&self, len: usize, stream: Handle) -> Option<CuPtr> {
        #[cfg(test)]
        if super::probe::FAIL_ALLOCATION.with(|remaining| {
            let n = remaining.get();
            if n > 0 {
                remaining.set(n - 1);
            }
            n == 1
        }) {
            return None;
        }
        let mut ptr = 0;
        let status = unsafe { (self.api.mem_alloc)(&mut ptr, len.max(4), stream) };
        (status == SUCCESS).then_some(ptr)
    }

    /// Device memory for `upload`: allocated in this thread's copy stream, which the upload then
    /// synchronizes.
    fn alloc_copied(&self, len: usize) -> Option<CuPtr> {
        self.alloc(len, copier(self)?.stream)
    }
}

/// This thread's copy stream and pinned staging buffer, made on first use. Copies wait only for
/// themselves, never for queued compute; a buffer copied in is complete before any later launch.
struct Copier {
    stream: Handle,
    stage: *mut u8,
}

fn copier(d: &Driver) -> Option<&'static Copier> {
    thread_local! {
        static COPIER: OnceLock<Option<&'static Copier>> = const { OnceLock::new() };
    }
    COPIER.with(|c| {
        *c.get_or_init(|| {
            let mut stream = std::ptr::null_mut();
            let mut stage = std::ptr::null_mut();
            if unsafe { (d.api.stream_create)(&mut stream, STREAM_NON_BLOCKING) } != SUCCESS
                || unsafe { (d.api.mem_alloc_host)(&mut stage, STAGE_BYTES) } != SUCCESS
            {
                return None;
            }
            // Kept for the thread's life; the readers (D055) and the VM thread live for the process.
            Some(&*Box::leak(Box::new(Copier {
                stream,
                stage: stage as *mut u8,
            })))
        })
    })
}

/// Copies `src` to device memory at `dst` and waits for the copy (and for any allocation queued
/// in the copy stream, even when `src` is empty).
fn upload(d: &Driver, dst: CuPtr, src: &[u8]) -> bool {
    let Some(c) = copier(d) else { return false };
    unsafe {
        (src.is_empty()
            || (d.api.memcpy_htod)(dst, src.as_ptr() as *const c_void, src.len(), c.stream)
                == SUCCESS)
            && (d.api.stream_synchronize)(c.stream) == SUCCESS
    }
}

/// Copies `dst.len()` bytes of device memory at `src` to `dst` and waits for the copy.
fn download(d: &Driver, dst: &mut [u8], src: CuPtr) -> bool {
    let Some(c) = copier(d) else { return false };
    dst.is_empty()
        || unsafe {
            (d.api.memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src, dst.len(), c.stream)
                == SUCCESS
                && (d.api.stream_synchronize)(c.stream) == SUCCESS
        }
}

pub struct ResidentBuffer {
    ptr: CuPtr,
    len: usize,
    /// D046: the queued dispatches whose failure makes this buffer unreadable, as the latest slot
    /// of each batch involved. Empty for uploads and file reads.
    checks: Vec<(Arc<Fence>, usize)>,
    ready: OnceLock<Result<(), LanaError>>,
    /// The contents, copied back on the first CPU read.
    host: OnceLock<Box<[u8]>>,
}

// The pointer is a device allocation owned by this value.
unsafe impl Send for ResidentBuffer {}
unsafe impl Sync for ResidentBuffer {}

impl std::fmt::Debug for ResidentBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResidentBuffer")
            .field("len", &self.len)
            .finish()
    }
}

impl Drop for ResidentBuffer {
    fn drop(&mut self) {
        // Queued work keeps every buffer it reads (D047) and the output's charge; the output itself
        // may be dropped before its dispatch completes, so its memory is freed only after the
        // queue drains past it.
        if let Some(d) = current() {
            release(d, self.ptr);
        }
    }
}

impl ResidentBuffer {
    pub fn new(bytes: &[u8]) -> Option<Self> {
        let d = current()?;
        let ptr = d.alloc_copied(bytes.len())?;
        if !upload(d, ptr, bytes) {
            release(d, ptr);
            return None;
        }
        #[cfg(test)]
        {
            super::probe::UPLOAD_BYTES.with(|v| v.set(v.get() + bytes.len()));
            super::probe::ALLOCATIONS.with(|v| v.set(v.get() + 1));
        }
        Some(Self {
            ptr,
            len: bytes.len(),
            checks: Vec::new(),
            ready: OnceLock::new(),
            host: OnceLock::new(),
        })
    }

    /// D047: reads `len` bytes of `file` from `offset` into new device memory.
    pub(crate) fn read_file(
        file: &std::fs::File,
        offset: u64,
        len: usize,
    ) -> Option<std::io::Result<Self>> {
        use std::os::unix::fs::FileExt;
        let d = current()?;
        let ptr = d.alloc_copied(len)?;
        let buffer = Self {
            ptr,
            len,
            checks: Vec::new(),
            ready: OnceLock::new(),
            host: OnceLock::new(),
        };
        // Disk to the pinned stage, then one DMA per chunk: no page faults and no CPU copy. The
        // empty upload first completes the allocation, so every exit can free it.
        let c = copier(d)?;
        if !upload(d, ptr, &[]) {
            return None;
        }
        let mut done = 0;
        while done < len {
            let n = (len - done).min(STAGE_BYTES);
            let stage = unsafe { std::slice::from_raw_parts_mut(c.stage, n) };
            if let Err(error) = file.read_exact_at(stage, offset + done as u64) {
                return Some(Err(error));
            }
            if !upload(d, ptr + done as u64, stage) {
                return None;
            }
            done += n;
        }
        #[cfg(test)]
        super::probe::ALLOCATIONS.with(|v| v.set(v.get() + 1));
        Some(Ok(buffer))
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
        self.host.get_or_init(|| {
            let mut host = vec![0u8; self.len].into_boxed_slice();
            if !current().is_some_and(|d| download(d, &mut host, self.ptr)) {
                // A failed copy reads as an unsupported operation, as a failed dispatch does.
                super::defer(LanaError::UnsupportedOperation);
            }
            host
        })
    }

    /// D046: waits for the device work that writes this buffer.
    pub(crate) fn ready(&self) -> Result<(), LanaError> {
        let outcome = *self.ready.get_or_init(|| {
            if let Some((fence, _)) = self.checks.iter().max_by_key(|(fence, _)| fence.seq) {
                finish(fence);
            }
            self.checks
                .iter()
                .try_for_each(|(fence, slot)| fence.result(*slot))
        });
        if outcome.is_err() {
            super::reported();
        }
        outcome
    }

    /// Queues one dispatch (D046) writing a new buffer; `None` when the operation is refused
    /// (the checks shared with Metal in metal.rs) or the device cannot run it.
    pub(crate) fn compute(a: &Self, op: Op<'_>, keep: Vec<Keep>) -> Option<Self> {
        let d = current()?;
        let (count, unit) = super::op_count(&op)?;
        let bytes = count.checked_mul(unit)?;
        let output = d.alloc(bytes, d.stream)?;
        let mut out = ResidentBuffer {
            ptr: output,
            len: bytes,
            checks: Vec::new(),
            ready: OnceLock::new(),
            host: OnceLock::new(),
        };
        let mut checks: Vec<(Arc<Fence>, usize)> = Vec::new();
        for input in super::op_inputs(a, &op) {
            for (fence, slot) in &input.checks {
                merge_check(&mut checks, fence, *slot);
            }
        }
        if count == 0 {
            out.checks = checks;
            return Some(out);
        }
        if count > u32::MAX as usize {
            return None;
        }
        let name = super::op_kernel(a, &op, count)?;
        // Split attention's partials and the D047/D049 address tables: device memory freed once
        // the batch completes.
        let scratch = op.scratch_bytes();
        let partial = if scratch > 0 {
            Some(d.alloc(scratch, d.stream)?)
        } else {
            None
        };
        let table = address_table(d, &op);
        let result =
            launches(d, name, a, &op, output, count as u32, partial, table).and_then(|launches| {
                enqueue(d, keep, |status| {
                    launches
                        .into_iter()
                        .all(|(function, mut args, grid, block)| {
                            if let Some(at) = args.status {
                                args.values[at] = Box::new([status]);
                            }
                            launch(d, function, grid, block, &mut args.pointers())
                        })
                })
            });
        for ptr in partial.into_iter().chain(table.flatten()) {
            release(d, ptr);
        }
        let (fence, slot) = result?;
        merge_check(&mut checks, &fence, slot);
        out.checks = checks;
        Some(out)
    }
}

/// Kernel arguments, each in its own allocation so its address is stable until the launch. A
/// value is stored in 8-byte words, little-endian, so pointers, u32s and `Params` all fit.
#[derive(Default)]
struct Args {
    values: Vec<Box<[u64]>>,
    /// Where the batch's status word goes, filled in when the dispatch is queued.
    status: Option<usize>,
}

impl Args {
    fn ptr(mut self, p: CuPtr) -> Self {
        self.values.push(Box::new([p]));
        self
    }

    fn u32(mut self, v: u32) -> Self {
        self.values.push(Box::new([v as u64]));
        self
    }

    fn status(mut self) -> Self {
        self.status = Some(self.values.len());
        self.ptr(0)
    }

    /// The kernels' `Params`: 100 u32 words by value.
    fn params(mut self, p: &[u32]) -> Option<Self> {
        if p.len() > 100 {
            return None;
        }
        let mut words = [0u64; 50];
        for (i, v) in p.iter().enumerate() {
            words[i / 2] |= (*v as u64) << (32 * (i % 2));
        }
        self.values.push(Box::new(words));
        Some(self)
    }

    fn pointers(&mut self) -> Vec<*mut c_void> {
        self.values
            .iter_mut()
            .map(|b| b.as_mut_ptr() as *mut c_void)
            .collect()
    }
}

/// D047/D049: the device addresses the kernel reaches listed buffers through, in a new
/// allocation. `None` when the operation needs no table; `Some(None)` when it could not be
/// allocated.
fn address_table(d: &Driver, op: &Op<'_>) -> Option<Option<CuPtr>> {
    let addresses: Vec<u64> = match *op {
        Op::Attention(_, _, _, half, p, blocks) if !blocks.is_empty() => {
            // Each 256-key slice's first key and value row.
            let row_bytes = (p[2] * p[3] * if half { 2 } else { 4 }) as u64;
            let mut table = Vec::new();
            for (bk, bv) in blocks {
                let rows = bk.len as u64 / row_bytes;
                for start in (0..rows).step_by(256) {
                    table.push(bk.ptr + start * row_bytes);
                    table.push(bv.ptr + start * row_bytes);
                }
            }
            table
        }
        Op::Gptq(.., list) if !list.is_empty() => list
            .iter()
            .flat_map(|(q, s, b)| [q.ptr, s.ptr].into_iter().chain(b.map(|b| b.ptr)))
            .collect(),
        _ => return None,
    };
    let Some(ptr) = d.alloc_copied(addresses.len() * 8) else {
        return Some(None);
    };
    let bytes: Vec<u8> = addresses.iter().flat_map(|a| a.to_le_bytes()).collect();
    if !upload(d, ptr, &bytes) {
        release(d, ptr);
        return Some(None);
    }
    Some(Some(ptr))
}

type Launch = (Handle, Args, (u32, u32, u32), (u32, u32, u32));

/// The kernel launches of one dispatch, in Metal's buffer order; `None` when a table it needs
/// was not allocated or its parameters do not fit.
#[allow(clippy::too_many_arguments)]
fn launches(
    d: &Driver,
    name: &'static str,
    a: &ResidentBuffer,
    op: &Op<'_>,
    output: CuPtr,
    n: u32,
    partial: Option<CuPtr>,
    table: Option<Option<CuPtr>>,
) -> Option<Vec<Launch>> {
    let function = d.function(name)?;
    let table = match table {
        Some(table) => table?,
        None => 0,
    };
    // 256-thread groups over `groups`, or one thread per output element.
    let groups = |args: Args, groups: usize, threads: u32| -> Option<Vec<Launch>> {
        Some(vec![(
            function,
            args,
            (u32::try_from(groups).ok()?, 1, 1),
            (threads, 1, 1),
        )])
    };
    let linear = |args: Args| groups(args, (n as usize).div_ceil(256), 256);
    let base = Args::default().ptr(a.ptr);
    match *op {
        Op::Matmul(b, m, k, nn) => {
            let args = base
                .ptr(b.ptr)
                .ptr(output)
                .u32(m as u32)
                .u32(k as u32)
                .u32(nn as u32);
            let grid = (
                u32::try_from(m.div_ceil(16)).ok()?,
                u32::try_from(nn.div_ceil(16)).ok()?,
                1,
            );
            Some(vec![(function, args, grid, (16, 16, 1))])
        }
        Op::Unary(code, _) => linear(base.ptr(output).u32(n).status().u32(code)),
        Op::Reduce(code, rows, k, inner) => {
            let args = base
                .ptr(output)
                .params(&[code, k as u32, inner as u32])?
                .status();
            if name == "resident_reduce_narrow" {
                groups(args.u32(rows as u32), rows.div_ceil(256), 256)
            } else {
                // The group reduction assumes exactly 256 threads per row.
                groups(args, rows, 256)
            }
        }
        Op::Binary(b, p) => linear(base.ptr(b.ptr).ptr(output).params(p)?.status().u32(n)),
        Op::Gather(ids, rows, words) => linear(
            base.ptr(ids.ptr)
                .ptr(output)
                .params(&[rows as u32, words as u32])?
                .status()
                .u32(n),
        ),
        Op::CastF16(_) | Op::CastF32F16(_) => linear(base.ptr(output).u32(n)),
        Op::Attention(k, v, positions, _, p, blocks) => {
            let params = [
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
                usize::from(!blocks.is_empty()),
            ]
            .map(|value| value as u32);
            let args = base
                .ptr(k.ptr)
                .ptr(v.ptr)
                .ptr(positions.ptr)
                .ptr(partial.unwrap_or(output))
                .params(&params)?
                .ptr(table);
            // One group per (query, head, slice) when split, per (query, KV head) for grouped
            // heads, otherwise per (query, head).
            let count = if partial.is_some() {
                p[0] * p[1] * p[4].div_ceil(256)
            } else if p[1] / p[2] <= 8 {
                p[0] * p[2]
            } else {
                p[0] * p[1]
            };
            let mut all = groups(args, count, 256)?;
            if let Some(partial) = partial {
                // The stream runs the combine after the split.
                let combine = Args::default()
                    .ptr(partial)
                    .ptr(positions.ptr)
                    .ptr(output)
                    .params(&params)?;
                all.push((
                    d.function("resident_attention_combine")?,
                    combine,
                    (n.div_ceil(256), 1, 1),
                    (256, 1, 1),
                ));
            }
            Some(all)
        }
        Op::Rope(t, tokens, heads, pairs) => linear(base.ptr(t.ptr).ptr(output).params(&[
            tokens as u32,
            heads as u32,
            pairs as u32,
        ])?),
        Op::Strided(p) => linear(base.ptr(output).params(p)?.u32(n)),
        Op::Concat(b, outer, a_words, b_words) => linear(
            base.ptr(b.ptr)
                .ptr(output)
                .params(&[outer as u32, a_words as u32, b_words as u32])?
                .u32(n),
        ),
        // One warp per output, eight per 256-thread group.
        Op::MatmulF16T(w, tokens, k, nn) | Op::MatmulF32T(w, tokens, k, nn) => groups(
            base.ptr(w.ptr)
                .ptr(output)
                .params(&[tokens as u32, k as u32, nn as u32])?,
            (tokens * nn).div_ceil(8),
            256,
        ),
        Op::Gptq(qweight, scales, biases, slots, p, list) => {
            let mut params = [0u32; 7];
            for (param, v) in params.iter_mut().zip(p) {
                *param = v as u32;
            }
            params[6] = u32::from(!list.is_empty());
            let args = base
                .ptr(qweight.ptr)
                .ptr(scales.ptr)
                .ptr(output)
                .params(&params)?
                // The dense form never reads slots.
                .ptr(slots.unwrap_or(a).ptr)
                .status()
                .ptr(table);
            let args = match biases {
                Some(b) => args.ptr(b.ptr),
                None => args,
            };
            // GPTQ: 16 outputs per 256-thread group when m is a multiple of 4, otherwise 32.
            // Affine (D052): 8 outputs per 64-thread group.
            let (per_group, threads) = match (biases.is_some(), p[2] % 4 == 0) {
                (true, _) => (8, 64),
                (false, true) => (16, 256),
                (false, false) => (32, 256),
            };
            groups(args, p[0] * p[3].max(1) * p[2].div_ceil(per_group), threads)
        }
        // One warp per row up to 4,096 wide; otherwise 256 threads per row.
        Op::Topk(rows, width, k, indices) => groups(
            base.ptr(output)
                .params(&[rows as u32, width as u32, k as u32, u32::from(indices)])?
                .status(),
            rows,
            if width <= 4096 { 32 } else { 256 },
        ),
        Op::RmsNorm(w, rows, nn, eps, half) => groups(
            base.ptr(w.ptr)
                .ptr(output)
                .params(&[nn as u32, eps, u32::from(half)])?,
            rows,
            256,
        ),
        Op::SiluMul(u, _) => linear(base.ptr(u.ptr).ptr(output).u32(n)),
    }
}

fn launch(
    d: &Driver,
    function: Handle,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &mut [*mut c_void],
) -> bool {
    let status = unsafe {
        (d.api.launch)(
            function,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            0,
            d.stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    status == SUCCESS
}

/// One batch of up to 64 dispatches: their status words, the event recorded after the last one
/// when the batch closes, and the charges kept until it completes.
pub(crate) struct Fence {
    seq: u64,
    status: CuPtr,
    state: Mutex<FenceState>,
    done: OnceLock<Result<Vec<u32>, ()>>,
}

struct FenceState {
    ops: usize,
    event: Option<Handle>,
    keep: Vec<Keep>,
}

unsafe impl Send for Fence {}
unsafe impl Sync for Fence {}

struct Queue {
    open: Option<Arc<Fence>>,
    closed: VecDeque<Arc<Fence>>,
    next: u64,
}

fn queue() -> &'static Mutex<Queue> {
    static QUEUE: OnceLock<Mutex<Queue>> = OnceLock::new();
    QUEUE.get_or_init(|| {
        Mutex::new(Queue {
            open: None,
            closed: VecDeque::new(),
            next: 0,
        })
    })
}

/// Closes a batch: records its event, after which no dispatch joins it.
fn close(d: &Driver, fence: &Fence) -> bool {
    let mut state = fence.state.lock().unwrap();
    if state.event.is_some() {
        return true;
    }
    let mut event = std::ptr::null_mut();
    if unsafe { (d.api.event_create)(&mut event, EVENT_DISABLE_TIMING) } != SUCCESS
        || unsafe { (d.api.event_record)(event, d.stream) } != SUCCESS
    {
        return false;
    }
    state.event = Some(event);
    true
}

/// Launches one dispatch in the open batch, opening one when none is open or it is full.
fn enqueue(
    d: &Driver,
    keep: Vec<Keep>,
    encode: impl FnOnce(CuPtr) -> bool,
) -> Option<(Arc<Fence>, usize)> {
    let mut q = queue().lock().unwrap();
    let full = q
        .open
        .as_ref()
        .is_some_and(|f| f.state.lock().unwrap().ops == BATCH_OPS);
    if full {
        let fence = q.open.take().expect("open batch");
        if !close(d, &fence) {
            return None;
        }
        q.closed.push_back(fence);
    }
    if q.open.is_none() {
        let status = d.alloc_copied(BATCH_OPS * 4)?;
        if !upload(d, status, &[0u8; BATCH_OPS * 4]) {
            release(d, status);
            return None;
        }
        let seq = q.next;
        q.next += 1;
        super::mark_active();
        q.open = Some(Arc::new(Fence {
            seq,
            status,
            state: Mutex::new(FenceState {
                ops: 0,
                event: None,
                keep: Vec::new(),
            }),
            done: OnceLock::new(),
        }));
    }
    let fence = q.open.clone().expect("open batch");
    let mut state = fence.state.lock().unwrap();
    let slot = state.ops;
    if !encode(fence.status + (slot * 4) as u64) {
        return None;
    }
    state.ops += 1;
    state.keep.extend(keep);
    drop(state);
    Some((fence, slot))
}

/// Completes `fence` and every batch closed before it, in order.
fn finish(fence: &Arc<Fence>) {
    if fence.done.get().is_some() {
        return;
    }
    let Some(d) = current() else {
        let _ = fence.done.set(Err(()));
        return;
    };
    let earlier: Vec<Arc<Fence>> = {
        let mut q = queue().lock().unwrap();
        if q.open.as_ref().is_some_and(|open| Arc::ptr_eq(open, fence)) {
            let open = q.open.take().expect("open batch");
            if !close(d, &open) {
                let _ = fence.done.set(Err(()));
                return;
            }
            q.closed.push_back(open);
        }
        let mut earlier = Vec::new();
        while q.closed.front().is_some_and(|f| f.seq <= fence.seq) {
            earlier.push(q.closed.pop_front().expect("closed batch"));
        }
        earlier
    };
    for f in &earlier {
        complete(d, f);
    }
    // Another thread may have taken this batch off the queue and be completing it.
    complete(d, fence);
}

/// Waits for `fence` and records its outcome, once: the state lock is held throughout, so another
/// thread completing the same batch waits and then finds it done.
fn complete(d: &Driver, fence: &Fence) {
    let mut state = fence.state.lock().unwrap();
    if fence.done.get().is_some() {
        return;
    }
    let result = match state.event {
        Some(event) => {
            if unsafe { (d.api.event_query)(event) } == NOT_READY {
                super::totals::add(&super::totals::WAITS, 1);
            }
            if unsafe { (d.api.event_synchronize)(event) } == SUCCESS {
                super::totals::add(&super::totals::DISPATCHES, state.ops as u64);
                let mut bytes = vec![0u8; state.ops * 4];
                if download(d, &mut bytes, fence.status) {
                    Ok(bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| u32::from_le_bytes(*w))
                        .collect())
                } else {
                    Err(())
                }
            } else {
                Err(())
            }
        }
        None => Err(()),
    };
    if let Some(error) = first_error(&result, usize::MAX) {
        super::note_failure(error);
    }
    let _ = fence.done.set(result);
    state.keep.clear();
    if let Some(event) = state.event.take() {
        unsafe { (d.api.event_destroy)(event) };
    }
    release(d, fence.status);
}

impl Fence {
    fn result(&self, slot: usize) -> Result<(), LanaError> {
        match first_error(self.done.get().unwrap_or(&Err(())), slot) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn passed(&self, slot: usize) -> bool {
        self.done
            .get()
            .is_some_and(|done| first_error(done, slot).is_none())
    }
}

/// Frees `ptr` in the compute stream's order: after every dispatch already queued, which may still
/// read it (D047), and without waiting for them.
fn release(d: &Driver, ptr: CuPtr) {
    unsafe { (d.api.mem_free)(ptr, d.stream) };
}

/// The error of the earliest failed dispatch in `0..=slot`, as on Metal.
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

fn merge_check(checks: &mut Vec<(Arc<Fence>, usize)>, fence: &Arc<Fence>, slot: usize) {
    if fence.passed(slot) {
        return;
    }
    match checks.iter_mut().find(|(f, _)| Arc::ptr_eq(f, fence)) {
        Some(entry) => entry.1 = entry.1.max(slot),
        None => checks.push((fence.clone(), slot)),
    }
}

/// Submits the open batch and waits for every queued batch.
pub(crate) fn flush() {
    let open = queue().lock().unwrap().open.clone();
    let last = open.or_else(|| queue().lock().unwrap().closed.back().cloned());
    if let Some(fence) = last {
        finish(&fence);
    }
}

pub fn available() -> bool {
    current().is_some()
}

/// `[device memory, largest allocation, memory in use]` in bytes.
pub fn limits() -> Option<[u64; 3]> {
    let d = current()?;
    let (mut free, mut total) = (0usize, 0usize);
    if unsafe { (d.api.mem_get_info)(&mut free, &mut total) } != SUCCESS {
        return None;
    }
    // Memory the pool holds for reuse is free to Lana's allocations.
    let (mut reserved, mut used) = (0u64, 0u64);
    unsafe {
        (d.api.pool_get_attribute)(
            d.pool,
            POOL_RESERVED_CURRENT,
            &mut reserved as *mut u64 as *mut c_void,
        );
        (d.api.pool_get_attribute)(
            d.pool,
            POOL_USED_CURRENT,
            &mut used as *mut u64 as *mut c_void,
        );
    }
    let in_use = ((total - free) as u64).saturating_sub(reserved.saturating_sub(used));
    Some([d.total as u64, d.total as u64, in_use])
}
