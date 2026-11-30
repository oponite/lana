//! D058: the CUDA backend, the same interface as the Metal one in metal.rs (`ResidentBuffer`,
//! `available`, `limits`, `flush`). The driver (`libcuda.so.1`) is loaded at run time, so a machine
//! without it reports the GPU unavailable; kernels come from PTX compiled by build.rs.
//!
//! Buffers are CUDA managed memory, which the CPU reads directly once the work writing them has
//! completed, as Metal's shared buffers are read. Work is queued on one stream for the process, so
//! every dispatch sees the results of the ones before it, from any thread. As on Metal (D046), a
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
const MEM_ATTACH_GLOBAL: u32 = 1;
const EVENT_DISABLE_TIMING: u32 = 2;
const BATCH_OPS: usize = 64;

static PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lana_kernels.ptx"));

/// The driver entry points Lana uses, loaded once.
struct Api {
    _lib: libloading::Library,
    ctx_set_current: unsafe extern "C" fn(Handle) -> CuResult,
    module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const i8) -> CuResult,
    mem_alloc_managed: unsafe extern "C" fn(*mut CuPtr, usize, u32) -> CuResult,
    mem_free: unsafe extern "C" fn(CuPtr) -> CuResult,
    mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    mem_prefetch: unsafe extern "C" fn(CuPtr, usize, CuDevice, Handle) -> CuResult,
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
    device: CuDevice,
    module: Handle,
    stream: Handle,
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
    let stream_create: unsafe extern "C" fn(*mut Handle, u32) -> CuResult = sym!("cuStreamCreate");
    let total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult =
        sym!("cuDeviceTotalMem_v2");
    let api = Api {
        ctx_set_current: sym!("cuCtxSetCurrent"),
        module_get_function: sym!("cuModuleGetFunction"),
        mem_alloc_managed: sym!("cuMemAllocManaged"),
        mem_free: sym!("cuMemFree_v2"),
        mem_get_info: sym!("cuMemGetInfo_v2"),
        mem_prefetch: sym!("cuMemPrefetchAsync"),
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
    // The PTX must be NUL-terminated for cuModuleLoadData.
    let mut ptx = PTX.to_vec();
    ptx.push(0);
    if module_load(&mut module, ptx.as_ptr() as *const c_void) != SUCCESS
        || stream_create(&mut stream, 0) != SUCCESS
    {
        return None;
    }
    Some(Driver {
        api,
        ctx,
        device,
        module,
        stream,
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

    /// Managed memory of at least 4 bytes; `None` when the device cannot allocate.
    fn alloc(&self, len: usize) -> Option<CuPtr> {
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
        let status =
            unsafe { (self.api.mem_alloc_managed)(&mut ptr, len.max(4), MEM_ATTACH_GLOBAL) };
        (status == SUCCESS).then_some(ptr)
    }
}

pub struct ResidentBuffer {
    ptr: CuPtr,
    len: usize,
    /// D046: the queued dispatches whose failure makes this buffer unreadable, as the latest slot
    /// of each batch involved. Empty for uploads and file reads.
    checks: Vec<(Arc<Fence>, usize)>,
    ready: OnceLock<Result<(), LanaError>>,
}

// The pointer is a managed allocation owned by this value.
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
        let ptr = d.alloc(bytes.len())?;
        if !bytes.is_empty() {
            // Managed memory is host-addressable; no work has seen this allocation yet.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len()) };
            unsafe { (d.api.mem_prefetch)(ptr, bytes.len(), d.device, d.stream) };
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
        let ptr = d.alloc(len)?;
        let buffer = Self {
            ptr,
            len,
            checks: Vec::new(),
            ready: OnceLock::new(),
        };
        let target = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) };
        if let Err(error) = file.read_exact_at(target, offset) {
            return Some(Err(error));
        }
        unsafe { (d.api.mem_prefetch)(ptr, len, d.device, d.stream) };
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
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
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

    /// Queues one dispatch (D046) writing a new buffer; `None` when the operation is not
    /// supported on CUDA or its sizes do not fit the kernel.
    pub(crate) fn compute(a: &Self, op: Op<'_>, keep: Vec<Keep>) -> Option<Self> {
        let d = current()?;
        let (name, count, unit) = match op {
            Op::Matmul(b, m, k, n) => {
                if [m, k, n].iter().any(|v| *v > u32::MAX as usize)
                    || a.len != m.checked_mul(k)?.checked_mul(4)?
                    || b.len != k.checked_mul(n)?.checked_mul(4)?
                {
                    return None;
                }
                ("sgemm", m.checked_mul(n)?, 4)
            }
            Op::Unary(code, n) => {
                if !matches!(code, 0 | 2 | 3) || a.len != n.checked_mul(4)? {
                    return None;
                }
                ("resident_unary", n, 4)
            }
            Op::Binary(b, p) => {
                let ndim = *p.get(1)? as usize;
                if p.len() != 4 + 3 * ndim || p[0] > 3 || p.len() > 100 {
                    return None;
                }
                // The kernel indexes raw buffers; prove every view stays inside its buffer.
                for (buffer, offset, strides) in [
                    (a, p[2], &p[4 + ndim..4 + 2 * ndim]),
                    (b, p[3], &p[4 + 2 * ndim..]),
                ] {
                    let last = p[4..4 + ndim].iter().zip(strides).try_fold(
                        offset as u64,
                        |end, (&s, &stride)| {
                            end.checked_add((s as u64).checked_sub(1)? * stride as u64)
                        },
                    )?;
                    if last.checked_add(1)?.checked_mul(4)? > buffer.len as u64 {
                        return None;
                    }
                }
                let count = p[4..4 + ndim]
                    .iter()
                    .try_fold(1usize, |total, &s| total.checked_mul(s as usize))?;
                ("resident_binary", count, 4)
            }
            _ => return None,
        };
        if count > u32::MAX as usize {
            return None;
        }
        let bytes = count.checked_mul(unit)?;
        let output = d.alloc(bytes)?;
        let mut out = ResidentBuffer {
            ptr: output,
            len: bytes,
            checks: Vec::new(),
            ready: OnceLock::new(),
        };
        let mut checks: Vec<(Arc<Fence>, usize)> = Vec::new();
        for input in op_inputs(a, &op) {
            for (fence, slot) in &input.checks {
                merge_check(&mut checks, fence, *slot);
            }
        }
        if count == 0 {
            out.checks = checks;
            return Some(out);
        }
        let function = d.function(name)?;
        let n = count as u32;
        let linear = (count.div_ceil(256) as u32, 1, 256);
        let (fence, slot) = enqueue(d, keep, |status| {
            let mut a_ptr = a.ptr;
            let mut out_ptr = output;
            let mut status_ptr = status;
            let mut n = n;
            match op {
                Op::Matmul(b, m, k, nn) => {
                    let mut b_ptr = b.ptr;
                    let (mut m, mut k, mut nn) = (m as u32, k as u32, nn as u32);
                    let mut args: [*mut c_void; 6] = [
                        &mut a_ptr as *mut _ as *mut c_void,
                        &mut b_ptr as *mut _ as *mut c_void,
                        &mut out_ptr as *mut _ as *mut c_void,
                        &mut m as *mut _ as *mut c_void,
                        &mut k as *mut _ as *mut c_void,
                        &mut nn as *mut _ as *mut c_void,
                    ];
                    launch(
                        d,
                        function,
                        (m.div_ceil(16), nn.div_ceil(16), 1),
                        (16, 16, 1),
                        &mut args,
                    )
                }
                Op::Unary(code, _) => {
                    let mut code = code;
                    let mut args: [*mut c_void; 5] = [
                        &mut a_ptr as *mut _ as *mut c_void,
                        &mut out_ptr as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                        &mut status_ptr as *mut _ as *mut c_void,
                        &mut code as *mut _ as *mut c_void,
                    ];
                    launch(d, function, (linear.0, 1, 1), (linear.2, 1, 1), &mut args)
                }
                Op::Binary(b, p) => {
                    let mut b_ptr = b.ptr;
                    let mut params = [0u32; 100];
                    params[..p.len()].copy_from_slice(p);
                    let mut args: [*mut c_void; 6] = [
                        &mut a_ptr as *mut _ as *mut c_void,
                        &mut b_ptr as *mut _ as *mut c_void,
                        &mut out_ptr as *mut _ as *mut c_void,
                        &mut params as *mut _ as *mut c_void,
                        &mut status_ptr as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    launch(d, function, (linear.0, 1, 1), (linear.2, 1, 1), &mut args)
                }
                _ => false,
            }
        })?;
        merge_check(&mut checks, &fence, slot);
        out.checks = checks;
        Some(out)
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

/// The inputs a dispatch reads.
fn op_inputs<'a>(a: &'a ResidentBuffer, op: &Op<'a>) -> Vec<&'a ResidentBuffer> {
    let mut inputs = vec![a];
    if let Op::Matmul(b, ..) | Op::Binary(b, _) = *op {
        inputs.push(b);
    }
    inputs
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
    /// Buffers dropped while this batch was open, freed once it completes.
    released: Vec<CuPtr>,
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
        let status = d.alloc(BATCH_OPS * 4)?;
        unsafe { std::ptr::write_bytes(status as *mut u8, 0, BATCH_OPS * 4) };
        let seq = q.next;
        q.next += 1;
        q.open = Some(Arc::new(Fence {
            seq,
            status,
            state: Mutex::new(FenceState {
                ops: 0,
                event: None,
                keep: Vec::new(),
                released: Vec::new(),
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
                let words =
                    unsafe { std::slice::from_raw_parts(fence.status as *const u32, state.ops) };
                Ok(words.to_vec())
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
    for ptr in std::mem::take(&mut state.released) {
        unsafe { (d.api.mem_free)(ptr) };
    }
    unsafe { (d.api.mem_free)(fence.status) };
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

/// Frees `ptr` now when no batch is queued, or once the open and closed batches complete.
fn release(d: &Driver, ptr: CuPtr) {
    let q = queue().lock().unwrap();
    let pending = q.open.clone().or_else(|| q.closed.back().cloned());
    drop(q);
    match pending {
        Some(fence) if fence.done.get().is_none() => {
            fence.state.lock().unwrap().released.push(ptr);
        }
        _ => unsafe {
            (d.api.mem_free)(ptr);
        },
    }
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
    Some([d.total as u64, d.total as u64, (total - free) as u64])
}
