//! D047: a tensor cache with a hard byte budget and least-recently-used removal, so a model
//! whose weights do not fit in device memory can read them from disk on demand. The cache knows
//! only file regions; which tensors to fetch belongs to the program.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use lana_bytecode::LanaError;

use crate::heap::Heap;
use crate::tensor;
use crate::value::{CapabilityToken, Tensor, TensorDevice, TensorDtype, Value};

/// Run totals over every cache, reported by `--stats` (D047).
pub mod totals {
    use super::*;
    pub static HITS: AtomicU64 = AtomicU64::new(0);
    pub static MISSES: AtomicU64 = AtomicU64::new(0);
    pub static BYTES_LOADED: AtomicU64 = AtomicU64::new(0);
    pub static EVICTIONS: AtomicU64 = AtomicU64::new(0);

    /// `[hits, misses, bytes_loaded, evictions]`.
    pub fn snapshot() -> [u64; 4] {
        [&HITS, &MISSES, &BYTES_LOADED, &EVICTIONS].map(|c| c.load(Ordering::Relaxed))
    }
}

/// An entry's identity: path string, dtype, shape, and byte offset, as given to `cache_get`.
type Key = (Arc<str>, TensorDtype, Vec<usize>, u64);

pub struct TensorCache {
    budget: usize,
    device: TensorDevice,
    /// D040: the `gpu` capability that authorized a Metal cache, checked at every miss.
    grants: Vec<Arc<CapabilityToken>>,
    held: usize,
    clock: u64,
    /// Each entry's tensor, byte count, and last use.
    entries: HashMap<Key, (Arc<Tensor>, usize, u64)>,
    /// Entries by last use, oldest first.
    order: BTreeMap<u64, Key>,
}

impl std::fmt::Debug for TensorCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorCache")
            .field("budget", &self.budget)
            .field("held", &self.held)
            .field("entries", &self.entries.len())
            .finish()
    }
}

impl TensorCache {
    pub fn new(budget: usize, device: TensorDevice, grants: Vec<Arc<CapabilityToken>>) -> Self {
        Self {
            budget,
            device,
            grants,
            held: 0,
            clock: 0,
            entries: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    /// Bytes the cache holds now.
    pub fn held(&self) -> usize {
        self.held
    }

    /// `cache_get`: the tensor for this file region, from the cache or read into it.
    pub fn get(
        &mut self,
        alloc: &Heap,
        path: &Arc<str>,
        dtype: TensorDtype,
        shape: &Value,
        offset: &Value,
    ) -> Result<Arc<Tensor>, LanaError> {
        let mut got = self.get_many(alloc, path, &[(dtype, shape, offset)])?;
        Ok(got.pop().expect("one region"))
    }

    /// D048, the array form of `cache_get`: the same tensors, cache state, and totals as one
    /// call per region in order, except that every check runs first and the misses are read
    /// together.
    pub fn get_many(
        &mut self,
        alloc: &Heap,
        path: &Arc<str>,
        regions: &[(TensorDtype, &Value, &Value)],
    ) -> Result<Vec<Arc<Tensor>>, LanaError> {
        let mut keys = Vec::with_capacity(regions.len());
        for (dtype, shape, offset) in regions {
            let (shape, offset, bytes) = tensor::tensor_read_region(alloc, *dtype, shape, offset)?;
            keys.push(((path.clone(), *dtype, shape, offset), bytes));
        }
        // Every check that can refuse runs before any entry is removed.
        let absent: Vec<&(Key, usize)> = keys
            .iter()
            .filter(|(key, _)| !self.entries.contains_key(key))
            .collect();
        let file = match absent.is_empty() {
            true => None,
            false => Some(self.admit(path, &absent)?),
        };
        enum Got {
            Hit(Arc<Tensor>),
            Read(usize),
        }
        // Misses of this call not yet read: read index, bytes, last use.
        let mut pending: HashMap<Key, (usize, usize, u64)> = HashMap::new();
        let mut reads: Vec<(Key, usize)> = Vec::new();
        let mut got = Vec::with_capacity(keys.len());
        for (key, bytes) in keys {
            self.clock += 1;
            let clock = self.clock;
            let used = match self.entries.get_mut(&key) {
                Some((tensor, _, used)) => Some((Got::Hit(tensor.clone()), used)),
                None => pending
                    .get_mut(&key)
                    .map(|(i, _, used)| (Got::Read(*i), used)),
            };
            if let Some((hit, used)) = used {
                self.order.remove(used);
                *used = clock;
                self.order.insert(clock, key);
                totals::HITS.fetch_add(1, Ordering::Relaxed);
                got.push(hit);
                continue;
            }
            while self.held + bytes > self.budget {
                let (_, oldest) = self.order.pop_first().expect("held bytes have entries");
                let size = match self.entries.remove(&oldest) {
                    Some((_, size, _)) => size,
                    None => pending.remove(&oldest).expect("ordered entries exist").1,
                };
                // Only the cache's reference goes; holders, including queued work, keep the tensor.
                self.held -= size;
                totals::EVICTIONS.fetch_add(1, Ordering::Relaxed);
            }
            self.held += bytes;
            self.order.insert(clock, key.clone());
            pending.insert(key.clone(), (reads.len(), bytes, clock));
            got.push(Got::Read(reads.len()));
            reads.push((key, bytes));
        }
        let read = match file {
            Some(file) => self.read_all(alloc, &file, &reads),
            // Only a miss removes entries, so a call whose regions were all held has no reads.
            None => Ok(Vec::new()),
        };
        let tensors = match read {
            Ok(tensors) => tensors,
            Err(error) => {
                // The cache holds only tensors it read successfully.
                for (_, bytes, used) in pending.values() {
                    self.order.remove(used);
                    self.held -= bytes;
                }
                return Err(error);
            }
        };
        for (key, (i, bytes, used)) in pending {
            self.entries.insert(key, (tensors[i].clone(), bytes, used));
        }
        for (_, bytes) in &reads {
            totals::MISSES.fetch_add(1, Ordering::Relaxed);
            totals::BYTES_LOADED.fetch_add(*bytes as u64, Ordering::Relaxed);
        }
        Ok(got
            .into_iter()
            .map(|g| match g {
                Got::Hit(tensor) => tensor,
                Got::Read(i) => tensors[i].clone(),
            })
            .collect())
    }

    /// The checks a miss makes before anything is removed: the budget, the capability, and that
    /// the file holds every region. Returns the open file.
    fn admit(&self, path: &str, misses: &[&(Key, usize)]) -> Result<std::fs::File, LanaError> {
        if misses.iter().any(|(_, bytes)| *bytes > self.budget) {
            return Err(LanaError::Oom);
        }
        if self.device == TensorDevice::Metal
            && self
                .grants
                .iter()
                .any(|g| g.revoked.load(Ordering::Acquire))
        {
            return Err(LanaError::Capability);
        }
        let end = misses
            .iter()
            .try_fold(0u64, |end, ((_, _, _, offset), bytes)| {
                offset.checked_add(*bytes as u64).map(|e| end.max(e))
            })
            .ok_or(LanaError::InvalidParameters)?;
        let end = usize::try_from(end).map_err(|_| LanaError::InvalidParameters)?;
        tensor::tensor_open_region(path, 0, end)
    }

    /// Reads every miss of one call, in request order of results. On Metal the reads run on the
    /// process's reader pool, each straight into its own new shared buffer.
    fn read_all(
        &self,
        alloc: &Heap,
        file: &std::fs::File,
        reads: &[(Key, usize)],
    ) -> Result<Vec<Arc<Tensor>>, LanaError> {
        let read_error = |e: std::io::Error| match e.kind() {
            std::io::ErrorKind::UnexpectedEof => LanaError::InvalidParameters,
            _ => LanaError::Io,
        };
        if self.device == TensorDevice::Cpu {
            use std::io::{Read, Seek, SeekFrom};
            let mut out = Vec::with_capacity(reads.len());
            for ((_, dtype, shape, offset), bytes) in reads {
                let mut t = tensor::tensor_new_dtype(alloc, shape.len(), shape, *dtype)?;
                let data = Arc::get_mut(&mut t.data).expect("fresh tensor");
                let mut file = file;
                file.seek(SeekFrom::Start(*offset)).map_err(read_error)?;
                file.read_exact(&mut data[..*bytes]).map_err(read_error)?;
                if cfg!(target_endian = "big") {
                    let size = if matches!(dtype, TensorDtype::F16 | TensorDtype::Bf16) {
                        2
                    } else {
                        4
                    };
                    for element in data[..*bytes].chunks_exact_mut(size) {
                        element.reverse();
                    }
                }
                out.push(Arc::new(t));
            }
            return Ok(out);
        }
        let mut charges = Vec::with_capacity(reads.len());
        for (_, bytes) in reads {
            charges.push(alloc.reserve((*bytes).max(4))?);
            if !crate::metal::fits(*bytes) {
                return Err(LanaError::Oom);
            }
        }
        bypass_file_cache(file);
        // The reader pool's threads outlive this call, so they read through their own handle
        // to the same open file (and its cache bypass).
        let shared = Arc::new(file.try_clone().map_err(|_| LanaError::Io)?);
        let (sender, results) = std::sync::mpsc::channel();
        for (i, ((_, _, _, offset), bytes)) in reads.iter().enumerate() {
            let (file, sender, offset, bytes) = (shared.clone(), sender.clone(), *offset, *bytes);
            readers().submit(Box::new(move || {
                let read = crate::metal::ResidentBuffer::read_file(&file, offset, bytes);
                forget_file_range(&file, offset, bytes);
                let _ = sender.send((i, read));
            }));
        }
        drop(sender);
        let mut buffers: Vec<_> = results.iter().collect();
        // A reader that panicked dropped its sender without a result.
        if buffers.len() != reads.len() {
            return Err(LanaError::Io);
        }
        buffers.sort_by_key(|(i, _)| *i);
        let mut out = Vec::with_capacity(reads.len());
        for ((i, buffer), charge) in buffers.into_iter().zip(charges) {
            let buffer = buffer
                .ok_or(LanaError::UnsupportedOperation)?
                .map_err(read_error)?;
            let (_, dtype, shape, _) = &reads[i].0;
            out.push(Arc::new(tensor::tensor_on_device(
                alloc,
                shape,
                *dtype,
                Arc::new(buffer),
                charge,
                self.grants.clone(),
            )?));
        }
        Ok(out)
    }
}

/// Threads reading cache misses: started on first use and kept for the process, so a call
/// queues its reads instead of starting threads. Eight readers keep the reference SSD busy
/// (about 8 GB/s, against 4.7 GB/s for one).
const READERS: usize = 8;

type ReadJob = Box<dyn FnOnce() + Send>;

struct Readers {
    queue: std::sync::Mutex<std::sync::mpsc::Sender<ReadJob>>,
}

impl Readers {
    fn submit(&self, job: ReadJob) {
        // The receivers live as long as the process, so a send cannot fail.
        let _ = self.queue.lock().unwrap().send(job);
    }
}

fn readers() -> &'static Readers {
    static POOL: std::sync::OnceLock<Readers> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::channel::<ReadJob>();
        let receiver = Arc::new(std::sync::Mutex::new(receiver));
        for _ in 0..READERS {
            let receiver = receiver.clone();
            std::thread::spawn(move || loop {
                let job = match receiver.lock().unwrap().recv() {
                    Ok(job) => job,
                    Err(_) => return,
                };
                job();
            });
        }
        Readers {
            queue: std::sync::Mutex::new(sender),
        }
    })
}

/// D047: on macOS a miss reads past the file-system cache, so dropped entries do not stay in
/// memory outside the memory limit (Linux: forget_file_range).
#[cfg(target_os = "macos")]
fn bypass_file_cache(file: &std::fs::File) {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_NOCACHE: i32 = 48;
    // Advisory: a failure only leaves the data cached, never changes what is read.
    unsafe {
        fcntl(file.as_raw_fd(), F_NOCACHE, 1);
    }
}

#[cfg(not(target_os = "macos"))]
fn bypass_file_cache(_: &std::fs::File) {}

/// D047 on Linux, which has no F_NOCACHE: once a miss is read, the file-system cache is told to
/// drop that range, so the weights stream rather than fill memory outside the memory limit.
#[cfg(target_os = "linux")]
fn forget_file_range(file: &std::fs::File, offset: u64, len: usize) {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    // Advisory: a failure only leaves the data cached, never changes what was read.
    unsafe {
        posix_fadvise(
            file.as_raw_fd(),
            offset as i64,
            len as i64,
            POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn forget_file_range(_: &std::fs::File, _: u64, _: usize) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::tensor_get_real;
    use crate::value::{Array, ValueKind};
    use std::sync::Mutex;

    /// A file of `n` f32 values 0, 1, 2, ... in a fresh temporary directory.
    fn weights(name: &str, n: usize) -> Arc<str> {
        let dir = std::env::temp_dir().join(format!("lana-cache-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.bin");
        let bytes: Vec<u8> = (0..n).flat_map(|i| (i as f32).to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        Arc::from(path.to_str().unwrap())
    }

    fn shape(heap: &Heap, dims: &[usize]) -> Value {
        let items = dims.iter().map(|&d| Value::number(d as f64)).collect();
        Value {
            kind: ValueKind::Array(Arc::new(Mutex::new(
                Array::from_items(heap, items).unwrap(),
            ))),
            ..Value::null()
        }
    }

    /// The four f32 values at element `start`.
    fn get(
        cache: &mut TensorCache,
        heap: &Heap,
        path: &Arc<str>,
        start: usize,
    ) -> Result<Arc<Tensor>, LanaError> {
        let dims = shape(heap, &[4]);
        cache.get(
            heap,
            path,
            TensorDtype::F32,
            &dims,
            &Value::number((start * 4) as f64),
        )
    }

    fn values(t: &Tensor) -> Vec<f64> {
        (0..4).map(|i| tensor_get_real(t, i)).collect()
    }

    #[test]
    fn least_recently_used_entry_is_removed_first() {
        let heap = Heap::new(1 << 20);
        let path = weights("lru", 16);
        // Room for two 16-byte entries.
        let mut cache = TensorCache::new(32, TensorDevice::Cpu, Vec::new());
        let a = get(&mut cache, &heap, &path, 0).unwrap();
        let b = get(&mut cache, &heap, &path, 4).unwrap();
        assert_eq!(values(&a), [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(values(&b), [4.0, 5.0, 6.0, 7.0]);
        // A hit returns the same tensor and makes A the most recent, so C removes B.
        assert!(Arc::ptr_eq(&a, &get(&mut cache, &heap, &path, 0).unwrap()));
        let c = get(&mut cache, &heap, &path, 8).unwrap();
        assert_eq!(values(&c), [8.0, 9.0, 10.0, 11.0]);
        assert_eq!(cache.held(), 32);
        assert!(Arc::ptr_eq(&a, &get(&mut cache, &heap, &path, 0).unwrap()));
        let b_again = get(&mut cache, &heap, &path, 4).unwrap();
        assert!(!Arc::ptr_eq(&b, &b_again), "B was removed and read again");
        // The removed entry stays valid for its holder.
        assert_eq!(values(&b), [4.0, 5.0, 6.0, 7.0]);
        assert!(
            !Arc::ptr_eq(&c, &get(&mut cache, &heap, &path, 8).unwrap()),
            "C was removed by B"
        );
    }

    #[test]
    fn held_bytes_never_exceed_the_budget() {
        let heap = Heap::new(1 << 22);
        let path = weights("budget", 1 << 12);
        let budget = 100 * 4;
        let mut cache = TensorCache::new(budget, TensorDevice::Cpu, Vec::new());
        // A fixed pseudo-random mix of sizes (1 to 100 elements) and offsets.
        let mut x: u64 = 7;
        for _ in 0..2000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n = 1 + (x >> 33) as usize % 100;
            let start = (x >> 20) as usize % 64;
            let dims = shape(&heap, &[n]);
            let t = cache
                .get(
                    &heap,
                    &path,
                    TensorDtype::F32,
                    &dims,
                    &Value::number((start * 4) as f64),
                )
                .unwrap();
            assert_eq!(tensor_get_real(&t, 0), start as f64);
            assert!(
                cache.held() <= budget,
                "held {} over {budget}",
                cache.held()
            );
            let listed: usize = cache.entries.values().map(|(_, size, _)| size).sum();
            assert_eq!(cache.held(), listed);
            assert_eq!(cache.entries.len(), cache.order.len());
        }
    }

    #[test]
    fn refusals_run_before_any_entry_is_removed() {
        let heap = Heap::new(1 << 20);
        let path = weights("refuse", 16);
        let mut cache = TensorCache::new(16, TensorDevice::Cpu, Vec::new());
        let a = get(&mut cache, &heap, &path, 0).unwrap();
        let dtype = TensorDtype::F32;
        let at = |n: f64| Value::number(n);
        // Larger than the whole budget.
        let big = shape(&heap, &[8]);
        assert_eq!(
            cache.get(&heap, &path, dtype, &big, &at(0.0)).err(),
            Some(LanaError::Oom)
        );
        // Missing file, past the end of the file, malformed shape and offset.
        let missing: Arc<str> = Arc::from("/nonexistent/lana-cache/w.bin");
        let four = shape(&heap, &[4]);
        assert_eq!(
            cache.get(&heap, &missing, dtype, &four, &at(0.0)).err(),
            Some(LanaError::Io)
        );
        assert_eq!(
            cache.get(&heap, &path, dtype, &four, &at(52.0)).err(),
            Some(LanaError::InvalidParameters)
        );
        assert_eq!(
            cache
                .get(&heap, &path, dtype, &Value::number(4.0), &at(0.0))
                .err(),
            Some(LanaError::InvalidParameters)
        );
        assert_eq!(
            cache.get(&heap, &path, dtype, &four, &at(-4.0)).err(),
            Some(LanaError::InvalidParameters)
        );
        assert_eq!(cache.held(), 16);
        assert!(Arc::ptr_eq(&a, &get(&mut cache, &heap, &path, 0).unwrap()));
    }

    #[test]
    fn hit_returns_the_values_read_at_the_miss() {
        let heap = Heap::new(1 << 20);
        let path = weights("stale", 16);
        let mut cache = TensorCache::new(64, TensorDevice::Cpu, Vec::new());
        get(&mut cache, &heap, &path, 0).unwrap();
        std::fs::write(&*path, vec![0u8; 64]).unwrap();
        assert_eq!(
            values(&get(&mut cache, &heap, &path, 0).unwrap()),
            [0.0, 1.0, 2.0, 3.0]
        );
        assert_eq!(values(&get(&mut cache, &heap, &path, 4).unwrap()), [0.0; 4]);
    }

    /// The cache's entries, oldest first, with each entry's byte count.
    fn state(cache: &TensorCache) -> Vec<(Key, usize)> {
        cache
            .order
            .values()
            .map(|key| (key.clone(), cache.entries[key].1))
            .collect()
    }

    /// D048: array-form calls give the same tensors and cache state as single calls in order,
    /// including repeated regions and removals inside one call.
    fn array_form_equals_single_calls(device: TensorDevice, grants: Vec<Arc<CapabilityToken>>) {
        let heap = Heap::new(1 << 24);
        let path = weights(&format!("many-{device:?}"), 1 << 12);
        // Room for 6 entries of 4 elements; mixed sizes up to 8 elements.
        let budget = 6 * 16;
        let mut single = TensorCache::new(budget, device, grants.clone());
        let mut many = TensorCache::new(budget, device, grants);
        let mut x: u64 = 11;
        for call in 0..300 {
            let n = 1 + call % 9;
            let mut regions = Vec::new();
            for _ in 0..n {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let len = [4, 4, 8, 2][(x >> 40) as usize % 4];
                let start = (x >> 20) as usize % 12;
                let dtype = [TensorDtype::F32, TensorDtype::U32][(x >> 50) as usize % 2];
                regions.push((
                    dtype,
                    shape(&heap, &[len]),
                    Value::number((start * 4) as f64),
                ));
            }
            let want: Vec<Arc<Tensor>> = regions
                .iter()
                .map(|(d, s, o)| single.get(&heap, &path, *d, s, o).unwrap())
                .collect();
            let refs: Vec<(TensorDtype, &Value, &Value)> =
                regions.iter().map(|(d, s, o)| (*d, s, o)).collect();
            let got = many.get_many(&heap, &path, &refs).unwrap();
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.device, device);
                assert_eq!(g.shape, w.shape);
                assert_eq!(g.dtype, w.dtype);
                let count: usize = w.shape.iter().product();
                for i in 0..count {
                    assert_eq!(
                        tensor_get_real(g, i).to_bits(),
                        tensor_get_real(w, i).to_bits()
                    );
                }
            }
            // Repeated regions in one call share one tensor.
            for i in 0..got.len() {
                for j in 0..i {
                    assert_eq!(
                        Arc::ptr_eq(&got[i], &got[j]),
                        Arc::ptr_eq(&want[i], &want[j]),
                        "call {call}: regions {j} and {i}"
                    );
                }
            }
            assert_eq!(state(&many), state(&single), "call {call}");
            assert_eq!(many.held(), single.held());
            assert!(many.held() <= budget);
        }
    }

    #[test]
    fn array_form_equals_single_calls_on_cpu() {
        array_form_equals_single_calls(TensorDevice::Cpu, Vec::new());
    }

    #[test]
    fn array_form_refusals_run_before_any_entry_is_removed() {
        let heap = Heap::new(1 << 20);
        let path = weights("many-refuse", 16);
        let mut cache = TensorCache::new(16, TensorDevice::Cpu, Vec::new());
        let a = get(&mut cache, &heap, &path, 0).unwrap();
        let before = state(&cache);
        let four = shape(&heap, &[4]);
        let big = shape(&heap, &[8]);
        let at = |n: f64| Value::number(n);
        let f32 = TensorDtype::F32;
        // A valid miss first, then a region that fails: nothing is removed or added.
        for (bad, error) in [
            ((f32, &four, &at(52.0)), LanaError::InvalidParameters),
            ((f32, &big, &at(0.0)), LanaError::Oom),
            ((f32, &four, &at(-4.0)), LanaError::InvalidParameters),
        ] {
            let call = [(f32, &four, &at(16.0)), bad];
            assert_eq!(cache.get_many(&heap, &path, &call).err(), Some(error));
            assert_eq!(state(&cache), before);
        }
        assert!(Arc::ptr_eq(&a, &get(&mut cache, &heap, &path, 0).unwrap()));
    }

    #[test]
    fn array_form_failed_read_adds_no_misses() {
        let cap = 1 << 20;
        let heap = Heap::new(cap);
        let path = weights("many-fail", 1 << 12);
        let n = 1024;
        let dims = shape(&heap, &[n]);
        let at = |i: usize| Value::number((i * n * 4) as f64);
        let f32 = TensorDtype::F32;
        // Room for two entries; A is cached and also held by the program, so removing it frees
        // nothing.
        let mut cache = TensorCache::new(2 * n * 4, TensorDevice::Cpu, Vec::new());
        let _a = cache.get(&heap, &path, f32, &dims, &at(0)).unwrap();
        // Leave memory for one more tensor, not two.
        let _hold = heap
            .reserve(cap - heap.live_bytes() - n * 4 - 2048)
            .unwrap();
        // B fits beside A; C removes A, then reading C runs out of memory.
        let call = [(f32, &dims, &at(1)), (f32, &dims, &at(2))];
        assert_eq!(
            cache.get_many(&heap, &path, &call).err(),
            Some(LanaError::Oom)
        );
        // A stays removed and neither B nor C was added.
        assert!(state(&cache).is_empty());
        assert_eq!(cache.held(), 0);
    }

    #[cfg(target_os = "macos")]
    fn grant() -> Arc<CapabilityToken> {
        Arc::new(CapabilityToken {
            shared: Arc::new(crate::value::SharedInformation {
                identity: 1,
                base_snapshot: Value::null(),
                state: std::sync::Mutex::new(crate::value::SharedState::default()),
                condition: std::sync::Condvar::new(),
            }),
            id: 1,
            permissions: crate::value::LANA_CAPABILITY_READ,
            revoked: std::sync::atomic::AtomicBool::new(false),
        })
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_entries_match_read_tensor_and_free_on_removal() {
        assert!(crate::metal::metal_available(), "requires a real Metal GPU");
        let heap = Heap::new(1 << 24);
        let path = weights("metal", 1 << 16);
        let n = 1 << 14;
        let dims = shape(&heap, &[n]);
        let at = |i: usize| Value::number((i * n * 4) as f64);
        let mut cache = TensorCache::new(n * 4, TensorDevice::Metal, vec![grant()]);
        let base = heap.live_bytes();
        let a = cache
            .get(&heap, &path, TensorDtype::F32, &dims, &at(1))
            .unwrap();
        assert_eq!(a.device, TensorDevice::Metal);
        assert!(matches!(&*a.data, crate::value::TensorStorage::Device(_)));
        let expected =
            crate::tensor::tensor_read_file(&heap, &path, TensorDtype::F32, &dims, &at(1)).unwrap();
        for i in [0, 1, n / 2, n - 1] {
            assert_eq!(
                tensor_get_real(&a, i),
                tensor_get_real(&expected, i),
                "element {i}"
            );
        }
        drop(expected);
        let one = heap.live_bytes() - base;
        assert!(one >= n * 4, "the entry is charged: {one}");
        // Removing an entry the program no longer holds releases its memory at once.
        drop(a);
        let b = cache
            .get(&heap, &path, TensorDtype::F32, &dims, &at(2))
            .unwrap();
        assert!(heap.live_bytes() - base <= one, "removed entry released");
        // An entry the program holds survives removal and stays readable.
        let c = cache
            .get(&heap, &path, TensorDtype::F32, &dims, &at(3))
            .unwrap();
        assert_eq!(cache.held(), n * 4);
        assert_eq!(tensor_get_real(&b, 0), (2 * n) as f64);
        assert_eq!(tensor_get_real(&c, 0), (3 * n) as f64);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn array_form_equals_single_calls_on_metal() {
        assert!(crate::metal::metal_available(), "requires a real Metal GPU");
        array_form_equals_single_calls(TensorDevice::Metal, vec![grant()]);
    }

    /// Test 3 (D047): `cache_get` from Lana settles queued work first (it reads a file), so only
    /// a direct call can remove an entry that queued work still reads.
    #[cfg(target_os = "macos")]
    #[test]
    fn removed_entry_stays_valid_for_queued_work() {
        assert!(crate::metal::metal_available(), "requires a real Metal GPU");
        let heap = Heap::new(1 << 24);
        let (rows, m, groups) = (32usize, 8usize, 2usize);
        let (qbytes, sbytes) = (rows * m * 4, groups * m * 2);
        // Two experts' qweights, then their scales; exact values keep every sum exact.
        let dir = std::env::temp_dir().join(format!("lana-cache-{}-queued", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("experts.bin");
        let mut bytes = Vec::new();
        for i in 0..2 * rows * m {
            bytes.extend(((i as u64 * 2654435761 + 12345) as u32).to_le_bytes());
        }
        for i in 0..2 * groups * m {
            // f16 0.25, 0.5, 1 and 2.
            bytes.extend([0x3400u16, 0x3800, 0x3C00, 0x4000][i % 4].to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        let path: Arc<str> = Arc::from(path.to_str().unwrap());
        let upload = |values: Vec<f64>, dims: &[usize]| {
            let mut t =
                crate::tensor::tensor_new_dtype(&heap, dims.len(), dims, TensorDtype::F32).unwrap();
            for (i, v) in values.into_iter().enumerate() {
                crate::tensor::tensor_set_real(&mut t, i, v);
            }
            t.device = TensorDevice::Metal;
            t.device_grants = vec![grant()];
            crate::tensor::promote_device(&heap, &mut t).unwrap();
            t
        };
        let x = upload((0..256).map(|i| i as f64 - 128.0).collect(), &[1, 256]);
        let slot = upload(vec![0.0], &[1, 1]);
        let mut cache = TensorCache::new(qbytes + sbytes, TensorDevice::Metal, vec![grant()]);
        let fetch = |cache: &mut TensorCache, expert: usize| {
            let q = cache
                .get(
                    &heap,
                    &path,
                    TensorDtype::U32,
                    &shape(&heap, &[rows, m]),
                    &Value::number((expert * qbytes) as f64),
                )
                .unwrap();
            let s = cache
                .get(
                    &heap,
                    &path,
                    TensorDtype::F16,
                    &shape(&heap, &[groups, m]),
                    &Value::number((2 * qbytes + expert * sbytes) as f64),
                )
                .unwrap();
            (q, s)
        };
        let expected = |cache: &mut TensorCache, expert| {
            let (q, s) = fetch(cache, expert);
            let y =
                crate::tensor::tensor_gptq_matmul_experts(&heap, &x, &[&q], &[&s], &slot).unwrap();
            (0..m).map(|o| tensor_get_real(&y, o)).collect::<Vec<_>>()
        };
        let want = expected(&mut cache, 0);
        crate::metal::flush();
        // Queue expert 1's product without reading it, then remove expert 1 by fetching expert 0.
        let queued = {
            let (q, s) = fetch(&mut cache, 1);
            crate::tensor::tensor_gptq_matmul_experts(&heap, &x, &[&q], &[&s], &slot).unwrap()
        };
        let (q0, _s0) = fetch(&mut cache, 0);
        assert_eq!(cache.held(), qbytes + sbytes);
        let _ = q0;
        let got: Vec<f64> = (0..m).map(|o| tensor_get_real(&queued, o)).collect();
        let want1 = expected(&mut cache, 1);
        assert_ne!(want, want1, "the experts differ");
        assert_eq!(got, want1, "queued work read a removed expert");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn revocation_stops_misses_but_not_hits() {
        assert!(crate::metal::metal_available(), "requires a real Metal GPU");
        let heap = Heap::new(1 << 20);
        let path = weights("revoke", 16);
        let token = grant();
        let mut cache = TensorCache::new(64, TensorDevice::Metal, vec![token.clone()]);
        let a = get(&mut cache, &heap, &path, 0).unwrap();
        token.revoked.store(true, Ordering::Release);
        assert!(Arc::ptr_eq(&a, &get(&mut cache, &heap, &path, 0).unwrap()));
        assert_eq!(
            get(&mut cache, &heap, &path, 4).err(),
            Some(LanaError::Capability)
        );
    }
}
