//! Runtime value model, mirroring `Value` in `6aacbde2f67f:vm/include/value.h` and
//! `6aacbde2f67f:vm/c/value.c`.
//!
//! The C11 VM uses a tagged union with heap pointers and a mark-sweep GC. The
//! Rust VM uses an owned/shared representation: `Arc` for shared heap objects,
//! `Mutex` where the C code mutates in place (arrays, maps). Mutable containers
//! and reactive histories can form cycles; Arc alone does not reclaim them.
//! `Arc`/`Mutex` (rather than `Rc`/`RefCell`) keep every
//! value `Send`, so a child VM's value graph can cross a task boundary.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use lana_bytecode::{LanaError, ValueType};

use crate::derivation::{Derivation, DerivationExactness};
use crate::state::StateValue;
use crate::tensor::{tensor_get_imag, tensor_get_real};

struct PrintOutput {
    text: String,
    limit: usize,
    failed: bool,
}

impl std::fmt::Write for PrintOutput {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        if self.failed
            || text.len() > self.limit.saturating_sub(self.text.len())
            || self.text.try_reserve_exact(text.len()).is_err()
        {
            self.failed = true;
            return Err(std::fmt::Error);
        }
        self.text.push_str(text);
        Ok(())
    }
}

impl PrintOutput {
    fn push_str(&mut self, text: &str) {
        let _ = std::fmt::Write::write_str(self, text);
    }

    fn push(&mut self, character: char) {
        self.push_str(character.encode_utf8(&mut [0; 4]));
    }
}

struct PrintFrame {
    value: Value,
    next: usize,
    identity: Option<usize>,
}

/// A runtime failure, mirroring the fields `lana_vm_run` records before
/// returning an error code. Defined here (rather than in `vm`) so the shared
/// task state can carry a child VM's error across a task boundary.
#[derive(Debug, Clone)]
pub struct VmError {
    pub code: LanaError,
    pub ip: usize,
    pub opcode: u8,
    pub line: u32,
    pub message: String,
    pub function: String,
    pub operation: String,
    /// The resolution reason, matching `LanaResolutionReason` in
    /// `6aacbde2f67f:vm/include/error.h`. `None` when the failure carries no resolution
    /// detail.
    pub resolution_reason: u32,
    /// The number of remaining alternatives for an unresolved-value failure,
    /// matching `LanaErrorInfo.remaining_alternatives`.
    pub remaining_alternatives: usize,
    /// Cancellation detail `(task_lineage, reason)`, matching
    /// `LanaErrorInfo.cancellation`.
    pub cancellation: Option<(u64, String)>,
    /// Resource-limit detail `(resource, limit, observed, unit)`, matching
    /// `LanaErrorInfo.resource_limit`.
    pub resource_limit: Option<(u32, u64, u64, String)>,
    /// Exact-support detail `(support, detail)`, matching
    /// `LanaErrorInfo.exact_support`.
    pub exact_support: Option<(u32, String)>,
    /// File publication may have completed even though directory sync failed.
    pub durability: Option<String>,
    pub path: Option<String>,
}

impl Default for VmError {
    fn default() -> Self {
        Self {
            code: LanaError::Ok,
            ip: 0,
            opcode: 0,
            line: 0,
            message: String::new(),
            function: String::new(),
            operation: String::new(),
            resolution_reason: 0,
            remaining_alternatives: 0,
            cancellation: None,
            resource_limit: None,
            exact_support: None,
            durability: None,
            path: None,
        }
    }
}

/// The joint-law kind, matching `LanaJointKind` in `6aacbde2f67f:vm/include/value.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum JointKind {
    Independent = 0,
    FiniteLaw,
    Conditional,
    Projected,
}

/// Joint capabilities, matching `LanaJointCapability`.
pub const LANA_JOINT_CAN_PROJECT: u32 = 1 << 0;
pub const LANA_JOINT_CAN_CONDITION: u32 = 1 << 1;
pub const LANA_JOINT_CAN_SAMPLE: u32 = 1 << 2;
pub const LANA_JOINT_CAN_RESOLVE: u32 = 1 << 3;

/// One row of a finite correlated law, matching `LanaJointRow`.
#[derive(Debug, Clone)]
pub struct JointRow {
    pub values: Vec<Value>,
    pub weight: f64,
}

/// A named product-space law or view, mirroring `struct LanaJointState` in
/// `6aacbde2f67f:vm/include/value.h`. Independent marginals live in `values`; a finite
/// correlated law lives in `rows` (with `values` empty).
#[derive(Debug, Clone)]
pub struct JointState {
    pub names: Vec<Arc<str>>,
    pub domains: Vec<ValueType>,
    pub values: Vec<Value>,
    pub rows: Vec<JointRow>,
    pub kind: JointKind,
    pub capabilities: u32,
}

#[derive(Debug, Clone)]
pub struct FiniteKernel {
    pub input_domains: Vec<Vec<Value>>,
    pub output_domain: Vec<Value>,
    pub rows: Vec<Vec<f64>>,
}

#[derive(Debug, Clone)]
pub struct NetworkNode {
    pub name: Arc<str>,
    pub parents: Vec<usize>,
    pub kernel: Arc<FiniteKernel>,
}

#[derive(Debug, Clone)]
pub struct FiniteNetwork {
    pub root: Arc<JointState>,
    pub nodes: Vec<NetworkNode>,
    pub order: Vec<usize>,
}

/// A lazy state distribution. Managed DAG nodes are traced and retired
/// iteratively by their owning heap.
#[derive(Debug, Clone)]
pub struct StateDist {
    pub kind: StateDistKind,
}

/// The state-dist node kind, matching `LanaStateDistKind`.
#[derive(Debug, Clone)]
pub enum StateDistKind {
    Dirac(StateValue),
    Append {
        left: DistOperand,
        right: DistOperand,
        has_cached_parameters: bool,
        p: f64,
        m_re: f64,
        m_im: f64,
        sigma: f64,
    },
    Transform {
        child: Arc<StateDist>,
        transform_id: u32,
    },
    Attenuate {
        child: Arc<StateDist>,
        factor: f64,
    },
}

/// One side of an append, matching `LanaDistOperand`: either an inline state
/// or a reference to a child distribution.
#[derive(Debug, Clone)]
pub enum DistOperand {
    Inline(StateValue),
    Node(Arc<StateDist>),
}

/// A mutable array of values.
#[derive(Debug)]
pub struct Array {
    pub(crate) items: crate::heap::Buffer<Value>,
    pub(crate) frozen: bool,
    pub(crate) cycle: Arc<crate::heap::CycleSlot>,
}

impl Array {
    /// Permanently prohibit mutation of this captured container.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    pub fn new(heap: &crate::heap::Heap, capacity: usize) -> Result<Self, LanaError> {
        Self::from_buffer(crate::heap::Buffer::new(
            heap,
            capacity,
            std::mem::size_of::<Self>(),
        )?)
    }

    pub fn from_items(heap: &crate::heap::Heap, items: Vec<Value>) -> Result<Self, LanaError> {
        Self::from_buffer(crate::heap::Buffer::from_vec(
            heap,
            items,
            std::mem::size_of::<Self>(),
        )?)
    }

    pub(crate) fn from_buffer(items: crate::heap::Buffer<Value>) -> Result<Self, LanaError> {
        let cycle = items.heap().cycle_slot()?;
        let mut items = items;
        items.set_barrier(&cycle)?;
        Ok(Self {
            items,
            frozen: false,
            cycle,
        })
    }

    pub fn items(&self) -> &[Value] {
        &self.items
    }

    pub fn push(&mut self, item: Value) -> Result<(), LanaError> {
        if self.frozen {
            return Err(LanaError::UnsupportedOperation);
        }
        self.items.push(item)
    }
}

/// A key/value map (increment 2).
#[derive(Debug)]
pub struct Map {
    pub(crate) entries: crate::heap::Buffer<MapEntry>,
    pub(crate) frozen: bool,
    pub(crate) cycle: Arc<crate::heap::CycleSlot>,
    /// For maps of MAP_INDEX_MIN entries or more: an open-addressing table of entry positions
    /// plus one (0 is empty), charged to the heap like the entries, and the number of entries it
    /// covers. Lookups use it only while that number equals the entry count; code that removes
    /// entries clears it.
    pub(crate) index: Option<(crate::heap::Buffer<u32>, usize)>,
}

const MAP_INDEX_MIN: usize = 32;

fn map_key_hash(key: &str) -> u64 {
    use std::hash::BuildHasher;
    static STATE: std::sync::OnceLock<std::collections::hash_map::RandomState> =
        std::sync::OnceLock::new();
    STATE
        .get_or_init(std::collections::hash_map::RandomState::new)
        .hash_one(key)
}

/// Records entry `at` under `hash` in a table with at least one empty slot.
fn map_index_insert(slots: &mut [u32], hash: u64, at: usize) {
    let mask = slots.len() - 1;
    let mut i = hash as usize & mask;
    while slots[i] != 0 {
        i = (i + 1) & mask;
    }
    slots[i] = at as u32 + 1;
}

#[derive(Debug, Clone)]
pub struct MapEntry {
    pub key: Arc<str>,
    pub value: Value,
}

impl Map {
    /// Permanently prohibit mutation of this captured container.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Create an empty map, mirroring `lana_map_new`.
    pub fn new(heap: &crate::heap::Heap, capacity: usize) -> Result<Self, LanaError> {
        let cycle = heap.cycle_slot()?;
        let mut entries = crate::heap::Buffer::new(heap, capacity, std::mem::size_of::<Self>())?;
        entries.set_barrier(&cycle)?;
        Ok(Self {
            entries,
            frozen: false,
            cycle,
            index: None,
        })
    }

    /// The position of `key`, through the index when it covers every entry.
    fn find(&self, key: &str) -> Option<usize> {
        if let Some((slots, covered)) = &self.index {
            if *covered == self.entries.len() {
                let mask = slots.len() - 1;
                let mut i = map_key_hash(key) as usize & mask;
                loop {
                    let at = slots[i] as usize;
                    if at == 0 {
                        return None;
                    }
                    if *self.entries[at - 1].key == *key {
                        return Some(at - 1);
                    }
                    i = (i + 1) & mask;
                }
            }
        }
        self.entries.iter().position(|entry| &*entry.key == key)
    }

    /// Keeps the index current after an append, building it once the map is large. Rebuilding
    /// doubles the table whenever it would pass half full, so appends stay amortized constant
    /// time. If the heap refuses the table, lookups scan instead.
    fn indexed_append(&mut self) {
        let len = self.entries.len();
        if len < MAP_INDEX_MIN {
            return;
        }
        if let Some((slots, covered)) = &mut self.index {
            if *covered + 1 == len && len * 2 <= slots.len() {
                map_index_insert(slots, map_key_hash(&self.entries[len - 1].key), len - 1);
                *covered = len;
                return;
            }
        }
        self.index = None;
        let size = (len * 2).next_power_of_two();
        let Ok(mut slots) = crate::heap::Buffer::filled(self.entries.heap(), size, 0u32) else {
            return;
        };
        for (at, entry) in self.entries.iter().enumerate() {
            map_index_insert(&mut slots, map_key_hash(&entry.key), at);
        }
        self.index = Some((slots, len));
    }

    pub fn entries(&self) -> &[MapEntry] {
        &self.entries
    }

    /// Look up a key, mirroring `lana_map_get`. Returns `None` when absent.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.find(key).map(|at| &self.entries[at].value)
    }

    /// Whether a key is present, mirroring `lana_map_has >= 0`.
    pub fn has(&self, key: &str) -> bool {
        self.find(key).is_some()
    }

    /// Append a key the caller knows is absent, without `set`'s scan of every entry.
    pub(crate) fn push_unique(&mut self, key: Arc<str>, value: Value) -> Result<(), LanaError> {
        if self.frozen {
            return Err(LanaError::UnsupportedOperation);
        }
        let heap = self.entries.heap().clone();
        let key = heap.string(&key)?;
        let result = self.entries.push(MapEntry { key, value });
        if result.is_err() {
            heap.collect_strings();
        } else {
            self.indexed_append();
        }
        result
    }

    /// Insert or replace a key, mirroring `lana_map_set`. With
    /// `reject_existing` the insert fails with `Key` when the key is present.
    pub fn set(
        &mut self,
        key: Arc<str>,
        value: Value,
        reject_existing: bool,
    ) -> Result<(), LanaError> {
        if self.frozen {
            return Err(LanaError::UnsupportedOperation);
        }
        if let Some(at) = self.find(&key) {
            if reject_existing {
                return Err(LanaError::Key);
            }
            self.entries[at].value = value;
            return Ok(());
        }
        self.push_unique(key, value)
    }
}

/// A finite Core support set. `weights == None` is a non-probabilistic
/// Possibility; positive normalized weights denote a Distribution.
#[derive(Debug, Clone)]
pub struct Possibility {
    pub values: Vec<Value>,
    pub weights: Option<Vec<f64>>,
    pub dependency_id: u64,
    /// The source outcome each value belongs to, ascending. `None` means value
    /// `i` belongs to outcome `i`; conditioning keeps the original numbers.
    pub outcomes: Option<Vec<u32>>,
}

impl Possibility {
    /// The source outcome of the value at `index`.
    pub fn outcome(&self, index: usize) -> u32 {
        self.outcomes
            .as_ref()
            .map_or(index as u32, |outcomes| outcomes[index])
    }

    /// The index of the value for a source outcome, if it is still possible.
    pub fn position(&self, outcome: u32) -> Option<usize> {
        match &self.outcomes {
            Some(outcomes) => outcomes.binary_search(&outcome).ok(),
            None => (outcome as usize)
                .lt(&self.values.len())
                .then_some(outcome as usize),
        }
    }
}

/// A set of guarded alternatives, mirroring `struct LanaPathSet`.
#[derive(Debug, Clone)]
pub struct PathSet {
    pub alternatives: Vec<PathAlternative>,
    pub dependency_id: u64,
}

#[derive(Debug, Clone)]
pub struct PathAlternative {
    pub guard: bool,
    pub weight: Option<f64>,
    pub result: Value,
    /// The source outcomes that lead here, ascending, with their weights
    /// (zero when the guard is unweighted).
    pub outcomes: Vec<(u32, f64)>,
}

/// An algebraic data type value, mirroring `struct LanaAdt` in
/// `6aacbde2f67f:vm/include/value.h`. The reserved variant `0xFFFFFFFF` is the built-in
/// `unknown` value available to every ADT.
#[derive(Debug, Clone)]
pub struct Adt {
    pub variant: u32,
    pub fields: Vec<Value>,
}

/// A suspended generator frame (docs/authority/SPEC.md collections contract §2), mirroring `struct LanaGenerator`
/// in `6aacbde2f67f:vm/include/value.h`. `registers` is the snapshot of the generator's
/// frame registers; register 0 is reserved for the generator value itself and
/// is never part of the saved state.
#[derive(Debug, Clone)]
pub struct Generator {
    pub function: u32,
    pub ip: usize,
    pub registers: Vec<Value>,
    pub exhausted: bool,
}

/// A suspended async frame (docs/authority/SPEC.md async contract §5), mirroring `struct LanaFuture` in
/// `6aacbde2f67f:vm/include/value.h`. `registers` is the snapshot of the async frame's
/// registers; register 0 is reserved for the future value itself and is never
/// part of the saved state. `ready` is false while the future is suspended on
/// an `OP_AWAIT`; the event loop only schedules futures with `ready == true`.
#[derive(Debug, Clone)]
pub struct Future {
    pub function: u32,
    pub ip: usize,
    pub registers: Vec<Value>,
    pub exhausted: bool,
    pub ready: bool,
    /// Rust-internal event-loop state (not part of the C11 `LanaFuture`
    /// contract): true while the future sits in the ready queue, so a future
    /// is never enqueued twice.
    pub queued: bool,
}

/// An immutable set of ordinary values (docs/authority/SPEC.md collections contract §1), mirroring `struct LanaSet`
/// in `6aacbde2f67f:vm/include/value.h`. Membership is linear over `items` (no hash
/// function), matching the C11 VM. `STATE`, `STATE_DIST`, and `Information` are
/// not set members.
#[derive(Debug)]
pub struct Set {
    pub(crate) items: crate::heap::Buffer<Value>,
    pub(crate) cycle: Arc<crate::heap::CycleSlot>,
}

impl Set {
    pub fn new(heap: &crate::heap::Heap, capacity: usize) -> Result<Self, LanaError> {
        let cycle = heap.cycle_slot()?;
        let mut items = crate::heap::Buffer::new(heap, capacity, std::mem::size_of::<Self>())?;
        items.set_barrier(&cycle)?;
        Ok(Self { items, cycle })
    }

    pub fn items(&self) -> &[Value] {
        &self.items
    }
}

/// A compiled regular expression (docs/authority/SPEC.md text contract §2), mirroring `struct LanaRegex` in
/// `6aacbde2f67f:vm/include/value.h`: a Thompson NFA program plus its character classes.
/// No `Value` references inside, so it is shared immutably through `Arc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegexOp {
    Char,
    Any,
    Class,
    Bol,
    Eol,
    Split,
    Jmp,
    Match,
}

#[derive(Debug, Clone, Copy)]
pub struct RegexInst {
    pub op: RegexOp,
    pub c: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone)]
pub struct RegexClass {
    pub bitmap: [u32; 8],
    pub negated: bool,
}

#[derive(Debug, Clone)]
pub struct Regex {
    pub insts: Vec<RegexInst>,
    pub classes: Vec<RegexClass>,
}

/// docs/authority/SPEC.md training contract optimizer descriptor, mirroring `struct LanaOptimizer` in
/// `6aacbde2f67f:vm/include/value.h`. `name` is "sgd" or "adam". For SGD, `learning_rate`
/// and `momentum` are used and the Adam fields are zero; for Adam,
/// `learning_rate`, `beta1`, `beta2`, and `epsilon` are used and `momentum` is
/// zero.
#[derive(Debug, Clone)]
pub struct Optimizer {
    pub name: Arc<str>,
    pub learning_rate: f64,
    pub momentum: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
}

/// D067: parameters and optimizer state between training steps. `derivation` is the
/// provenance of `params`; `m`/`v`/`adam_t` are Adam's, `velocity` is momentum SGD's.
#[derive(Debug, Clone)]
pub struct TrainingState {
    pub params: Arc<Tensor>,
    pub derivation: Option<Arc<Derivation>>,
    pub m: Option<Arc<Tensor>>,
    pub v: Option<Arc<Tensor>>,
    pub velocity: Option<Arc<Tensor>>,
    pub adam_t: usize,
}

/// D067: `steps` optimizer steps over `data` in batches of `batch_size` examples, in order,
/// wrapping to the start after the last batch (a `train` epoch boundary).
#[derive(Debug, Clone)]
pub struct TrainingSegment {
    pub data: Value,
    pub batch_size: usize,
    pub steps: usize,
}

/// docs/authority/SPEC.md training contract training result (D067): a recipe (initial state,
/// functions, optimizer, segments) plus the final state, per-step `{epoch, batch, loss}`
/// maps, and optional checkpoints. `checkpoints[k]` is the state after `(k + 1) *
/// checkpoint_every` steps; any other step is rebuilt by replay.
#[derive(Debug, Clone)]
pub struct TrainingResult {
    pub steps: Arc<Mutex<Array>>,
    pub model_function: u32,
    pub loss_function: u32,
    pub optimizer: Arc<Optimizer>,
    pub initial: Arc<TrainingState>,
    pub segments: Arc<Vec<TrainingSegment>>,
    pub checkpoint_every: usize,
    pub checkpoints: Arc<Vec<TrainingState>>,
    pub last: Arc<TrainingState>,
}

/// docs/authority/SPEC.md inference contract inference algorithm descriptor, mirroring
/// `struct LanaInferenceAlgorithm` in `6aacbde2f67f:vm/include/value.h`. `name` is "mcmc",
/// "vi", or "smc". For MCMC, `samples` and `burn_in` are used; for VI, `family`
/// ("gaussian"/"mean_field") and `iterations` are used; for SMC, `samples` is
/// the particle count. Unused fields are zero (or `None` for `family`).
#[derive(Debug, Clone)]
pub struct InferenceAlgorithm {
    pub name: Arc<str>,
    pub family: Option<Arc<str>>,
    pub samples: f64,
    pub burn_in: f64,
    pub iterations: f64,
}

/// docs/authority/SPEC.md inference contract posterior, mirroring `struct LanaPosterior` in `6aacbde2f67f:vm/include/value.h`:
/// a distribution over parameters produced by `infer`. `mean` is the point
/// estimate, `variance` the per-element uncertainty, `samples` the sample
/// matrix (None for VI), `steps` the per-step provenance, and `seed` the RNG
/// seed the run used.
#[derive(Debug, Clone)]
pub struct Posterior {
    pub mean: Arc<Tensor>,
    pub variance: Arc<Tensor>,
    pub samples: Option<Arc<Tensor>>,
    pub steps: Arc<Mutex<Array>>,
    pub seed: u64,
}

/// docs/authority/SPEC.md lazy relational-algebra plan node, mirroring `struct LanaDataset` in
/// `6aacbde2f67f:vm/include/value.h`. `op` selects the operator; `source` is the upstream
/// plan (a `Lazy` value for `Source`, otherwise another `Dataset`). `function`
/// is the predicate/transform function index for `Filter`/`Map`. `columns` is
/// the column-name array for `Select`; `key` is the column name for
/// `Sort`/`GroupBy`/`Join`; `limit` is the row cap for `Limit`; `other` is the
/// right-hand dataset for `Join`; `aggregate` is the aggregate descriptor
/// (e.g. `["sum","v"]` or `["count"]`) for `Aggregate`.
#[derive(Debug, Clone)]
pub struct Dataset {
    pub op: DatasetOp,
    pub source: Value,
    pub function: u32,
    pub columns: Value,
    pub key: Value,
    pub limit: Value,
    pub other: Value,
    pub aggregate: Value,
}

/// The dataset operator, matching `LanaDatasetOp` in `6aacbde2f67f:vm/include/value.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetOp {
    Source,
    Filter,
    Map,
    Select,
    Limit,
    Sort,
    GroupBy,
    Aggregate,
    Join,
}

/// A first-class tensor.
///
/// `data` is a row-major buffer of `f64` values; for a complex tensor the real
/// and imaginary parts are interleaved `[re, im, re, im, …]`, so the buffer
/// length is `prod(shape) * (is_complex ? 2 : 1)`. `offset` is the first
/// element in elements (0 for a base tensor). A slicing view shares the source
/// buffer through `Arc` and carries its own shape, strides, and offset, so
/// strides may be non-contiguous; every element access goes through `offset`
/// and `strides`. Tensors are immutable once constructed, so `Arc` sharing
/// (matching the C11 VM's GC-rooted base chain) is sound.
/// docs/authority/SPEC.md dtype contract: tensor numeric dtype. `is_complex` is derived from this: a
/// `Complex` tensor has `is_complex == true`, every other dtype has it false.
/// The default is `F64`, so existing programs are unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorDtype {
    F64,
    F32,
    F16,
    Bf16,
    Complex,
    /// D039: storage-only raw 32-bit words, such as packed GPTQ weights.
    U32,
}

impl TensorDtype {
    /// The dtype's string name, matching the C11 VM's `dtype_to_string`.
    pub fn as_str(self) -> &'static str {
        match self {
            TensorDtype::F64 => "f64",
            TensorDtype::F32 => "f32",
            TensorDtype::F16 => "f16",
            TensorDtype::Bf16 => "bf16",
            TensorDtype::Complex => "complex",
            TensorDtype::U32 => "u32",
        }
    }

    /// Parse a dtype string; `None` for an unknown string (the caller maps
    /// that to `LanaError::InvalidParameters`).
    pub fn from_str(s: &str) -> Option<TensorDtype> {
        match s {
            "f64" => Some(TensorDtype::F64),
            "f32" => Some(TensorDtype::F32),
            "f16" => Some(TensorDtype::F16),
            "bf16" => Some(TensorDtype::Bf16),
            "complex" => Some(TensorDtype::Complex),
            "u32" => Some(TensorDtype::U32),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDevice {
    Cpu,
    Metal,
}

// Reading a device result's bytes waits for the queued work that writes it (D046).
#[derive(Debug)]
pub(crate) enum TensorStorage {
    Host(crate::heap::Buffer<u8>),
    Device(Arc<crate::metal::ResidentBuffer>),
}
impl PartialEq for TensorStorage {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}
impl TensorStorage {
    /// The byte length, without waiting for queued device work (D046); reading the bytes waits.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Host(bytes) => bytes.len(),
            Self::Device(buffer) => buffer.len(),
        }
    }
}
impl std::ops::Deref for TensorStorage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Host(bytes) => bytes,
            Self::Device(buffer) => buffer.bytes(),
        }
    }
}
impl std::ops::DerefMut for TensorStorage {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Host(bytes) => bytes,
            Self::Device(_) => panic!("published device storage is immutable"),
        }
    }
}

#[derive(Debug)]
pub struct Tensor {
    pub(crate) ndim: usize,
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) is_complex: bool,
    /// docs/authority/SPEC.md dtype contract: numeric dtype (F64 default).
    pub(crate) dtype: TensorDtype,
    pub(crate) device: TensorDevice,
    pub(crate) device_buffer: Option<Arc<crate::metal::ResidentBuffer>>,
    /// D040: the `gpu` capabilities that authorized this device tensor and its inputs.
    pub(crate) device_grants: Vec<Arc<CapabilityToken>>,
    /// docs/authority/SPEC.md dtype contract: compact byte buffer, `prod(shape) * element_width` bytes.
    /// Element access goes through the `tensor_get_*`/`tensor_set_*` helpers
    /// in `tensor.rs`, which convert between the storage dtype and f64.
    pub(crate) data: Arc<TensorStorage>,
    pub(crate) offset: usize,
    /// docs/authority/SPEC.md STATE-tensor contract: a STATE tensor (each element is a density matrix).
    pub(crate) is_state: bool,
    pub(crate) _owner: crate::heap::Reservation,
    pub(crate) device_charge: Option<Arc<crate::heap::Reservation>>,
}

impl Tensor {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }
    pub fn ndim(&self) -> usize {
        self.ndim
    }
    pub fn dtype(&self) -> TensorDtype {
        self.dtype
    }
    pub fn device(&self) -> TensorDevice {
        self.device
    }
    pub fn is_complex(&self) -> bool {
        self.is_complex
    }
    pub fn is_state(&self) -> bool {
        self.is_state
    }
}

/// The reserved `unknown` variant tag, matching the C11 `0xFFFFFFFF`.
pub const ADT_UNKNOWN_VARIANT: u32 = 0xFFFF_FFFF;

/// A forked task handle, mirroring `struct LanaTask` in `6aacbde2f67f:vm/include/vm.h`.
/// The handle is shared between the parent VM and the worker that runs the
/// child VM: the worker writes the completion state, the parent reads it on
/// `JOIN`. The child VM itself lives in the scheduler's queue, not here.
#[derive(Debug, Clone)]
pub struct Task {
    pub id: u64,
    pub group_id: u64,
    /// The completion state, written by the worker and read by the parent.
    pub state: Arc<Mutex<TaskState>>,
    /// Signalled when the worker finishes the child VM.
    pub completed_cond: Arc<Condvar>,
    /// Set by `CANCEL`; the child VM polls it at each instruction.
    pub cancelled: Arc<AtomicBool>,
}

/// The shared completion state of a task, mirroring the `status`/`error`/
/// `result`/`completed`/`joined` fields of `LanaTask`.
#[derive(Debug, Clone)]
pub struct TaskState {
    pub status: LanaError,
    pub error: VmError,
    pub result: Value,
    pub completed: bool,
    pub joined: bool,
    pub(crate) result_root: Option<crate::vm::RootedValue>,
}

impl Task {
    /// Create a task handle with a fresh completion state.
    pub fn new(id: u64, group_id: u64) -> Self {
        Self {
            id,
            group_id,
            state: Arc::new(Mutex::new(TaskState {
                status: LanaError::Ok,
                error: VmError::default(),
                result: Value::null(),
                completed: false,
                joined: false,
                result_root: None,
            })),
            completed_cond: Arc::new(Condvar::new()),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }
}

/// The reactive-node kind, matching `LanaReactiveKind` in
/// `6aacbde2f67f:vm/include/value.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ReactiveKind {
    Root = 0,
    Binary,
    Compare,
    Unary,
    Train,
    ObjectMethod,
}

/// The relationship kind, matching `LanaRelationshipKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RelationshipKind {
    Exact = 0,
    SameDependency,
    ExplicitJoint,
}

/// One historical version of a reactive node, matching `LanaReactiveVersion`.
#[derive(Debug, Clone)]
pub struct ReactiveVersion {
    pub revision: u64,
    pub value: Option<Value>,
}

/// A reactive dependency node, matching `struct LanaReactive` in
/// `6aacbde2f67f:vm/include/value.h`. Inputs reference pre-existing nodes, but captured
/// values and history can contain cyclic containers. The node is wrapped in a
/// `Mutex` because `reactive_recompute_transaction` mutates `current`,
/// `history`, and `revision` in place, and a value graph carrying a reactive
/// node can cross a task boundary.
#[derive(Debug)]
pub struct Reactive {
    pub id: u64,
    pub dependency_id: u64,
    pub revision: u64,
    pub kind: ReactiveKind,
    pub relationship: RelationshipKind,
    pub exactness: DerivationExactness,
    pub operation: u32,
    pub inputs: [Option<Arc<Mutex<Reactive>>>; 2],
    pub constants: [Option<Value>; 2],
    pub current: Option<Value>,
    pub history: Vec<ReactiveVersion>,
    /// docs/authority/SPEC.md incremental-training contract: a training data root accepts a single [x, target] observation
    /// on `observe` (its support is structural, not a membership test).
    pub is_training_data: bool,
}

/// A claim, matching `struct LanaClaim` in `6aacbde2f67f:vm/include/value.h`.
#[derive(Debug, Clone)]
pub struct Claim {
    pub value: Value,
    pub proposition: Arc<str>,
    pub exactness: DerivationExactness,
    pub tolerance: f64,
    pub source_valid: bool,
}

/// An effect receipt, matching `struct LanaEffectReceipt`.
#[derive(Debug, Clone)]
pub struct EffectReceipt {
    pub revision: u64,
    pub result: Value,
}

/// A planned effect, matching `struct LanaPlannedEffect`.
///
/// The C implementation mutates `receipts` and `execution_count` in place when
/// an effect executes; the Rust VM wraps them in a `Mutex` so a plan shared
/// across cloned values (via `Arc`) still observes the mutation.
#[derive(Debug)]
pub struct PlannedEffect {
    pub id: u64,
    pub kind: Arc<str>,
    pub payload: Value,
    pub state: Mutex<PlannedEffectState>,
}

/// The mutable execution state of a planned effect, guarded by the effect's
/// mutex. Mirrors the `receipts`/`execution_count` fields of
/// `LanaPlannedEffect` that `lana_vm_execute_planned_effect` mutates in place.
#[derive(Debug, Default)]
pub struct PlannedEffectState {
    pub receipts: Vec<EffectReceipt>,
    pub execution_count: usize,
}

/// A shared-information capability token, matching `struct LanaCapabilityToken`
/// in `6aacbde2f67f:runtime/c/shared.c`.
#[derive(Debug)]
pub struct CapabilityToken {
    pub shared: Arc<SharedInformation>,
    pub id: u64,
    pub permissions: u32,
    pub revoked: AtomicBool,
}

/// Capability permission bits, matching `LanaCapability` in
/// `6aacbde2f67f:runtime/include/shared.h`.
pub const LANA_CAPABILITY_READ: u32 = 1 << 0;
pub const LANA_CAPABILITY_OBSERVE: u32 = 1 << 1;
pub const LANA_CAPABILITY_ADMIN: u32 = 1 << 2;

/// One observation pending against a shared-information cell, matching
/// `LanaSharedObservation` in `6aacbde2f67f:runtime/c/shared.c`.
#[derive(Debug, Clone)]
pub struct SharedObservation {
    pub effective_time: f64,
    pub sequence: u64,
    pub evidence: Value,
}

/// One committed version of a shared-information cell, matching
/// `LanaSharedVersion`.
#[derive(Debug, Clone)]
pub struct SharedVersion {
    pub effective_time: f64,
    pub observation_sequence: u64,
    pub snapshot: Value,
}

/// A committed set of versions, matching `LanaSharedCommit`.
#[derive(Debug, Clone)]
pub struct SharedCommit {
    pub revision: u64,
    pub versions: Vec<SharedVersion>,
}

/// The mutable state of a shared-information cell, guarded by the cell's
/// mutex. Mirrors the fields of `LanaSharedInformation` that are read and
/// written under `shared->mutex` in `6aacbde2f67f:runtime/c/shared.c`.
#[derive(Debug, Default)]
pub struct SharedState {
    pub capability_epoch: u64,
    pub next_capability_id: u64,
    pub next_observation_sequence: u64,
    pub capabilities: Vec<Arc<CapabilityToken>>,
    pub observations: Vec<SharedObservation>,
    pub current: Option<SharedCommit>,
}

/// A shared-information cell, matching `struct LanaSharedInformation` in
/// `6aacbde2f67f:runtime/c/shared.c`. The C implementation keeps a per-version storage VM so the
/// mark-sweep GC can trace cloned snapshots; the Rust VM's `Arc`-based values
/// are self-contained, so the snapshots are stored directly and the transient
/// clone/recompute happens against the caller's VM.
#[derive(Debug)]
pub struct SharedInformation {
    pub identity: u64,
    pub base_snapshot: Value,
    pub state: Mutex<SharedState>,
    pub condition: Condvar,
}

/// The runtime value: a kind plus provenance metadata, mirroring the C11
/// `Value` struct (type tag + derivation/reactive/claim/planned_effect).
#[derive(Debug, Clone)]
pub struct Value {
    pub kind: ValueKind,
    pub derivation: Option<Arc<Derivation>>,
    pub reactive: Option<Arc<Mutex<Reactive>>>,
    pub claim: Option<Arc<Claim>>,
    pub planned_effect: Option<Arc<PlannedEffect>>,
}

/// Task-owned storage. References are weak so class cycles do not retain a task.
#[derive(Debug)]
pub struct ClassObject {
    pub(crate) fields: Mutex<Vec<Option<Value>>>,
    pub(crate) initialized: AtomicBool,
    pub(crate) generation: std::sync::atomic::AtomicU8,
    pub(crate) remembered: AtomicBool,
    pub(crate) reference: Weak<ClassReference>,
    pub(crate) _allocation: crate::heap::Reservation,
}

impl ClassObject {
    pub(crate) fn set_field(&self, index: usize, value: Value) {
        self._allocation.heap().bump_mutation_epoch();
        if self.generation.load(Ordering::Acquire) == crate::heap::Generation::Old as u8 {
            self.remembered.store(true, Ordering::Release);
        }
        self.fields.lock().unwrap()[index] = Some(value);
    }
}

#[derive(Debug)]
pub struct ClassReference {
    pub(crate) descriptor: Arc<lana_bytecode::objects::Descriptor>,
    pub(crate) owner: Arc<()>,
    pub(crate) object: Weak<ClassObject>,
}

/// Constructed only by the checked object runtime. Fields cannot be replaced.
#[derive(Debug)]
pub struct ObjectValue {
    pub(crate) descriptor: Arc<lana_bytecode::objects::Descriptor>,
    pub(crate) fields: Vec<Value>,
}

/// The value payload, mirroring the C11 `Value.as` union.
#[derive(Debug, Clone)]
pub enum ValueKind {
    Null,
    Number(f64),
    Bool(bool),
    String(Arc<str>),
    State(StateValue),
    Distribution {
        p0: f64,
        p1: f64,
    },
    Sample(i32),
    Joint(Arc<JointState>),
    Kernel(Arc<FiniteKernel>),
    Network(Arc<FiniteNetwork>),
    Array(Arc<Mutex<Array>>),
    Function(u32),
    Task(Arc<Task>),
    StateDist(Arc<StateDist>),
    Map(Arc<Mutex<Map>>),
    Possibility(Arc<Possibility>),
    PathSet(Arc<PathSet>),
    Capability(Arc<CapabilityToken>),
    Adt(Arc<Adt>),
    Tensor(Arc<Tensor>),
    NQubitState(Arc<Tensor>),
    Povm(Arc<Tensor>),
    Channel(Arc<Tensor>),
    Observable(Arc<Tensor>),
    Lazy {
        function: u32,
        bound: usize,
    },
    Generator(Arc<Mutex<Generator>>),
    Future(Arc<Mutex<Future>>),
    Set(Arc<Mutex<Set>>),
    Regex(Arc<Regex>),
    /// D047: an opaque tensor cache, shared by every copy of the value.
    TensorCache(Arc<Mutex<crate::tensor_cache::TensorCache>>),
    Optimizer(Arc<Optimizer>),
    TrainingResult(Arc<TrainingResult>),
    InferenceAlgorithm(Arc<InferenceAlgorithm>),
    Posterior(Arc<Posterior>),
    Dataset(Arc<Dataset>),
    ObjectValue(Arc<ObjectValue>),
    ClassObject(Arc<ClassReference>),
}

impl Value {
    pub fn null() -> Self {
        Self {
            kind: ValueKind::Null,
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn number(number: f64) -> Self {
        Self {
            kind: ValueKind::Number(number),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn boolean(boolean: bool) -> Self {
        Self {
            kind: ValueKind::Bool(boolean),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn string(string: Arc<str>) -> Self {
        Self {
            kind: ValueKind::String(string),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn state(state: StateValue) -> Self {
        Self {
            kind: ValueKind::State(state),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn distribution(p0: f64, p1: f64) -> Self {
        Self {
            kind: ValueKind::Distribution { p0, p1 },
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn sample(sample: i32) -> Self {
        Self {
            kind: ValueKind::Sample(sample),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn array(array: Arc<Mutex<Array>>) -> Self {
        if let Ok(value) = array.try_lock() {
            value
                .cycle
                .bind(crate::heap::CycleWeak::Array(Arc::downgrade(&array)));
        }
        Self {
            kind: ValueKind::Array(array),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn function(function: u32) -> Self {
        Self {
            kind: ValueKind::Function(function),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn kernel(kernel: Arc<FiniteKernel>) -> Self {
        Self {
            kind: ValueKind::Kernel(kernel),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn network(network: Arc<FiniteNetwork>) -> Self {
        Self {
            kind: ValueKind::Network(network),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn task(task: Arc<Task>) -> Self {
        Self {
            kind: ValueKind::Task(task),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn state_dist(distribution: Arc<StateDist>) -> Self {
        Self {
            kind: ValueKind::StateDist(distribution),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn map(map: Arc<Mutex<Map>>) -> Self {
        if let Ok(value) = map.try_lock() {
            value
                .cycle
                .bind(crate::heap::CycleWeak::Map(Arc::downgrade(&map)));
        }
        Self {
            kind: ValueKind::Map(map),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn possibility(possibility: Arc<Possibility>) -> Self {
        Self {
            kind: ValueKind::Possibility(possibility),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn paths(paths: Arc<PathSet>) -> Self {
        Self {
            kind: ValueKind::PathSet(paths),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn joint(joint: Arc<JointState>) -> Self {
        Self {
            kind: ValueKind::Joint(joint),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn capability(capability: Arc<CapabilityToken>) -> Self {
        Self {
            kind: ValueKind::Capability(capability),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn adt(adt: Arc<Adt>) -> Self {
        Self {
            kind: ValueKind::Adt(adt),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn tensor(tensor: Arc<Tensor>) -> Self {
        Self {
            kind: ValueKind::Tensor(tensor),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn nqubit_state(tensor: Arc<Tensor>) -> Self {
        Self {
            kind: ValueKind::NQubitState(tensor),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn povm(tensor: Arc<Tensor>) -> Self {
        Self {
            kind: ValueKind::Povm(tensor),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn channel(tensor: Arc<Tensor>) -> Self {
        Self {
            kind: ValueKind::Channel(tensor),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn observable(tensor: Arc<Tensor>) -> Self {
        Self {
            kind: ValueKind::Observable(tensor),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn lazy(function: u32, bound: usize) -> Self {
        Self {
            kind: ValueKind::Lazy { function, bound },
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn generator(generator: Arc<Mutex<Generator>>) -> Self {
        Self {
            kind: ValueKind::Generator(generator),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn future(future: Arc<Mutex<Future>>) -> Self {
        Self {
            kind: ValueKind::Future(future),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn set(set: Arc<Mutex<Set>>) -> Self {
        if let Ok(value) = set.try_lock() {
            value
                .cycle
                .bind(crate::heap::CycleWeak::Set(Arc::downgrade(&set)));
        }
        Self {
            kind: ValueKind::Set(set),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn regex(regex: Arc<Regex>) -> Self {
        Self {
            kind: ValueKind::Regex(regex),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn optimizer(optimizer: Arc<Optimizer>) -> Self {
        Self {
            kind: ValueKind::Optimizer(optimizer),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn training_result(result: Arc<TrainingResult>) -> Self {
        Self {
            kind: ValueKind::TrainingResult(result),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn inference_algorithm(algorithm: Arc<InferenceAlgorithm>) -> Self {
        Self {
            kind: ValueKind::InferenceAlgorithm(algorithm),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn posterior(posterior: Arc<Posterior>) -> Self {
        Self {
            kind: ValueKind::Posterior(posterior),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    pub fn dataset(dataset: Arc<Dataset>) -> Self {
        Self {
            kind: ValueKind::Dataset(dataset),
            derivation: None,
            reactive: None,
            claim: None,
            planned_effect: None,
        }
    }

    /// The stable type tag, matching `ValueType` in `6aacbde2f67f:vm/include/value.h`.
    pub fn value_type(&self) -> ValueType {
        match self.kind {
            ValueKind::Null => ValueType::Null,
            ValueKind::Number(_) => ValueType::Number,
            ValueKind::Bool(_) => ValueType::Bool,
            ValueKind::String(_) => ValueType::String,
            ValueKind::State(_) => ValueType::State,
            ValueKind::Distribution { .. } => ValueType::Distribution,
            ValueKind::Sample(_) => ValueType::Sample,
            ValueKind::Joint(_) => ValueType::JointState,
            ValueKind::Kernel(_) => ValueType::Kernel,
            ValueKind::Network(_) => ValueType::Network,
            ValueKind::Array(_) => ValueType::Array,
            ValueKind::Function(_) => ValueType::Function,
            ValueKind::Task(_) => ValueType::Task,
            ValueKind::StateDist(_) => ValueType::StateDist,
            ValueKind::Map(_) => ValueType::Map,
            ValueKind::Possibility(ref value) => {
                if value.weights.is_some() {
                    ValueType::Distribution
                } else {
                    ValueType::Possibility
                }
            }
            ValueKind::PathSet(_) => ValueType::PathSet,
            ValueKind::Capability(_) => ValueType::SharedCapability,
            ValueKind::Adt(_) => ValueType::Adt,
            ValueKind::Tensor(_) => ValueType::Tensor,
            ValueKind::NQubitState(_) => ValueType::NQubitState,
            ValueKind::Povm(_) => ValueType::Povm,
            ValueKind::Channel(_) => ValueType::Channel,
            ValueKind::Observable(_) => ValueType::Observable,
            ValueKind::Lazy { .. } => ValueType::Lazy,
            ValueKind::Generator(_) => ValueType::Generator,
            ValueKind::Future(_) => ValueType::Future,
            ValueKind::Set(_) => ValueType::Set,
            ValueKind::Regex(_) => ValueType::Regex,
            ValueKind::TensorCache(_) => ValueType::TensorCache,
            ValueKind::Optimizer(_) => ValueType::Optimizer,
            ValueKind::TrainingResult(_) => ValueType::TrainingResult,
            ValueKind::InferenceAlgorithm(_) => ValueType::InferenceAlgorithm,
            ValueKind::Posterior(_) => ValueType::Posterior,
            ValueKind::Dataset(_) => ValueType::Dataset,
            ValueKind::ObjectValue(_) => ValueType::ObjectValue,
            ValueKind::ClassObject(_) => ValueType::ClassObject,
        }
    }

    /// The stable type name, matching `lana_value_type_name` in `6aacbde2f67f:vm/c/value.c`.
    pub fn type_name(&self) -> &'static str {
        match self.kind {
            ValueKind::Null => "null",
            ValueKind::Number(_) => "number",
            ValueKind::Bool(_) => "bool",
            ValueKind::String(_) => "string",
            ValueKind::State(_) => "state",
            ValueKind::Distribution { .. } => "distribution",
            ValueKind::Sample(_) => "sample",
            ValueKind::Joint(_) => "joint_state",
            ValueKind::Kernel(_) => "kernel",
            ValueKind::Network(_) => "network",
            ValueKind::Array(_) => "array",
            ValueKind::Function(_) => "function",
            ValueKind::Task(_) => "task",
            ValueKind::StateDist(_) => "state_dist",
            ValueKind::Map(_) => "map",
            ValueKind::Possibility(ref value) => {
                if value.weights.is_some() {
                    "distribution"
                } else {
                    "possibility"
                }
            }
            ValueKind::PathSet(_) => "paths",
            ValueKind::Capability(_) => "shared_capability",
            ValueKind::Adt(_) => "adt",
            ValueKind::Tensor(_) => "tensor",
            ValueKind::NQubitState(_) => "nqubit_state",
            ValueKind::Povm(_) => "povm",
            ValueKind::Channel(_) => "channel",
            ValueKind::Observable(_) => "observable",
            ValueKind::Lazy { .. } => "lazy",
            ValueKind::Generator(_) => "generator",
            ValueKind::Future(_) => "future",
            ValueKind::Set(_) => "set",
            ValueKind::Regex(_) => "regex",
            ValueKind::TensorCache(_) => "tensor_cache",
            ValueKind::Optimizer(_) => "optimizer",
            ValueKind::TrainingResult(_) => "training_result",
            ValueKind::InferenceAlgorithm(_) => "inference_algorithm",
            ValueKind::Posterior(_) => "posterior",
            ValueKind::Dataset(_) => "dataset",
            ValueKind::ObjectValue(_) => "value",
            ValueKind::ClassObject(_) => "class",
        }
    }

    /// The numeric payload, mirroring `value->as.number`. Callers check the
    /// type first.
    pub fn as_number(&self) -> f64 {
        match self.kind {
            ValueKind::Number(number) => number,
            _ => 0.0,
        }
    }

    /// The boolean payload, mirroring `value->as.boolean`.
    pub fn as_bool(&self) -> bool {
        match self.kind {
            ValueKind::Bool(boolean) => boolean,
            _ => false,
        }
    }

    /// The string payload, mirroring `value->as.string`.
    pub fn as_string(&self) -> Arc<str> {
        match &self.kind {
            ValueKind::String(string) => string.clone(),
            _ => Arc::from(""),
        }
    }

    /// The state payload, mirroring `value->as.state`. Callers check the type
    /// first.
    pub fn as_state(&self) -> &StateValue {
        match &self.kind {
            ValueKind::State(state) => state,
            _ => unreachable!("as_state on non-state value"),
        }
    }

    /// Conservative convenience query. VM boundaries use the fallible check.
    pub fn is_unresolved(&self) -> bool {
        self.check_resolved(256 * 1024 * 1024).is_err()
    }

    pub fn check_resolved(&self, limit: usize) -> Result<(), LanaError> {
        self.check_graph(limit, LanaError::UnresolvedValue, false)
    }

    pub(crate) fn check_dataset_key(&self, limit: usize) -> Result<(), LanaError> {
        self.check_graph(limit, LanaError::UnresolvedValue, true)
    }

    pub fn check_capabilities(&self, limit: usize) -> Result<(), LanaError> {
        self.check_graph(limit, LanaError::ClaimRevoked, false)
    }

    pub(crate) fn container_identity(&self) -> Option<usize> {
        match &self.kind {
            ValueKind::Array(v) => Some(Arc::as_ptr(v) as usize),
            ValueKind::Map(v) => Some(Arc::as_ptr(v) as usize),
            ValueKind::Set(v) => Some(Arc::as_ptr(v) as usize),
            ValueKind::Joint(v) => Some(Arc::as_ptr(v) as usize),
            ValueKind::Possibility(v) => Some(Arc::as_ptr(v) as usize),
            ValueKind::PathSet(v) => Some(Arc::as_ptr(v) as usize),
            ValueKind::Adt(v) => Some(Arc::as_ptr(v) as usize),
            ValueKind::ObjectValue(v) => Some(Arc::as_ptr(v) as usize),
            ValueKind::ClassObject(v) => Some(v.object.as_ptr() as usize),
            _ => None,
        }
    }

    pub(crate) fn inspection_child(&self, index: usize) -> Option<Value> {
        match &self.kind {
            ValueKind::Array(v) => v.lock().unwrap().items.get(index).cloned(),
            ValueKind::Map(v) => v
                .lock()
                .unwrap()
                .entries
                .get(index)
                .map(|e| e.value.clone()),
            ValueKind::Set(v) => v.lock().unwrap().items.get(index).cloned(),
            ValueKind::Adt(v) => v.fields.get(index).cloned(),
            ValueKind::ObjectValue(v) => v.fields.get(index).cloned(),
            ValueKind::ClassObject(v) => v
                .object
                .upgrade()
                .and_then(|o| o.fields.lock().unwrap().get(index).cloned().flatten()),
            ValueKind::Possibility(v) => v.values.get(index).cloned(),
            ValueKind::PathSet(v) => v.alternatives.get(index).map(|a| a.result.clone()),
            ValueKind::Joint(v) => {
                if let Some(value) = v.values.get(index) {
                    return Some(value.clone());
                }
                let index = index - v.values.len();
                let width = v.names.len();
                if width == 0 {
                    return None;
                }
                v.rows
                    .get(index / width)
                    .and_then(|r| r.values.get(index % width))
                    .cloned()
            }
            _ => None,
        }
    }

    fn check_graph(
        &self,
        limit: usize,
        rejected: LanaError,
        dataset_key: bool,
    ) -> Result<(), LanaError> {
        fn resolved(value: &Value) -> Value {
            value
                .reactive
                .as_ref()
                .and_then(|r| r.lock().unwrap().current.clone())
                .unwrap_or_else(|| value.clone())
        }
        fn check(value: &Value, rejected: LanaError, dataset_key: bool) -> Result<(), LanaError> {
            let bad = match &value.kind {
                ValueKind::Joint(_) | ValueKind::StateDist(_) | ValueKind::Distribution { .. } => {
                    dataset_key
                }
                ValueKind::Possibility(_) | ValueKind::PathSet(_) => {
                    rejected == LanaError::UnresolvedValue
                }
                ValueKind::Capability(v) => {
                    rejected == LanaError::ClaimRevoked && v.revoked.load(Ordering::Acquire)
                }
                _ => false,
            };
            if bad {
                Err(rejected)
            } else {
                Ok(())
            }
        }
        let root = resolved(self);
        check(&root, rejected, dataset_key)?;
        if root.container_identity().is_none() {
            return Ok(());
        }
        let budget = crate::heap::Heap::new(limit);
        let mut stack = crate::heap::Buffer::new(&budget, 1, 0)?;
        let mut seen = crate::heap::Buffer::new(&budget, 0, 0)?;
        stack.push(PrintFrame {
            value: root,
            next: 0,
            identity: None,
        })?;
        while let Some(frame) = stack.last_mut() {
            // A definite class identity stays definite when a field holds Information.
            if rejected == LanaError::UnresolvedValue
                && matches!(frame.value.kind, ValueKind::ClassObject(_))
            {
                stack.pop();
                continue;
            }
            if frame.identity.is_none() {
                check(&frame.value, rejected, dataset_key)?;
                let Some(identity) = frame.value.container_identity() else {
                    stack.pop();
                    continue;
                };
                // ponytail: bounded linear identity lookup; use a budgeted hash
                // table if graph inspection becomes a measured bottleneck.
                if seen.contains(&identity) {
                    stack.pop();
                    continue;
                }
                seen.push(identity)?;
                frame.identity = Some(identity);
            }
            if let Some(child) = frame.value.inspection_child(frame.next) {
                frame.next += 1;
                stack.push(PrintFrame {
                    value: resolved(&child),
                    next: 0,
                    identity: None,
                })?;
            } else {
                stack.pop();
            }
        }
        Ok(())
    }

    /// Render the value exactly as `lana_value_print` in `6aacbde2f67f:vm/c/value.c`.
    pub fn print(&self) -> String {
        self.try_print(usize::MAX)
            .unwrap_or_else(|_| "<out-of-memory>".into())
    }

    /// Render without recursively locking containers or traversing cycles.
    pub fn try_print(&self, limit: usize) -> Result<String, LanaError> {
        let mut out = PrintOutput {
            text: String::new(),
            limit,
            failed: false,
        };
        let mut stack = Vec::new();
        let frame_size = std::mem::size_of::<PrintFrame>();
        if frame_size > limit {
            return Err(LanaError::Oom);
        }
        stack.try_reserve_exact(1).map_err(|_| LanaError::Oom)?;
        stack.push(PrintFrame {
            value: self.clone(),
            next: 0,
            identity: None,
        });
        while !stack.is_empty() {
            out.limit = limit.saturating_sub(stack.capacity() * frame_size);
            if out.failed {
                return Err(LanaError::Oom);
            }
            let frame_index = stack.len() - 1;
            let identity = match &stack[frame_index].value.kind {
                ValueKind::Array(value) => Some(Arc::as_ptr(value) as usize),
                ValueKind::Map(value) => Some(Arc::as_ptr(value) as usize),
                ValueKind::Set(value) => Some(Arc::as_ptr(value) as usize),
                ValueKind::Joint(value) => Some(Arc::as_ptr(value) as usize),
                ValueKind::Possibility(value) => Some(Arc::as_ptr(value) as usize),
                ValueKind::PathSet(value) => Some(Arc::as_ptr(value) as usize),
                ValueKind::Adt(value) => Some(Arc::as_ptr(value) as usize),
                _ => None,
            };
            let Some(identity) = identity else {
                stack[frame_index].value.print_into(&mut out);
                stack.pop();
                continue;
            };
            // ponytail: linear ancestor scan; replace with a budgeted index if
            // deep-graph rendering becomes a measured performance bottleneck.
            if stack[frame_index].identity.is_none()
                && stack[..frame_index]
                    .iter()
                    .any(|frame| frame.identity == Some(identity))
            {
                out.push_str("<cycle>");
                stack.pop();
                continue;
            }
            let frame = &mut stack[frame_index];
            if frame.identity.is_none() {
                frame.identity = Some(identity);
                match &frame.value.kind {
                    ValueKind::Array(_) => out.push('['),
                    ValueKind::Map(_) => out.push('{'),
                    ValueKind::Set(_) => out.push_str("set{"),
                    ValueKind::Joint(_) => out.push_str("joint_state{"),
                    ValueKind::Possibility(value) => {
                        out.push_str(if value.weights.is_some() {
                            "distribution{"
                        } else {
                            "possibility{"
                        });
                    }
                    ValueKind::PathSet(_) => out.push_str("paths{"),
                    ValueKind::Adt(adt) => {
                        use std::fmt::Write;
                        let _ = write!(out, "adt(variant={}){{", adt.variant);
                    }
                    _ => unreachable!(),
                }
            }
            let index = frame.next;
            let (child, key, guard) = match &frame.value.kind {
                ValueKind::Array(value) => {
                    (value.lock().unwrap().items.get(index).cloned(), None, None)
                }
                ValueKind::Set(value) => {
                    (value.lock().unwrap().items.get(index).cloned(), None, None)
                }
                ValueKind::Map(value) => {
                    let value = value.lock().unwrap();
                    match value.entries.get(index) {
                        Some(entry) => (Some(entry.value.clone()), Some(entry.key.clone()), None),
                        None => (None, None, None),
                    }
                }
                ValueKind::Joint(value) => match value.names.get(index) {
                    Some(key) => (
                        Some(
                            value
                                .values
                                .get(index)
                                .cloned()
                                .unwrap_or_else(|| Value::string(Arc::from("<finite-law>"))),
                        ),
                        Some(key.clone()),
                        None,
                    ),
                    None => (None, None, None),
                },
                ValueKind::Possibility(value) => (value.values.get(index).cloned(), None, None),
                ValueKind::PathSet(value) => match value.alternatives.get(index) {
                    Some(alternative) => (
                        Some(alternative.result.clone()),
                        None,
                        Some(alternative.guard),
                    ),
                    None => (None, None, None),
                },
                ValueKind::Adt(value) => (value.fields.get(index).cloned(), None, None),
                _ => unreachable!(),
            };
            if let Some(child) = child {
                if index != 0 {
                    out.push_str(", ");
                }
                if let Some(key) = key {
                    let quoted = matches!(frame.value.kind, ValueKind::Map(_));
                    if quoted {
                        out.push('"');
                    }
                    out.push_str(&key);
                    if quoted {
                        out.push('"');
                    }
                    out.push_str(": ");
                }
                if let Some(guard) = guard {
                    out.push_str(if guard { "true => " } else { "false => " });
                }
                frame.next += 1;
                if stack.len() == stack.capacity() {
                    let capacity = stack.capacity().checked_mul(2).ok_or(LanaError::Oom)?;
                    let bytes = capacity.checked_mul(frame_size).ok_or(LanaError::Oom)?;
                    if bytes > limit.saturating_sub(out.text.capacity()) {
                        return Err(LanaError::Oom);
                    }
                    stack
                        .try_reserve_exact(capacity - stack.len())
                        .map_err(|_| LanaError::Oom)?;
                }
                stack.push(PrintFrame {
                    value: child,
                    next: 0,
                    identity: None,
                });
            } else {
                out.push(if matches!(frame.value.kind, ValueKind::Array(_)) {
                    ']'
                } else {
                    '}'
                });
                stack.pop();
            }
        }
        if out.failed {
            Err(LanaError::Oom)
        } else {
            Ok(out.text)
        }
    }

    fn print_into(&self, out: &mut PrintOutput) {
        use std::fmt::Write;
        match &self.kind {
            ValueKind::Null => out.push_str("null"),
            ValueKind::Number(number) => out.push_str(&lana_bytecode::format_g(*number)),
            ValueKind::Bool(boolean) => out.push_str(if *boolean { "true" } else { "false" }),
            ValueKind::String(string) => out.push_str(string),
            ValueKind::State(state) => {
                let _ = write!(
                    out,
                    "state(p={}, d_re={}, d_im={})",
                    lana_bytecode::format_g(state.state.p),
                    lana_bytecode::format_g(state.state.d_re),
                    lana_bytecode::format_g(state.state.d_im)
                );
            }
            ValueKind::Distribution { p0, p1 } => {
                let _ = write!(
                    out,
                    "distribution(p0={}, p1={})",
                    lana_bytecode::format_g(*p0),
                    lana_bytecode::format_g(*p1)
                );
            }
            ValueKind::Sample(sample) => {
                let _ = write!(out, "{sample}");
            }
            ValueKind::Joint(_) => unreachable!("container handled by iterative renderer"),
            ValueKind::Kernel(_) => out.push_str("kernel"),
            ValueKind::Network(_) => out.push_str("network"),
            ValueKind::Array(_) => unreachable!("container handled by iterative renderer"),
            ValueKind::Function(function) => {
                let _ = write!(out, "function({function})");
            }
            ValueKind::Task(task) => {
                let _ = write!(out, "task({})", task.id);
            }
            ValueKind::StateDist(_) => out.push_str("state_dist"),
            ValueKind::Map(_) => unreachable!("container handled by iterative renderer"),
            ValueKind::Possibility(_) => unreachable!("container handled by iterative renderer"),
            ValueKind::PathSet(_) => unreachable!("container handled by iterative renderer"),
            ValueKind::Capability(_) => out.push_str("shared_capability"),
            ValueKind::Adt(_) => unreachable!("container handled by iterative renderer"),
            ValueKind::Tensor(tensor) => {
                tensor_print_rec(tensor, 0, tensor.offset, out);
            }
            ValueKind::NQubitState(tensor) => {
                tensor_print_rec(tensor, 0, tensor.offset, out);
            }
            ValueKind::Povm(tensor) => {
                tensor_print_rec(tensor, 0, tensor.offset, out);
            }
            ValueKind::Channel(tensor) => {
                tensor_print_rec(tensor, 0, tensor.offset, out);
            }
            ValueKind::Observable(tensor) => {
                tensor_print_rec(tensor, 0, tensor.offset, out);
            }
            ValueKind::Lazy { function, bound } => {
                let _ = write!(out, "lazy(function={function}, bound={bound})");
            }
            ValueKind::Generator(generator) => {
                let generator = generator.lock().unwrap();
                let _ = write!(
                    out,
                    "generator(function={}, exhausted={})",
                    generator.function, generator.exhausted
                );
            }
            ValueKind::Future(future) => {
                let future = future.lock().unwrap();
                let _ = write!(
                    out,
                    "future(function={}, exhausted={}, ready={})",
                    future.function, future.exhausted, future.ready
                );
            }
            ValueKind::Set(_) => unreachable!("container handled by iterative renderer"),
            ValueKind::Regex(regex) => {
                let _ = write!(out, "regex(insts={})", regex.insts.len());
            }
            ValueKind::TensorCache(_) => out.push_str("tensor_cache"),
            ValueKind::Optimizer(optimizer) => {
                let _ = write!(
                    out,
                    "optimizer(name={}, learning_rate={}, momentum={}, beta1={}, beta2={}, epsilon={})",
                    optimizer.name,
                    lana_bytecode::format_g(optimizer.learning_rate),
                    lana_bytecode::format_g(optimizer.momentum),
                    lana_bytecode::format_g(optimizer.beta1),
                    lana_bytecode::format_g(optimizer.beta2),
                    lana_bytecode::format_g(optimizer.epsilon)
                );
            }
            ValueKind::TrainingResult(result) => {
                let _ = write!(
                    out,
                    "training_result(steps={})",
                    result.steps.lock().unwrap().items.len()
                );
            }
            ValueKind::InferenceAlgorithm(algorithm) => {
                let _ = write!(
                    out,
                    "inference_algorithm(name={}, family={}, samples={}, burn_in={}, iterations={})",
                    algorithm.name,
                    algorithm.family.as_deref().unwrap_or(""),
                    lana_bytecode::format_g(algorithm.samples),
                    lana_bytecode::format_g(algorithm.burn_in),
                    lana_bytecode::format_g(algorithm.iterations)
                );
            }
            ValueKind::Posterior(posterior) => {
                let _ = write!(
                    out,
                    "posterior(steps={})",
                    posterior.steps.lock().unwrap().items.len()
                );
            }
            ValueKind::ClassObject(value) => {
                let _ = write!(out, "class<{}>", value.descriptor.qualified_name);
            }
            ValueKind::ObjectValue(value) => {
                let _ = write!(out, "value<{}>", value.descriptor.qualified_name);
            }
            ValueKind::Dataset(dataset) => {
                let _ = write!(out, "dataset(op={})", dataset.op as i32);
            }
        }
    }
}

impl From<&lana_bytecode::Value> for Value {
    /// Convert a constant-pool value into a runtime value.
    fn from(constant: &lana_bytecode::Value) -> Self {
        match constant {
            lana_bytecode::Value::Null => Value::null(),
            lana_bytecode::Value::Number(number) => Value::number(*number),
            lana_bytecode::Value::Bool(boolean) => Value::boolean(*boolean),
            lana_bytecode::Value::String(string) => Value::string(Arc::from(string.as_str())),
        }
    }
}

/// Recursively render a tensor, mirroring `tensor_print_rec` in `6aacbde2f67f:vm/c/value.c`.
/// Nested `[...]` with `, ` separators; real elements use `%.12g`, complex
/// elements render as `[re, im]` with `%.12g` each. A 0-d tensor prints its
/// single scalar (or `[re, im]` pair) with no brackets.
fn tensor_print_rec(tensor: &Tensor, dim: usize, offset: usize, out: &mut PrintOutput) {
    if out.failed {
        return;
    }
    use std::fmt::Write;
    if dim == tensor.ndim {
        if tensor.is_complex {
            let _ = write!(
                out,
                "[{}, {}]",
                lana_bytecode::format_g(tensor_get_real(tensor, offset)),
                lana_bytecode::format_g(tensor_get_imag(tensor, offset))
            );
        } else {
            out.push_str(&lana_bytecode::format_g(tensor_get_real(tensor, offset)));
        }
        return;
    }
    out.push('[');
    for i in 0..tensor.shape[dim] {
        if i > 0 {
            out.push_str(", ");
        }
        tensor_print_rec(tensor, dim + 1, offset + i * tensor.strides[dim], out);
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_map_lookups_match_a_scan_and_the_index_is_charged() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let mut map = Map::new(&heap, 0).unwrap();
        let key = |i: usize| Arc::<str>::from(format!("k{i}"));
        for i in 0..1000 {
            map.set(key(i), Value::number(i as f64), true).unwrap();
            if i + 1 == MAP_INDEX_MIN - 1 {
                assert!(map.index.is_none());
            }
        }
        let (slots, covered) = map.index.as_ref().unwrap();
        assert_eq!((slots.len(), *covered), (2048, 1000));
        // Replacing keeps the position; a repeated key is rejected on request.
        map.set(key(7), Value::number(-7.0), false).unwrap();
        assert_eq!(map.set(key(8), Value::null(), true), Err(LanaError::Key));
        assert_eq!(map.entries().len(), 1000);
        for i in 0..1000 {
            let want = if i == 7 { -7.0 } else { i as f64 };
            assert!(matches!(map.get(&key(i)).unwrap().kind, ValueKind::Number(v) if v == want));
            assert_eq!(&*map.entries()[i].key, &*key(i));
        }
        assert!(!map.has("k1000") && map.get("absent").is_none());
        // A table that no longer covers every entry is not used, and lookups stay correct.
        map.entries.truncate(10);
        map.index = None;
        map.push_unique(key(5000), Value::null()).unwrap();
        assert!(map.has("k5000") && map.has("k9") && !map.has("k10"));
        // The table counts against the heap: dropping the map releases it with the entries.
        let before = heap.live_bytes();
        let mut big = Map::new(&heap, 0).unwrap();
        for i in 0..64 {
            big.push_unique(key(i), Value::null()).unwrap();
        }
        let with_table = heap.live_bytes();
        big.index = None;
        assert!(with_table - heap.live_bytes() >= 128 * 4);
        drop(big);
        heap.collect_strings();
        assert!(heap.live_bytes() <= before);
    }

    #[test]
    fn map_keys_cannot_bypass_the_heap_budget() {
        let heap = crate::heap::Heap::new(4096);
        let mut map = Map::new(&heap, 1).unwrap();
        let before = heap.live_bytes();
        heap.set_limit(before).unwrap();
        assert_eq!(
            map.set(Arc::from("retained key"), Value::number(1.0), false),
            Err(LanaError::Oom)
        );
        assert!(map.entries().is_empty());
        assert_eq!(heap.live_bytes(), before);
    }

    #[test]
    fn map_key_alias_owns_its_string_after_the_map_dies() {
        let heap = crate::heap::Heap::new(4096);
        let mut map = Map::new(&heap, 1).unwrap();
        map.set(Arc::from("key"), Value::null(), false).unwrap();
        let alias = map.entries()[0].key.clone();
        drop(map);
        heap.collect_strings();
        assert_eq!(heap.live_bytes(), 4);
        assert_eq!(&*alias, "key");
        drop(alias);
        heap.collect_strings();
        assert_eq!(heap.live_bytes(), 0);
    }

    #[test]
    fn print_cycles_aliases_and_deep_graphs() {
        let heap = crate::heap::Heap::new(4 * 1024 * 1024);
        let array = Arc::new(Mutex::new(Array::new(&heap, 0).unwrap()));
        let value = Value::array(array.clone());
        array.lock().unwrap().items.push(value.clone()).unwrap();
        assert_eq!(value.print(), "[<cycle>]");
        assert_eq!(value.check_resolved(4096), Ok(()));
        assert_eq!(value.check_capabilities(4096), Ok(()));
        array.lock().unwrap().items.clear();
        array
            .lock()
            .unwrap()
            .items
            .push(Value::number(1.0))
            .unwrap();
        let aliases = Value::array(Arc::new(Mutex::new(
            Array::from_items(&heap, vec![value.clone(), value]).unwrap(),
        )));
        assert_eq!(aliases.print(), "[[1], [1]]");
        assert_eq!(aliases.try_print(4).unwrap_err(), LanaError::Oom);
        let mut roots = vec![Arc::new(Mutex::new(
            Array::from_items(&heap, vec![Value::number(1.0)]).unwrap(),
        ))];
        for _ in 0..5000 {
            roots.push(Arc::new(Mutex::new(
                Array::from_items(&heap, vec![Value::array(roots.last().unwrap().clone())])
                    .unwrap(),
            )));
        }
        let root = Value::array(roots.last().unwrap().clone());
        let rendered = root.try_print(4 * 1024 * 1024).unwrap();
        assert_eq!(rendered.len(), 10003);
        assert_eq!(root.check_resolved(4 * 1024 * 1024), Ok(()));
        assert_eq!(root.check_capabilities(4 * 1024 * 1024), Ok(()));
        assert_eq!(root.check_resolved(16), Err(LanaError::Oom));
        let unknown = Value::possibility(Arc::new(Possibility {
            values: vec![Value::number(1.), Value::number(2.)],
            weights: None,
            dependency_id: 1,
            outcomes: None,
        }));
        roots[0].lock().unwrap().items[0] = Value::adt(Arc::new(Adt {
            variant: 0,
            fields: vec![unknown],
        }));
        assert_eq!(
            root.check_resolved(4 * 1024 * 1024),
            Err(LanaError::UnresolvedValue)
        );
        for root in &roots {
            root.lock().unwrap().items.clear();
        }
    }

    #[test]
    fn type_names_match_c11() {
        assert_eq!(Value::null().type_name(), "null");
        assert_eq!(Value::number(1.0).type_name(), "number");
        assert_eq!(Value::boolean(true).type_name(), "bool");
        assert_eq!(Value::string(Arc::from("x")).type_name(), "string");
        assert_eq!(Value::state(StateValue::default()).type_name(), "state");
        assert_eq!(Value::distribution(0.0, 1.0).type_name(), "distribution");
        assert_eq!(Value::sample(1).type_name(), "sample");
        assert_eq!(Value::function(0).type_name(), "function");
        assert_eq!(
            Value::state_dist(Arc::new(StateDist {
                kind: StateDistKind::Dirac(StateValue::default())
            }))
            .type_name(),
            "state_dist"
        );
        let shared = Arc::new(SharedInformation {
            identity: 1,
            base_snapshot: Value::null(),
            state: Mutex::new(SharedState::default()),
            condition: Condvar::new(),
        });
        let token = Arc::new(CapabilityToken {
            shared,
            id: 1,
            permissions: LANA_CAPABILITY_ADMIN,
            revoked: AtomicBool::new(false),
        });
        assert_eq!(Value::capability(token).type_name(), "shared_capability");
    }

    #[test]
    fn print_matches_c11_scalars() {
        assert_eq!(Value::null().print(), "null");
        assert_eq!(Value::number(0.4).print(), "0.4");
        assert_eq!(Value::number(1.0 / 3.0).print(), "0.333333333333");
        assert_eq!(Value::boolean(true).print(), "true");
        assert_eq!(Value::boolean(false).print(), "false");
        assert_eq!(Value::string(Arc::from("hello")).print(), "hello");
        assert_eq!(Value::sample(7).print(), "7");
        assert_eq!(Value::function(3).print(), "function(3)");
    }

    #[test]
    fn print_matches_c11_state() {
        let state = crate::state::StateValue {
            state: crate::state::State {
                p: 0.5,
                d_re: 0.0,
                d_im: 0.0,
            },
            indexes: crate::state::Indexes::default(),
        };
        assert_eq!(Value::state(state).print(), "state(p=0.5, d_re=0, d_im=0)");
    }

    #[test]
    fn print_matches_c11_array() {
        let heap = crate::heap::Heap::new(4096);
        let array = Arc::new(Mutex::new(
            Array::from_items(&heap, vec![Value::number(1.0), Value::boolean(true)]).unwrap(),
        ));
        assert_eq!(Value::array(array).print(), "[1, true]");
    }
}
