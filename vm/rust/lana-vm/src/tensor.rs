//! docs/authority/SPEC.md tensor contract tensor helpers, mirroring `6aacbde2f67f:vm/c/vm.c` lines 3163-3496.
//!
//! Payloads, view metadata, and scratch buffers reserve capacity on the caller's
//! heap before allocation. Each owner releases its reservation on drop; views
//! share the backing buffer and its single reservation.

use std::sync::{Arc, Mutex};

use lana_bytecode::LanaError;

use crate::backend;
use crate::metal;
use crate::value::{Map, Tensor, TensorDevice, TensorDtype, Value, ValueKind};

/// `t`, or its D053 contiguous device copy when `t` is a device view.
macro_rules! on_device {
    ($alloc:expr, $t:ident) => {
        let copy = device_view_copy($alloc, $t)?;
        let $t: &Tensor = copy.as_ref().unwrap_or($t);
    };
}

pub const TENSOR_MAX_RANK: usize = 32;

pub fn tensor_dimension(n: f64) -> Result<usize, LanaError> {
    let limit = ((usize::MAX / 2) as f64 + 1.0) * 2.0;
    if !n.is_finite() || n < 0.0 || n.floor() != n || n >= limit {
        return Err(LanaError::InvalidParameters);
    }
    Ok(n as usize)
}
/// docs/authority/SPEC.md dtype contract: convert a double to a binary16 (f16) bit pattern,
/// round-to-nearest-even. Mirrors `f64_to_f16_bits` in `6aacbde2f67f:vm/c/vm.c`.
pub fn f64_to_f16_bits(x: f64) -> u16 {
    if x.is_nan() {
        return 0x7E00;
    }
    if x.is_infinite() {
        return if x < 0.0 { 0xFC00 } else { 0x7C00 };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { 0x8000 } else { 0x0000 };
    }
    let bits = x.to_bits();
    let sign = (bits >> 63) as u32;
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let sig = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
    // Round once from the 53-bit significand: to 11 bits for a normal result, or to
    // the 2^-24 grid for a subnormal one. Rounding to 11 bits first and then to the
    // grid would round twice (0x34900001 would give 0x0004 instead of 0x0005).
    let drop = 42 + (-14 - exp).max(0);
    if drop > 53 {
        return (sign << 15) as u16; // below half the smallest subnormal: zero
    }
    let round_bit = 1u64 << (drop - 1);
    let rest = sig & ((1u64 << drop) - 1);
    let mut mant = sig >> drop;
    if rest > round_bit || (rest == round_bit && (mant & 1) != 0) {
        mant += 1;
    }
    if exp < -14 {
        // Subnormal steps of 2^-24; rounding up to 1 << 10 is the smallest normal.
        return ((sign << 15) | mant as u32) as u16;
    }
    let mut exp = exp;
    if mant == 1u64 << 11 {
        mant >>= 1;
        exp += 1;
    }
    if exp > 15 {
        return ((sign << 15) | 0x7C00) as u16; // overflow to inf
    }
    ((sign << 15) | (((exp + 15) as u32) << 10) | (mant & 0x3FF) as u32) as u16
}

/// docs/authority/SPEC.md dtype contract: convert a binary16 (f16) bit pattern to a double. Mirrors
/// `f16_to_double` in `6aacbde2f67f:vm/c/vm.c`.
pub fn f16_bits_to_f64(h: u16) -> f64 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;
    let value = if exp == 0 {
        (mant as f64) * 2f64.powi(-24)
    } else if exp == 31 {
        if mant != 0 {
            f64::NAN
        } else {
            f64::INFINITY
        }
    } else {
        (((1 << 10) | mant) as f64) * 2f64.powi(exp as i32 - 15 - 10)
    };
    if sign != 0 {
        -value
    } else {
        value
    }
}

/// docs/authority/SPEC.md dtype contract: round a double to binary16 (f16) precision, round-to-nearest-even,
/// stored back as a double. Mirrors `round_f16` in `6aacbde2f67f:vm/c/vm.c`.
pub fn round_f16(x: f64) -> f64 {
    f16_bits_to_f64(f64_to_f16_bits(x))
}

/// docs/authority/SPEC.md dtype contract: convert a double to a bfloat16 (bf16) bit pattern,
/// round-to-nearest-even. Mirrors `f64_to_bf16_bits` in `6aacbde2f67f:vm/c/vm.c`.
pub fn f64_to_bf16_bits(x: f64) -> u16 {
    if x.is_nan() {
        return 0x7FC0;
    }
    if x.is_infinite() {
        return if x < 0.0 { 0xFF80 } else { 0x7F80 };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { 0x8000 } else { 0x0000 };
    }
    let mut bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    if exp > 127 {
        return if x < 0.0 { 0xFF80 } else { 0x7F80 }; // overflow beyond fp32 range
    }
    // Round the 52-bit mantissa to 7 bits (drop 45), round-to-nearest-even.
    let low = bits & 0x1FFFFFFFFFFF;
    let half = 1u64 << 44;
    let lsb = 1u64 << 45;
    if low > half || (low == half && (bits & lsb) != 0) {
        bits += 1u64 << 45;
    }
    bits &= !0x1FFFFFFFFFFF;
    // The rounded f64 has 8 significant mantissa bits, so it converts to f32
    // exactly; bf16 is the top 16 bits of that f32 representation.
    let f = f64::from_bits(bits) as f32;
    (f.to_bits() >> 16) as u16
}

/// docs/authority/SPEC.md dtype contract: convert a bfloat16 (bf16) bit pattern to a double. bf16 is the top
/// 16 bits of an f32, so widen the f32 to f64. Mirrors `bf16_to_double` in
/// `6aacbde2f67f:vm/c/vm.c`.
pub fn bf16_bits_to_f64(h: u16) -> f64 {
    let f32_bits = (h as u32) << 16;
    f32::from_bits(f32_bits) as f64
}

/// docs/authority/SPEC.md dtype contract: round a double to bfloat16 (bf16) precision, round-to-nearest-even,
/// stored back as a double. Mirrors `round_bf16` in `6aacbde2f67f:vm/c/vm.c`.
pub fn round_bf16(x: f64) -> f64 {
    bf16_bits_to_f64(f64_to_bf16_bits(x))
}

/// docs/authority/SPEC.md dtype contract: element width in bytes for a tensor's dtype.
pub fn tensor_elem_bytes(t: &Tensor) -> usize {
    match t.dtype {
        TensorDtype::F32 | TensorDtype::U32 => 4,
        TensorDtype::F16 | TensorDtype::Bf16 => 2,
        TensorDtype::Complex => 16,
        TensorDtype::F64 => 8,
    }
}

/// docs/authority/SPEC.md dtype contract: read the real part of element `i` (absolute element index, already
/// including `offset`), converting from the storage dtype to f64. Mirrors
/// `tensor_get_real` in `6aacbde2f67f:vm/c/vm.c`.
pub fn tensor_get_real(t: &Tensor, i: usize) -> f64 {
    // Every CPU read of device memory comes through here (complex tensors never reach a device).
    if matches!(&*t.data, crate::value::TensorStorage::Device(_)) {
        metal::totals::add(&metal::totals::READS, 1);
        #[cfg(test)]
        metal::probe::READS.with(|count| count.set(count.get() + 1));
    }
    match t.dtype {
        TensorDtype::F32 => {
            let mut b = [0u8; 4];
            b.copy_from_slice(&t.data[i * 4..i * 4 + 4]);
            f32::from_ne_bytes(b) as f64
        }
        TensorDtype::U32 => {
            let mut b = [0u8; 4];
            b.copy_from_slice(&t.data[i * 4..i * 4 + 4]);
            u32::from_ne_bytes(b) as f64
        }
        TensorDtype::F16 => {
            let mut b = [0u8; 2];
            b.copy_from_slice(&t.data[i * 2..i * 2 + 2]);
            f16_bits_to_f64(u16::from_ne_bytes(b))
        }
        TensorDtype::Bf16 => {
            let mut b = [0u8; 2];
            b.copy_from_slice(&t.data[i * 2..i * 2 + 2]);
            bf16_bits_to_f64(u16::from_ne_bytes(b))
        }
        TensorDtype::Complex => {
            let mut b = [0u8; 8];
            b.copy_from_slice(&t.data[i * 16..i * 16 + 8]);
            f64::from_ne_bytes(b)
        }
        TensorDtype::F64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(&t.data[i * 8..i * 8 + 8]);
            f64::from_ne_bytes(b)
        }
    }
}

/// docs/authority/SPEC.md dtype contract: read the imaginary part of element `i` (0.0 for a real dtype).
/// Mirrors `tensor_get_imag` in `6aacbde2f67f:vm/c/vm.c`.
pub fn tensor_get_imag(t: &Tensor, i: usize) -> f64 {
    if t.dtype != TensorDtype::Complex {
        return 0.0;
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&t.data[i * 16 + 8..i * 16 + 16]);
    f64::from_ne_bytes(b)
}

/// docs/authority/SPEC.md dtype contract: write the real part of element `i`, converting from f64 to the
/// storage dtype (round-to-nearest-even for f16/bf16). Mirrors
/// `tensor_set_real` in `6aacbde2f67f:vm/c/vm.c`. Panics if the buffer is shared (a view);
/// callers write only to freshly-created tensors, matching the existing
/// `Arc::get_mut` usage.
pub fn tensor_set_real(t: &mut Tensor, i: usize, v: f64) {
    let data = Arc::get_mut(&mut t.data).expect("tensor_set_real on a shared buffer");
    match t.dtype {
        TensorDtype::F32 => {
            let f = v as f32;
            data[i * 4..i * 4 + 4].copy_from_slice(&f.to_ne_bytes());
        }
        TensorDtype::U32 => {
            // Callers validate u32 values (tensor_fill_data) or copy existing words.
            data[i * 4..i * 4 + 4].copy_from_slice(&(v as u32).to_ne_bytes());
        }
        TensorDtype::F16 => {
            let h = f64_to_f16_bits(v);
            data[i * 2..i * 2 + 2].copy_from_slice(&h.to_ne_bytes());
        }
        TensorDtype::Bf16 => {
            let h = f64_to_bf16_bits(v);
            data[i * 2..i * 2 + 2].copy_from_slice(&h.to_ne_bytes());
        }
        TensorDtype::Complex => {
            data[i * 16..i * 16 + 8].copy_from_slice(&v.to_ne_bytes());
        }
        TensorDtype::F64 => {
            data[i * 8..i * 8 + 8].copy_from_slice(&v.to_ne_bytes());
        }
    }
}

/// docs/authority/SPEC.md dtype contract: write the imaginary part of element `i` (no-op for a real dtype).
/// Mirrors `tensor_set_imag` in `6aacbde2f67f:vm/c/vm.c`.
pub fn tensor_set_imag(t: &mut Tensor, i: usize, v: f64) {
    if t.dtype != TensorDtype::Complex {
        return;
    }
    let data = Arc::get_mut(&mut t.data).expect("tensor_set_imag on a shared buffer");
    data[i * 16 + 8..i * 16 + 16].copy_from_slice(&v.to_ne_bytes());
}

/// Allocate a zero-initialized tensor with the given shape and dtype, mirroring
/// `tensor_new_dtype`. Returns `LanaError::Oom` on allocation failure or shape
/// overflow.
pub fn tensor_new_dtype(
    alloc: &crate::heap::Heap,
    ndim: usize,
    shape: &[usize],
    dtype: TensorDtype,
) -> Result<Tensor, LanaError> {
    if ndim > TENSOR_MAX_RANK || ndim != shape.len() {
        return Err(LanaError::InvalidParameters);
    }
    let owner =
        alloc.reserve(std::mem::size_of::<Tensor>() + 2 * ndim * std::mem::size_of::<usize>())?;
    let is_complex = dtype == TensorDtype::Complex;
    let mut strides = Vec::new();
    strides
        .try_reserve_exact(ndim)
        .map_err(|_| LanaError::Oom)?;
    strides.resize(ndim, 0usize);
    if ndim > 0 {
        let mut stride: usize = 1;
        for i in (0..ndim).rev() {
            strides[i] = stride;
            if shape[i] != 0 && stride > usize::MAX / shape[i] {
                return Err(LanaError::Oom);
            }
            stride *= shape[i];
        }
    }
    let mut total: usize = 1;
    for i in 0..ndim {
        if shape[i] == 0 {
            total = 0;
            break;
        }
        if total > usize::MAX / shape[i] {
            return Err(LanaError::Oom);
        }
        total *= shape[i];
    }
    let elem_count = total
        .checked_mul(if is_complex { 2 } else { 1 })
        .ok_or(LanaError::Oom)?;
    // `elem_count` already counts the two components of a complex tensor, so
    // the per-component width here is 8 (one f64) for complex, giving
    // `total * 16` bytes total.
    let width = match dtype {
        TensorDtype::F32 | TensorDtype::U32 => 4,
        TensorDtype::F16 | TensorDtype::Bf16 => 2,
        TensorDtype::Complex => 8,
        TensorDtype::F64 => 8,
    };
    let data_bytes = elem_count.checked_mul(width).ok_or(LanaError::Oom)?;
    let data = crate::heap::Buffer::filled(alloc, data_bytes, 0u8)?;
    let mut owned_shape = Vec::new();
    owned_shape
        .try_reserve_exact(ndim)
        .map_err(|_| LanaError::Oom)?;
    owned_shape.extend_from_slice(shape);
    Ok(Tensor {
        ndim,
        shape: owned_shape,
        strides,
        is_complex,
        dtype,
        device: TensorDevice::Cpu,
        device_buffer: None,
        device_grants: Vec::new(),
        data: Arc::new(crate::value::TensorStorage::Host(data)),
        offset: 0,
        is_state: false,
        _owner: owner,
        device_charge: None,
    })
}

impl Tensor {
    /// Copy view metadata; retain the single reservation owned by its backing buffer.
    pub fn try_clone(&self, heap: &crate::heap::Heap) -> Result<Self, LanaError> {
        self.view(heap, &self.shape, &self.strides, self.offset)
    }

    fn view(
        &self,
        heap: &crate::heap::Heap,
        shape: &[usize],
        strides: &[usize],
        offset: usize,
    ) -> Result<Self, LanaError> {
        let owner = heap.reserve(
            std::mem::size_of::<Self>() + 2 * shape.len() * std::mem::size_of::<usize>(),
        )?;
        let mut owned_shape = Vec::new();
        owned_shape
            .try_reserve_exact(shape.len())
            .map_err(|_| LanaError::Oom)?;
        owned_shape.extend_from_slice(shape);
        let mut owned_strides = Vec::new();
        owned_strides
            .try_reserve_exact(strides.len())
            .map_err(|_| LanaError::Oom)?;
        owned_strides.extend_from_slice(strides);
        Ok(Self {
            ndim: shape.len(),
            shape: owned_shape,
            strides: owned_strides,
            is_complex: self.is_complex,
            dtype: self.dtype,
            device: self.device,
            device_buffer: self.device_buffer.clone(),
            device_grants: self.device_grants.clone(),
            data: self.data.clone(),
            offset,
            is_state: self.is_state,
            _owner: owner,
            device_charge: self.device_charge.clone(),
        })
    }
}

/// Allocate a zero-initialized tensor with the given shape, defaulting to F64
/// (or COMPLEX when `is_complex`). Kept for the common case; dtype-specific
/// callers use `tensor_new_dtype`.
pub fn tensor_new(
    alloc: &crate::heap::Heap,
    ndim: usize,
    shape: &[usize],
    is_complex: bool,
) -> Result<Tensor, LanaError> {
    tensor_new_dtype(
        alloc,
        ndim,
        shape,
        if is_complex {
            TensorDtype::Complex
        } else {
            TensorDtype::F64
        },
    )
}

/// D040: the union of the `gpu` capabilities retained by the device operands. A revoked
/// capability, or a device tensor that retains none, fails with `Capability`.
fn device_grants(
    operands: &[&Tensor],
) -> Result<Vec<Arc<crate::value::CapabilityToken>>, LanaError> {
    let mut grants: Vec<Arc<crate::value::CapabilityToken>> = Vec::new();
    for operand in operands.iter().filter(|t| t.device == TensorDevice::Metal) {
        if operand.device_grants.is_empty() {
            return Err(LanaError::Capability);
        }
        for grant in &operand.device_grants {
            if grant.revoked.load(std::sync::atomic::Ordering::Acquire) {
                return Err(LanaError::Capability);
            }
            if !grants.iter().any(|kept| Arc::ptr_eq(kept, grant)) {
                grants.push(grant.clone());
            }
        }
    }
    Ok(grants)
}

/// Place a host-computed result on the device of its first operand, retaining the
/// operands' capabilities; `promote_device` then checks them before any upload.
fn inherit_device(result: &mut Tensor, operands: &[&Tensor]) -> Result<(), LanaError> {
    result.device = operands[0].device;
    result.device_grants = device_grants(operands)?;
    Ok(())
}

/// The one device upload entry point (D040): every tensor placed on a device gets its
/// buffer here, after its retained capabilities are checked. A device view that already
/// has a buffer is checked too. `device_dispatch` is the one entry point for device work.
pub(crate) fn promote_device(
    alloc: &crate::heap::Heap,
    tensor: &mut Tensor,
) -> Result<(), LanaError> {
    if tensor.device != TensorDevice::Metal {
        return Ok(());
    }
    device_grants(&[tensor])?;
    if tensor.device_buffer.is_some() {
        return Ok(());
    }
    let charge = alloc.reserve(tensor.data.len().max(4))?;
    if !metal::fits(tensor.data.len()) {
        return Err(LanaError::Oom);
    }
    let buffer =
        Arc::new(metal::ResidentBuffer::new(&tensor.data).ok_or(LanaError::UnsupportedOperation)?);
    metal::totals::add(&metal::totals::UPLOADS, 1);
    metal::totals::add(&metal::totals::UPLOAD_BYTES, tensor.data.len() as u64);
    // D045: the device buffer is the only copy. Dropping this tensor's CPU storage releases its
    // charge unless another tensor still shares it.
    tensor.data = Arc::new(crate::value::TensorStorage::Device(buffer.clone()));
    tensor.device_buffer = Some(buffer);
    tensor.device_charge = Some(Arc::new(charge));
    Ok(())
}

/// docs/authority/SPEC.md dtype contract: cast a tensor to another real dtype. Same-dtype is a no-op
/// (returns the same tensor). Cast to/from complex is out of scope (`Type`).
/// The result is a fresh base tensor; a view is never mutated.
pub fn tensor_cast(
    alloc: &crate::heap::Heap,
    t: &Tensor,
    dtype: TensorDtype,
) -> Result<Tensor, LanaError> {
    if t.dtype == TensorDtype::Complex || dtype == TensorDtype::Complex {
        return Err(LanaError::Type);
    }
    if t.dtype == dtype {
        // D040: a same-dtype cast is a device view.
        device_grants(&[t])?;
        return t.try_clone(alloc);
    }
    on_device!(alloc, t);
    if t.device == TensorDevice::Metal && resident_contiguous(t) {
        let n = tensor_element_count(t);
        match (t.dtype, dtype) {
            (TensorDtype::F16, TensorDtype::F32) => {
                return device_dispatch(alloc, &[t], &t.shape, metal::Op::CastF16(n));
            }
            (TensorDtype::F32, TensorDtype::F16) => {
                return device_dispatch(alloc, &[t], &t.shape, metal::Op::CastF32F16(n));
            }
            _ => {}
        }
    }
    let mut r = tensor_new_dtype(alloc, t.ndim, &t.shape, dtype)?;
    inherit_device(&mut r, &[t])?;
    let total: usize = t.shape.iter().product();
    let mut idx = crate::heap::Buffer::filled(alloc, t.ndim, 0usize)?;
    for lin in 0..total {
        let mut rem = lin;
        for i in (0..t.ndim).rev() {
            idx[i] = if t.shape[i] == 0 { 0 } else { rem % t.shape[i] };
            rem /= t.shape[i];
        }
        let mut src = 0usize;
        for i in 0..t.ndim {
            src += idx[i] * t.strides[i];
        }
        tensor_set_real(&mut r, lin, tensor_get_real(t, t.offset + src));
    }
    promote_device(alloc, &mut r)?;
    Ok(r)
}

/// D042: join two tensors along `axis` into a new contiguous tensor.
pub fn tensor_concat(
    alloc: &crate::heap::Heap,
    a: &Tensor,
    b: &Tensor,
    axis: &Value,
) -> Result<Tensor, LanaError> {
    let ValueKind::Number(axis) = axis.kind else {
        return Err(LanaError::Type);
    };
    if a.dtype != b.dtype {
        return Err(LanaError::Type);
    }
    let rank = a.ndim as f64;
    if a.device != b.device
        || a.ndim != b.ndim
        || axis.fract() != 0.0
        || !(-rank..rank).contains(&axis)
    {
        return Err(LanaError::InvalidParameters);
    }
    let axis = if axis < 0.0 { axis + rank } else { axis } as usize;
    if (0..a.ndim).any(|d| d != axis && a.shape[d] != b.shape[d]) {
        return Err(LanaError::InvalidParameters);
    }
    let (na, nb) = (a.shape[axis], b.shape[axis]);
    let mut shape = a.shape.clone();
    shape[axis] = na.checked_add(nb).ok_or(LanaError::Oom)?;
    let outer: usize = a.shape[..axis].iter().product();
    let inner: usize = a.shape[axis + 1..].iter().product();
    on_device!(alloc, a);
    on_device!(alloc, b);
    if a.device == TensorDevice::Metal && resident_contiguous(a) && resident_contiguous(b) {
        // Device dtypes are 2 or 4 bytes; the kernel copies 16-bit words.
        let words = inner * tensor_elem_bytes(a) / 2;
        let b_buffer = b
            .device_buffer
            .as_deref()
            .ok_or(LanaError::UnsupportedOperation)?;
        let op = metal::Op::Concat(b_buffer, outer, na * words, nb * words);
        return device_dispatch(alloc, &[a, b], &shape, op);
    }
    let mut r = tensor_new_dtype(alloc, shape.len(), &shape, a.dtype)?;
    inherit_device(&mut r, &[a, b])?;
    for o in 0..outer {
        for (source, n, start) in [(a, na, 0), (b, nb, na)] {
            for k in 0..n * inner {
                let from = logical_index(source, o * n * inner + k);
                let to = (o * (na + nb) + start) * inner + k;
                tensor_set_real(&mut r, to, tensor_get_real(source, from));
                tensor_set_imag(&mut r, to, tensor_get_imag(source, from));
            }
        }
    }
    promote_device(alloc, &mut r)?;
    Ok(r)
}

/// D043: the `k` largest values along the last axis of an f32 tensor, value descending,
/// lower position first on ties (`+0 == -0`). Returns `(values, indices)`, both f32.
pub fn tensor_topk(
    alloc: &crate::heap::Heap,
    x: &Tensor,
    k: &Value,
) -> Result<(Tensor, Tensor), LanaError> {
    let ValueKind::Number(k) = k.kind else {
        return Err(LanaError::Type);
    };
    if x.dtype != TensorDtype::F32 {
        return Err(LanaError::Type);
    }
    let width = x.shape.last().copied().unwrap_or(0);
    if x.ndim == 0 || width > 1 << 24 || k.fract() != 0.0 || !(0.0..=width as f64).contains(&k) {
        return Err(LanaError::InvalidParameters);
    }
    let k = k as usize;
    let rows: usize = x.shape[..x.ndim - 1].iter().product();
    let mut shape = x.shape.clone();
    shape[x.ndim - 1] = k;
    on_device!(alloc, x);
    if x.device == TensorDevice::Metal && resident_contiguous(x) && rows * k > 0 {
        let values = device_dispatch(alloc, &[x], &shape, metal::Op::Topk(rows, width, k, false))?;
        let indices = device_dispatch(alloc, &[x], &shape, metal::Op::Topk(rows, width, k, true))?;
        return Ok((values, indices));
    }
    let read = |i: usize| tensor_get_real(x, logical_index(x, i));
    if (0..rows * width).any(|i| read(i).is_nan()) {
        return Err(LanaError::InvalidParameters);
    }
    let mut values = tensor_new_dtype(alloc, shape.len(), &shape, TensorDtype::F32)?;
    let mut indices = tensor_new_dtype(alloc, shape.len(), &shape, TensorDtype::F32)?;
    inherit_device(&mut values, &[x])?;
    inherit_device(&mut indices, &[x])?;
    let mut row = crate::heap::Buffer::filled(alloc, width, (0.0f64, 0usize))?;
    for r in 0..rows {
        for (i, entry) in row.iter_mut().enumerate() {
            *entry = (read(r * width + i), i);
        }
        // No NaN remains, so partial_cmp is total; it treats +0 and -0 as equal.
        row.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        for (j, &(value, index)) in row[..k].iter().enumerate() {
            tensor_set_real(&mut values, r * k + j, value);
            tensor_set_real(&mut indices, r * k + j, index as f64);
        }
    }
    promote_device(alloc, &mut values)?;
    promote_device(alloc, &mut indices)?;
    Ok((values, indices))
}

/// D044: read a contiguous CPU tensor of `dtype` and `shape` from little-endian bytes at
/// `offset`. The caller has checked the argument types.
/// `read_tensor`'s shape and offset checks: the shape, the byte offset, and the byte count.
/// The caller allows only f32, f16 and u32.
pub(crate) fn tensor_read_region(
    alloc: &crate::heap::Heap,
    dtype: TensorDtype,
    shape: &Value,
    offset: &Value,
) -> Result<(Vec<usize>, u64, usize), LanaError> {
    // Any malformed shape or offset is InvalidParameters (SPEC), unlike zeros' Type for a non-array.
    let shape = tensor_shape_from_array(alloc, shape).map_err(|e| match e {
        LanaError::Oom => LanaError::Oom,
        _ => LanaError::InvalidParameters,
    })?;
    let ValueKind::Number(offset) = offset.kind else {
        return Err(LanaError::InvalidParameters);
    };
    let offset = tensor_dimension(offset)? as u64;
    let size = if matches!(dtype, TensorDtype::F16 | TensorDtype::Bf16) {
        2
    } else {
        4
    };
    let bytes = shape
        .iter()
        .try_fold(size, |n: usize, &d| n.checked_mul(d))
        .ok_or(LanaError::InvalidParameters)?;
    Ok((shape.to_vec(), offset, bytes))
}

/// Opens `path` and checks that it holds `bytes` bytes from `offset`.
pub(crate) fn tensor_open_region(
    path: &str,
    offset: u64,
    bytes: usize,
) -> Result<std::fs::File, LanaError> {
    let file = std::fs::File::open(path).map_err(|_| LanaError::Io)?;
    let length = file.metadata().map_err(|_| LanaError::Io)?.len();
    if offset
        .checked_add(bytes as u64)
        .is_none_or(|end| end > length)
    {
        return Err(LanaError::InvalidParameters);
    }
    Ok(file)
}

/// D047: a contiguous device tensor over `buffer`, charged by `charge`, with no CPU storage.
pub(crate) fn tensor_on_device(
    alloc: &crate::heap::Heap,
    shape: &[usize],
    dtype: TensorDtype,
    buffer: Arc<metal::ResidentBuffer>,
    charge: crate::heap::Reservation,
    grants: Vec<Arc<crate::value::CapabilityToken>>,
) -> Result<Tensor, LanaError> {
    // An empty tensor of the right rank and dtype supplies the header; strides are row-major.
    let mut t = tensor_new_dtype(alloc, shape.len(), &vec![0; shape.len()], dtype)?;
    let mut stride = 1;
    for (i, &d) in shape.iter().enumerate().rev() {
        t.strides[i] = stride;
        stride *= d;
    }
    t.shape.copy_from_slice(shape);
    t.data = Arc::new(crate::value::TensorStorage::Device(buffer.clone()));
    t.device_buffer = Some(buffer);
    t.device_charge = Some(Arc::new(charge));
    t.device = TensorDevice::Metal;
    t.device_grants = grants;
    Ok(t)
}

pub fn tensor_read_file(
    alloc: &crate::heap::Heap,
    path: &str,
    dtype: TensorDtype,
    shape: &Value,
    offset: &Value,
) -> Result<Tensor, LanaError> {
    use std::io::{Read, Seek, SeekFrom};
    let (shape, offset, bytes) = tensor_read_region(alloc, dtype, shape, offset)?;
    let mut file = tensor_open_region(path, offset, bytes)?;
    let size = if matches!(dtype, TensorDtype::F16 | TensorDtype::Bf16) {
        2
    } else {
        4
    };
    let mut t = tensor_new_dtype(alloc, shape.len(), &shape, dtype)?;
    let data = Arc::get_mut(&mut t.data).expect("fresh tensor");
    file.seek(SeekFrom::Start(offset))
        .map_err(|_| LanaError::Io)?;
    file.read_exact(&mut data[..bytes])
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::UnexpectedEof => LanaError::InvalidParameters,
            _ => LanaError::Io,
        })?;
    if cfg!(target_endian = "big") {
        for element in data[..bytes].chunks_exact_mut(size) {
            element.reverse();
        }
    }
    Ok(t)
}

/// Each query's last visible key, validated as an integer in `[0, keys)`.
fn attention_positions(
    positions: &Tensor,
    tokens: usize,
    keys: usize,
) -> Result<Vec<usize>, LanaError> {
    let mut last = Vec::new();
    last.try_reserve_exact(tokens).map_err(|_| LanaError::Oom)?;
    for t in 0..tokens {
        let position = tensor_get_real(positions, logical_index(positions, t));
        if position.fract() != 0.0 || !(0.0..keys as f64).contains(&position) {
            return Err(LanaError::InvalidParameters);
        }
        last.push(position as usize);
    }
    Ok(last)
}

/// Whether positions may go with a `target` operand: on its device, or on the CPU (D054).
fn positions_device_ok(positions: &Tensor, target: &Tensor) -> bool {
    positions.device == target.device || positions.device == TensorDevice::Cpu
}

/// D054: CPU positions for a device kernel, as a contiguous copy on `target`'s device (an
/// upload, not a device read). `None` when the positions already share `target`'s device.
fn positions_on(
    alloc: &crate::heap::Heap,
    positions: &Tensor,
    target: &Tensor,
) -> Result<Option<Tensor>, LanaError> {
    if positions.device != TensorDevice::Cpu
        || target.device == TensorDevice::Cpu
        || positions.ndim != 1
        || positions.dtype != TensorDtype::F32
    {
        return Ok(None);
    }
    let mut copy = tensor_new_dtype(alloc, 1, &positions.shape, TensorDtype::F32)?;
    for i in 0..positions.shape[0] {
        tensor_set_real(
            &mut copy,
            i,
            tensor_get_real(positions, logical_index(positions, i)),
        );
    }
    inherit_device(&mut copy, &[target])?;
    promote_device(alloc, &mut copy)?;
    Ok(Some(copy))
}

/// D049: attention over keys and values given as blocks, identical to attention over the blocks
/// joined along the first axis. On Metal, resident blocks whose rows (all but the last) are
/// multiples of 256 are read in place through a table; otherwise the blocks are joined first.
pub fn tensor_attention_blocks(
    alloc: &crate::heap::Heap,
    q: &Tensor,
    ks: &[&Tensor],
    vs: &[&Tensor],
    positions: &Tensor,
) -> Result<Tensor, LanaError> {
    if ks.is_empty() || ks.len() != vs.len() {
        return Err(LanaError::InvalidParameters);
    }
    let dtype = ks[0].dtype;
    if ks.iter().chain(vs).any(|t| t.dtype != dtype) {
        return Err(LanaError::Type);
    }
    if ks
        .iter()
        .chain(vs)
        .any(|t| t.ndim != 3 || t.shape[1..] != ks[0].shape[1..])
        || ks.iter().zip(vs).any(|(k, v)| k.shape != v.shape)
    {
        return Err(LanaError::InvalidParameters);
    }
    if ks.len() == 1 {
        return tensor_attention(alloc, q, ks[0], vs[0], positions);
    }
    // D054: CPU positions are checked on the host and uploaded once for the kernel.
    let host = positions;
    let uploaded = if positions.ndim == 1 {
        positions_on(alloc, positions, q)?
    } else {
        None
    };
    let positions = uploaded.as_ref().unwrap_or(positions);
    let in_place = positions_device_ok(host, q)
        && q.device == TensorDevice::Metal
        && q.dtype == TensorDtype::F32
        && host.dtype == TensorDtype::F32
        && matches!(dtype, TensorDtype::F16 | TensorDtype::F32)
        && q.ndim == 3
        && positions.ndim == 1
        && positions.shape[0] == q.shape[0]
        && q.shape[2] == ks[0].shape[2]
        && q.shape[2] <= 256
        && ks[0].shape[1] != 0
        && q.shape[1].is_multiple_of(ks[0].shape[1])
        && ks[..ks.len() - 1].iter().all(|k| k.shape[0] % 256 == 0)
        && ks
            .iter()
            .chain(vs)
            .all(|t| t.device == q.device && resident_contiguous(t))
        && [q, positions].into_iter().all(resident_contiguous);
    if !in_place {
        let axis = Value::number(0.0);
        let join = |blocks: &[&Tensor]| -> Result<Tensor, LanaError> {
            let mut joined = tensor_concat(alloc, blocks[0], blocks[1], &axis)?;
            for block in &blocks[2..] {
                joined = tensor_concat(alloc, &joined, block, &axis)?;
            }
            Ok(joined)
        };
        return tensor_attention(alloc, q, &join(ks)?, &join(vs)?, host);
    }
    let keys = ks.iter().map(|k| k.shape[0]).sum();
    let (tokens, heads, d) = (q.shape[0], q.shape[1], q.shape[2]);
    attention_positions(host, tokens, keys)?;
    fn buffer(t: &Tensor) -> Result<&metal::ResidentBuffer, LanaError> {
        t.device_buffer
            .as_deref()
            .ok_or(LanaError::UnsupportedOperation)
    }
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(ks.len())
        .map_err(|_| LanaError::Oom)?;
    for (k, v) in ks.iter().zip(vs) {
        blocks.push((buffer(k)?, buffer(v)?));
    }
    let op = metal::Op::Attention(
        blocks[0].0,
        blocks[0].1,
        buffer(positions)?,
        dtype == TensorDtype::F16,
        [tokens, heads, ks[0].shape[1], d, keys],
        &blocks,
    );
    let mut operands: Vec<&Tensor> = vec![q, positions];
    operands.extend(ks.iter().chain(vs).copied());
    device_dispatch(alloc, &operands, &q.shape, op)
}

/// D042: causal grouped-query attention. Query `t` sees keys `j <= positions[t]`; query
/// head `h` uses key/value head `h / (Hq / Hkv)`. The host computes in f64 in two passes.
pub fn tensor_attention(
    alloc: &crate::heap::Heap,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    positions: &Tensor,
) -> Result<Tensor, LanaError> {
    if q.dtype != TensorDtype::F32
        || positions.dtype != TensorDtype::F32
        || k.dtype != v.dtype
        || !matches!(k.dtype, TensorDtype::F16 | TensorDtype::F32)
    {
        return Err(LanaError::Type);
    }
    if [k, v].iter().any(|t| t.device != q.device)
        || !positions_device_ok(positions, q)
        || q.ndim != 3
        || k.ndim != 3
        || k.shape != v.shape
        || q.shape[2] != k.shape[2]
        || k.shape[1] == 0
        || !q.shape[1].is_multiple_of(k.shape[1])
        || positions.ndim != 1
        || positions.shape[0] != q.shape[0]
    {
        return Err(LanaError::InvalidParameters);
    }
    let (tokens, heads, d) = (q.shape[0], q.shape[1], q.shape[2]);
    let (keys, kv_heads) = (k.shape[0], k.shape[1]);
    let last = attention_positions(positions, tokens, keys)?;
    let uploaded = positions_on(alloc, positions, q)?;
    let positions = uploaded.as_ref().unwrap_or(positions);
    on_device!(alloc, q);
    on_device!(alloc, k);
    on_device!(alloc, v);
    on_device!(alloc, positions);
    if q.device == TensorDevice::Metal
        && d <= 256
        && [q, k, v, positions].into_iter().all(resident_contiguous)
    {
        fn buffer(t: &Tensor) -> Result<&metal::ResidentBuffer, LanaError> {
            t.device_buffer
                .as_deref()
                .ok_or(LanaError::UnsupportedOperation)
        }
        let op = metal::Op::Attention(
            buffer(k)?,
            buffer(v)?,
            buffer(positions)?,
            k.dtype == TensorDtype::F16,
            [tokens, heads, kv_heads, d, keys],
            &[],
        );
        return device_dispatch(alloc, &[q, k, v, positions], &q.shape, op);
    }
    let mut result = tensor_new_dtype(alloc, 3, &q.shape, TensorDtype::F32)?;
    inherit_device(&mut result, &[q, k, v, positions])?;
    let scale = (d as f64).powf(-0.5);
    let mut scores = Vec::new();
    scores.try_reserve_exact(keys).map_err(|_| LanaError::Oom)?;
    for (t, &last) in last.iter().enumerate() {
        for h in 0..heads {
            let g = h / (heads / kv_heads);
            let at = |tensor: &Tensor, row: usize, head: usize, count: usize, e: usize| {
                tensor_get_real(tensor, logical_index(tensor, (row * count + head) * d + e))
            };
            scores.clear();
            for j in 0..=last {
                let dot: f64 = (0..d)
                    .map(|e| at(q, t, h, heads, e) * at(k, j, g, kv_heads, e))
                    .sum();
                scores.push(dot * scale);
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for score in scores.iter_mut() {
                *score = (*score - max).exp();
            }
            let total: f64 = scores.iter().sum();
            for e in 0..d {
                let weighted: f64 = scores
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w * at(v, j, g, kv_heads, e))
                    .sum();
                tensor_set_real(&mut result, (t * heads + h) * d + e, weighted / total);
            }
        }
    }
    promote_device(alloc, &mut result)?;
    Ok(result)
}

/// D042: rotary position embedding with half-split pairing. The (cos, sin) table is
/// computed in f64 and rounded once to f32; Metal then rotates each pair.
pub fn tensor_rope(
    alloc: &crate::heap::Heap,
    x: &Tensor,
    positions: &Tensor,
    base: &Value,
) -> Result<Tensor, LanaError> {
    let ValueKind::Number(base) = base.kind else {
        return Err(LanaError::Type);
    };
    if x.dtype != TensorDtype::F32 || positions.dtype != TensorDtype::F32 {
        return Err(LanaError::Type);
    }
    if !positions_device_ok(positions, x)
        || x.ndim != 3
        || !x.shape[2].is_multiple_of(2)
        || positions.ndim != 1
        || positions.shape[0] != x.shape[0]
        || !base.is_finite()
        || base <= 0.0
    {
        return Err(LanaError::InvalidParameters);
    }
    let (tokens, heads, pairs) = (x.shape[0], x.shape[1], x.shape[2] / 2);
    let mut table = tensor_new_dtype(alloc, 3, &[tokens, pairs, 2], TensorDtype::F32)?;
    for t in 0..tokens {
        let position = tensor_get_real(positions, logical_index(positions, t));
        if position.fract() != 0.0 || !(0.0..16_777_216.0).contains(&position) {
            return Err(LanaError::InvalidParameters);
        }
        for i in 0..pairs {
            let angle = position * base.powf(-2.0 * i as f64 / (2 * pairs) as f64);
            tensor_set_real(&mut table, 2 * (t * pairs + i), angle.cos());
            tensor_set_real(&mut table, 2 * (t * pairs + i) + 1, angle.sin());
        }
    }
    on_device!(alloc, x);
    if x.device == TensorDevice::Metal && resident_contiguous(x) {
        inherit_device(&mut table, &[x])?;
        promote_device(alloc, &mut table)?;
        let table_buffer = table
            .device_buffer
            .as_deref()
            .ok_or(LanaError::UnsupportedOperation)?;
        let op = metal::Op::Rope(table_buffer, tokens, heads, pairs);
        return device_dispatch(alloc, &[x, &table], &x.shape, op);
    }
    let mut result = tensor_new_dtype(alloc, 3, &x.shape, TensorDtype::F32)?;
    inherit_device(&mut result, &[x])?;
    for row in 0..tokens * heads {
        let t = row / heads;
        for i in 0..pairs {
            let (c, s) = (
                tensor_get_real(&table, 2 * (t * pairs + i)),
                tensor_get_real(&table, 2 * (t * pairs + i) + 1),
            );
            let (first, second) = (row * 2 * pairs + i, row * 2 * pairs + i + pairs);
            let a = tensor_get_real(x, logical_index(x, first));
            let b = tensor_get_real(x, logical_index(x, second));
            tensor_set_real(&mut result, first, a * c - b * s);
            tensor_set_real(&mut result, second, b * c + a * s);
        }
    }
    promote_device(alloc, &mut result)?;
    Ok(result)
}

/// D046 `rms_norm(x, weight, eps)`: each last-axis row is `x / sqrt(s / n + eps) * weight`, with
/// `s` the f32 sum of the row's squares in index order (Metal sums in a fixed per-row order of its
/// own) and an f16 weight converted exactly. Non-finite values give IEEE results.
pub fn tensor_rms_norm(
    alloc: &crate::heap::Heap,
    x: &Tensor,
    weight: &Tensor,
    eps: &Value,
) -> Result<Tensor, LanaError> {
    let ValueKind::Number(eps) = eps.kind else {
        return Err(LanaError::Type);
    };
    if x.dtype != TensorDtype::F32 || !matches!(weight.dtype, TensorDtype::F16 | TensorDtype::F32) {
        return Err(LanaError::Type);
    }
    if x.ndim == 0
        || x.shape[x.ndim - 1] == 0
        || weight.ndim != 1
        || weight.shape[0] != x.shape[x.ndim - 1]
        || x.device != weight.device
        || !eps.is_finite()
        || eps < 0.0
    {
        return Err(LanaError::InvalidParameters);
    }
    let n = x.shape[x.ndim - 1];
    let rows = tensor_element_count(x) / n;
    let eps = eps as f32;
    on_device!(alloc, x);
    on_device!(alloc, weight);
    if x.device == TensorDevice::Metal && resident_contiguous(x) && resident_contiguous(weight) {
        let w = weight
            .device_buffer
            .as_deref()
            .ok_or(LanaError::UnsupportedOperation)?;
        let op = metal::Op::RmsNorm(w, rows, n, eps.to_bits(), weight.dtype == TensorDtype::F16);
        return device_dispatch(alloc, &[x, weight], &x.shape, op);
    }
    let mut result = tensor_new_dtype(alloc, x.ndim, &x.shape, TensorDtype::F32)?;
    inherit_device(&mut result, &[x, weight])?;
    let w: Vec<f32> = (0..n)
        .map(|i| tensor_get_real(weight, logical_index(weight, i)) as f32)
        .collect();
    let mut row = vec![0f32; n];
    for r in 0..rows {
        let mut s = 0f32;
        for (i, v) in row.iter_mut().enumerate() {
            *v = tensor_get_real(x, logical_index(x, r * n + i)) as f32;
            s += *v * *v;
        }
        let d = (s / n as f32 + eps).sqrt();
        for (i, v) in row.iter().enumerate() {
            tensor_set_real(&mut result, r * n + i, (*v / d * w[i]) as f64);
        }
    }
    promote_device(alloc, &mut result)?;
    Ok(result)
}

/// D046 `silu_mul(g, u)`: `g / (1 + exp(-g)) * u` element by element, f32, same shapes.
pub fn tensor_silu_mul(
    alloc: &crate::heap::Heap,
    g: &Tensor,
    u: &Tensor,
) -> Result<Tensor, LanaError> {
    if g.dtype != TensorDtype::F32 || u.dtype != TensorDtype::F32 {
        return Err(LanaError::Type);
    }
    if g.shape != u.shape || g.device != u.device {
        return Err(LanaError::InvalidParameters);
    }
    let count = tensor_element_count(g);
    on_device!(alloc, g);
    on_device!(alloc, u);
    if g.device == TensorDevice::Metal && resident_contiguous(g) && resident_contiguous(u) {
        let b = u
            .device_buffer
            .as_deref()
            .ok_or(LanaError::UnsupportedOperation)?;
        return device_dispatch(alloc, &[g, u], &g.shape, metal::Op::SiluMul(b, count));
    }
    let mut result = tensor_new_dtype(alloc, g.ndim, &g.shape, TensorDtype::F32)?;
    inherit_device(&mut result, &[g, u])?;
    for i in 0..count {
        let a = tensor_get_real(g, logical_index(g, i)) as f32;
        let b = tensor_get_real(u, logical_index(u, i)) as f32;
        let e = (-(a as f64)).exp() as f32;
        tensor_set_real(&mut result, i, (a / (1.0 + e) * b) as f64);
    }
    promote_device(alloc, &mut result)?;
    Ok(result)
}

/// Extract a shape from a `VAL_ARRAY` of numbers, mirroring
/// `tensor_shape_from_array`. Non-array input raises `Type`; non-number items
/// raise `Type`; negative or non-integer items raise `InvalidParameters`. The
/// shape buffer is accounted through `alloc`.
pub fn tensor_shape_from_array(
    alloc: &crate::heap::Heap,
    v: &Value,
) -> Result<crate::heap::Buffer<usize>, LanaError> {
    let ValueKind::Array(array) = &v.kind else {
        return Err(LanaError::Type);
    };
    let array = array.lock().unwrap();
    if array.items.len() > TENSOR_MAX_RANK {
        return Err(LanaError::InvalidParameters);
    }
    let mut shape = crate::heap::Buffer::new(alloc, array.items.len(), 0)?;
    for item in &array.items {
        let ValueKind::Number(n) = item.kind else {
            return Err(LanaError::Type);
        };
        shape.push(tensor_dimension(n)?)?;
    }
    Ok(shape)
}

pub fn tensor_reshape(
    alloc: &crate::heap::Heap,
    source: &Tensor,
    shape_value: &Value,
) -> Result<Value, LanaError> {
    let shape = tensor_shape_from_array(alloc, shape_value)?;
    Ok(Value::tensor(Arc::new(tensor_reshape_dims(
        alloc, source, &shape,
    )?)))
}

/// `tensor_reshape` with the shape as dimensions.
pub fn tensor_reshape_dims(
    alloc: &crate::heap::Heap,
    source: &Tensor,
    shape: &[usize],
) -> Result<Tensor, LanaError> {
    let count = shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or(LanaError::InvalidParameters)?;
    if count != tensor_element_count(source) {
        return Err(LanaError::InvalidParameters);
    }
    // Tensors are immutable, so a contiguous Metal tensor reshapes by sharing its buffer.
    on_device!(alloc, source);
    if source.device == TensorDevice::Metal && resident_contiguous(source) {
        device_grants(&[source])?;
        let mut strides = vec![1; shape.len()];
        for axis in (1..shape.len()).rev() {
            strides[axis - 1] = strides[axis] * shape[axis];
        }
        return source.view(alloc, shape, &strides, 0);
    }
    let mut result = tensor_new_dtype(alloc, shape.len(), shape, source.dtype)?;
    result.is_state = source.is_state;
    inherit_device(&mut result, &[source])?;
    for linear in 0..count {
        let mut remainder = linear;
        let mut index = source.offset;
        for axis in (0..source.ndim).rev() {
            index += (if source.shape[axis] == 0 {
                0
            } else {
                remainder % source.shape[axis]
            }) * source.strides[axis];
            remainder /= source.shape[axis];
        }
        tensor_set_real(&mut result, linear, tensor_get_real(source, index));
        tensor_set_imag(&mut result, linear, tensor_get_imag(source, index));
    }
    promote_device(alloc, &mut result)?;
    Ok(result)
}

pub fn tensor_transpose(alloc: &crate::heap::Heap, source: &Tensor) -> Result<Value, LanaError> {
    if source.ndim < 2 {
        return Err(LanaError::InvalidParameters);
    }
    let mut result = source.try_clone(alloc)?;
    result.shape.swap(source.ndim - 2, source.ndim - 1);
    result.strides.swap(source.ndim - 2, source.ndim - 1);
    promote_device(alloc, &mut result)?;
    Ok(Value::tensor(Arc::new(result)))
}

pub fn logical_index(tensor: &Tensor, mut linear: usize) -> usize {
    let mut index = tensor.offset;
    for axis in (0..tensor.ndim).rev() {
        index += (if tensor.shape[axis] == 0 {
            0
        } else {
            linear % tensor.shape[axis]
        }) * tensor.strides[axis];
        linear /= tensor.shape[axis];
    }
    index
}

/// Whether `t` is row-major from offset 0 and covers its whole storage.
pub(crate) fn whole_contiguous(t: &Tensor) -> bool {
    let mut stride = 1;
    for axis in (0..t.ndim).rev() {
        if t.strides[axis] != stride {
            return false;
        }
        stride *= t.shape[axis];
    }
    t.offset == 0 && t.data.len() == stride * tensor_elem_bytes(t)
}

fn resident_contiguous(t: &Tensor) -> bool {
    // Some Metal-device producers skip upload; those take the CPU path and are promoted.
    t.device_buffer.is_some() && whole_contiguous(t)
}

/// Each tensor, or its copy where one was made.
fn copied_or<'t>(copies: &'t [Option<Tensor>], tensors: &[&'t Tensor]) -> Vec<&'t Tensor> {
    copies
        .iter()
        .zip(tensors)
        .map(|(copy, t)| copy.as_ref().unwrap_or(t))
        .collect()
}

/// D053: a view of a device tensor (an indexed row, slice, transpose, offset or stride) copied by
/// one strided-copy kernel into a new contiguous device tensor, so the caller's device path takes
/// it instead of reading the view element by element on the host. `None` when `t` needs no copy:
/// it is not a device view, or its sizes exceed the kernel's u32 indexing.
pub(crate) fn device_view_copy(
    alloc: &crate::heap::Heap,
    t: &Tensor,
) -> Result<Option<Tensor>, LanaError> {
    if t.device != TensorDevice::Metal
        || t.device_buffer.is_none()
        || t.is_complex
        || !matches!(
            t.dtype,
            TensorDtype::F16 | TensorDtype::F32 | TensorDtype::Bf16 | TensorDtype::U32
        )
        || whole_contiguous(t)
        || tensor_element_count(t) == 0
    {
        return Ok(None);
    }
    let fits = |v: usize| u32::try_from(v).ok();
    let mut p = vec![(tensor_elem_bytes(t) / 2) as u32, t.ndim as u32];
    let Some(offset) = fits(t.offset) else {
        return Ok(None);
    };
    p.push(offset);
    for v in t.shape.iter().chain(&t.strides) {
        let Some(v) = fits(*v) else {
            return Ok(None);
        };
        p.push(v);
    }
    device_dispatch(alloc, &[t], &t.shape, metal::Op::Strided(&p)).map(Some)
}

/// The one device dispatch entry point (D040); uploads go through `promote_device`.
fn device_dispatch(
    alloc: &crate::heap::Heap,
    operands: &[&Tensor],
    shape: &[usize],
    op: metal::Op<'_>,
) -> Result<Tensor, LanaError> {
    // D040: every device operand's capabilities are checked before any device work.
    let grants = device_grants(operands)?;
    let a = operands[0];
    // Gather, concat and the strided copy keep the input dtype, the f16 cast writes f16, and every
    // other kernel writes f32.
    let dtype = match op {
        metal::Op::Gather(..) | metal::Op::Concat(..) | metal::Op::Strided(_) => a.dtype,
        metal::Op::CastF32F16(_) => TensorDtype::F16,
        _ => TensorDtype::F32,
    };
    let mut result = tensor_new_dtype(alloc, shape.len(), shape, dtype)?;
    let charge = Arc::new(alloc.reserve(result.data.len().max(4))?);
    let status_charge = alloc.reserve(4)?;
    let scratch = op.scratch_bytes();
    let scratch_charge = alloc.reserve(scratch)?;
    // The output, its 4-byte status slot and any scratch.
    if !metal::fits(result.data.len().max(4) + 4 + scratch) {
        return Err(LanaError::Oom);
    }
    // D046: queued work keeps its inputs' and output's charges until the device completes it.
    let mut keep: Vec<metal::Keep> = vec![
        charge.clone(),
        Arc::new(status_charge),
        Arc::new(scratch_charge),
    ];
    for operand in operands {
        if let Some(input) = &operand.device_charge {
            keep.push(input.clone());
        }
        // D047: a dispatch may reach an input only through a table of addresses, so it also
        // keeps the input's buffer until the device completes it.
        if let Some(input) = &operand.device_buffer {
            keep.push(input.clone());
        }
    }
    let buffer = Arc::new(
        metal::ResidentBuffer::compute(
            a.device_buffer
                .as_deref()
                .ok_or(LanaError::UnsupportedOperation)?,
            op,
            keep,
        )
        .ok_or(LanaError::UnsupportedOperation)?,
    );
    result.data = Arc::new(crate::value::TensorStorage::Device(buffer.clone()));
    result.device_buffer = Some(buffer);
    result.device_charge = Some(charge);
    result.device = TensorDevice::Metal;
    result.device_grants = grants;
    Ok(result)
}

/// For autodiff of indexing: the logical linear position in `source` of every
/// element `tensor_index(source, spec)` selects, as a contiguous f64 tensor
/// shaped like the selection (0-d when the selection is a single number).
/// Applying the same `spec` to a tensor of positions keeps the mapping exactly
/// consistent with forward indexing for every index form.
pub fn tensor_selected_positions(
    alloc: &crate::heap::Heap,
    source: &Tensor,
    spec: &Value,
) -> Result<Tensor, LanaError> {
    let mut positions = tensor_new(alloc, source.ndim, &source.shape, false)?;
    for i in 0..tensor_element_count(&positions) {
        tensor_set_real(&mut positions, i, i as f64);
    }
    match tensor_index(alloc, &positions, spec)?.kind {
        ValueKind::Number(n) => {
            let mut out = tensor_new(alloc, 0, &[], false)?;
            tensor_set_real(&mut out, 0, n);
            Ok(out)
        }
        ValueKind::Tensor(view) => {
            let mut out = tensor_new(alloc, view.ndim, &view.shape, false)?;
            for e in 0..tensor_element_count(&view) {
                tensor_set_real(&mut out, e, tensor_get_real(&view, logical_index(&view, e)));
            }
            Ok(out)
        }
        _ => Err(LanaError::Type),
    }
}

pub fn tensor_unary_math(
    alloc: &crate::heap::Heap,
    source: &Tensor,
    operation: u32,
) -> Result<Value, LanaError> {
    if source.is_complex {
        return Err(LanaError::Type);
    }
    // log stays on the host until its error bound is measured.
    on_device!(alloc, source);
    if operation != 1
        && source.device == TensorDevice::Metal
        && source.dtype == TensorDtype::F32
        && resident_contiguous(source)
    {
        let result = device_dispatch(
            alloc,
            &[source],
            &source.shape,
            metal::Op::Unary(operation, tensor_element_count(source)),
        )?;
        return Ok(Value::tensor(Arc::new(result)));
    }
    let mut result = tensor_new_dtype(alloc, source.ndim, &source.shape, source.dtype)?;
    inherit_device(&mut result, &[source])?;
    for i in 0..tensor_element_count(source) {
        let value = tensor_get_real(source, logical_index(source, i));
        if (operation == 1 && value <= 0.0)
            || (operation == 2 && value < 0.0)
            || (operation == 4 && value.is_nan())
        {
            return Err(LanaError::InvalidParameters);
        }
        let computed = match operation {
            0 => value.exp(),
            1 => value.ln(),
            2 => value.sqrt(),
            // D063: relu's mask, internal to the reverse rule.
            4 => (value > 0.0) as u8 as f64,
            _ => value.max(0.0),
        };
        if !computed.is_finite() {
            return Err(LanaError::InvalidParameters);
        }
        tensor_set_real(&mut result, i, computed);
    }
    promote_device(alloc, &mut result)?;
    Ok(Value::tensor(Arc::new(result)))
}

/// D039: `x · W` for GPTQ 4-bit weights, decoded while summing (group 128, zero 8).
/// With `slots`, `qweight` and `scales` are stacked `[E, ...]` and row `[t, j]`
/// uses expert `slots[t, j]`.
pub fn tensor_gptq_matmul(
    alloc: &crate::heap::Heap,
    x: &Tensor,
    qweight: &Tensor,
    scales: &Tensor,
    slots: Option<&Tensor>,
) -> Result<Tensor, LanaError> {
    gptq_matmul(alloc, x, &[qweight], &[scales], None, slots, false)
}

/// D047: the slots form with each expert a separate `[n/8, m]` qweight and `[n/128, m]` scales
/// tensor; the result equals the stacked form's.
pub fn tensor_gptq_matmul_experts(
    alloc: &crate::heap::Heap,
    x: &Tensor,
    qweights: &[&Tensor],
    scales: &[&Tensor],
    slots: &Tensor,
) -> Result<Tensor, LanaError> {
    gptq_matmul(alloc, x, qweights, scales, None, Some(slots), true)
}

/// D052: `x · Wᵀ` for 4-bit affine weights in MLX's layout (`w` `[m, n/8]`, bf16 scales and
/// biases `[m, n/64]`, `w = scale * q + bias`), with the slots and per-slot forms of D039/D043.
pub fn tensor_affine_matmul(
    alloc: &crate::heap::Heap,
    x: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    slots: Option<&Tensor>,
) -> Result<Tensor, LanaError> {
    gptq_matmul(alloc, x, &[w], &[scales], Some(&[biases]), slots, false)
}

/// D052: the array form of `affine_matmul`, one `w`, `scales`, and `biases` tensor per expert.
pub fn tensor_affine_matmul_experts(
    alloc: &crate::heap::Heap,
    x: &Tensor,
    ws: &[&Tensor],
    scales: &[&Tensor],
    biases: &[&Tensor],
    slots: &Tensor,
) -> Result<Tensor, LanaError> {
    gptq_matmul(alloc, x, ws, scales, Some(biases), Some(slots), true)
}

/// `qweights` and `scales` hold one tensor each, unless `list` (D047) makes them one per expert.
/// With `biases` (D052) the weights are affine in MLX's layout instead of GPTQ's.
fn gptq_matmul(
    alloc: &crate::heap::Heap,
    x: &Tensor,
    qweights: &[&Tensor],
    scales_list: &[&Tensor],
    biases: Option<&[&Tensor]>,
    slots: Option<&Tensor>,
    list: bool,
) -> Result<Tensor, LanaError> {
    let (qweight, scales) = (qweights[0], scales_list[0]);
    let affine = biases.is_some();
    let biases = biases.unwrap_or(&[]);
    let scale_dtype = if affine {
        TensorDtype::Bf16
    } else {
        TensorDtype::F16
    };
    if x.dtype != TensorDtype::F32
        || qweights.iter().any(|q| q.dtype != TensorDtype::U32)
        || scales_list
            .iter()
            .chain(biases)
            .any(|s| s.dtype != scale_dtype)
        || slots.is_some_and(|s| s.dtype != TensorDtype::F32)
    {
        return Err(LanaError::Type);
    }
    let stacked = usize::from(slots.is_some() && !list);
    // D043: with slots, x may be [T, k, n], one input row per selected expert.
    let per_slot = x.ndim == 3;
    if qweights
        .iter()
        .chain(scales_list)
        .chain(biases)
        .copied()
        .chain(slots)
        .any(|t| t.device != x.device)
        || (affine
            && (biases.len() != scales_list.len()
                || biases.iter().any(|b| b.shape != scales.shape)))
        || !(x.ndim == 2 || (slots.is_some() && per_slot))
        || qweight.ndim != 2 + stacked
        || scales.ndim != 2 + stacked
        || (list
            && (qweights.len() != scales_list.len()
                || qweights.iter().any(|q| q.shape != qweight.shape)
                || scales_list.iter().any(|s| s.shape != scales.shape)))
        || slots.is_some_and(|s| {
            s.ndim != 2 || s.shape[0] != x.shape[0] || (per_slot && s.shape[1] != x.shape[1])
        })
    {
        return Err(LanaError::InvalidParameters);
    }
    let (tokens, n) = (x.shape[0], x.shape[x.ndim - 1]);
    // GPTQ is [n/8, m] with scales [n/128, m]; affine (D052) is [m, n/8] with [m, n/64].
    let (m_axis, n_axis, group) = if affine {
        (stacked, 1 + stacked, 64)
    } else {
        (1 + stacked, stacked, 128)
    };
    let m = qweight.shape[m_axis];
    let experts = if list {
        qweights.len()
    } else {
        qweight.shape[0]
    };
    if qweight.shape[n_axis].checked_mul(8) != Some(n)
        || scales.shape[n_axis].checked_mul(group) != Some(n)
        || scales.shape[m_axis] != m
        || (stacked == 1 && scales.shape[0] != experts)
    {
        return Err(LanaError::InvalidParameters);
    }
    let k = slots.map_or(1, |s| s.shape[1]);
    // With m = 0 the kernel runs no threads, so the host loop still checks the slots; with
    // k = 0 slots the kernel would read p[3] as the dense form, so the host returns the empty result.
    // D053: device views among the operands are copied to contiguous device tensors first.
    on_device!(alloc, x);
    let slots_copy = slots
        .map(|s| device_view_copy(alloc, s))
        .transpose()?
        .flatten();
    let slots = slots_copy.as_ref().or(slots);
    let copies = |ts: &[&Tensor]| -> Result<Vec<Option<Tensor>>, LanaError> {
        ts.iter().map(|t| device_view_copy(alloc, t)).collect()
    };
    let (q_copies, s_copies, b_copies) = (copies(qweights)?, copies(scales_list)?, copies(biases)?);
    let (q_views, s_views, b_views) = (
        copied_or(&q_copies, qweights),
        copied_or(&s_copies, scales_list),
        copied_or(&b_copies, biases),
    );
    let (qweights, scales_list, biases) = (&q_views[..], &s_views[..], &b_views[..]);
    let (qweight, scales) = (qweights[0], scales_list[0]);
    if x.device == TensorDevice::Metal
        && m > 0
        && k > 0
        && qweights
            .iter()
            .chain(scales_list)
            .chain(biases)
            .copied()
            .chain([x])
            .chain(slots)
            .all(resident_contiguous)
    {
        // resident_contiguous guarantees every buffer is present.
        fn buffer(t: &Tensor) -> Result<&metal::ResidentBuffer, LanaError> {
            t.device_buffer
                .as_deref()
                .ok_or(LanaError::UnsupportedOperation)
        }
        let (shape, p) = match slots {
            Some(_) => (
                vec![tokens, k, m],
                [tokens, n, m, k, experts, usize::from(per_slot)],
            ),
            None => (vec![tokens, m], [tokens, n, m, 0, 1, 0]),
        };
        let mut experts_list = Vec::new();
        if list {
            for (e, (q, s)) in qweights.iter().zip(scales_list).enumerate() {
                let b = biases.get(e).map(|b| buffer(b)).transpose()?;
                experts_list.push((buffer(q)?, buffer(s)?, b));
            }
        }
        let op = metal::Op::Gptq(
            buffer(qweight)?,
            buffer(scales)?,
            biases.first().map(|b| buffer(b)).transpose()?,
            slots.map(buffer).transpose()?,
            p,
            &experts_list,
        );
        let mut operands = vec![x];
        operands.extend(qweights.iter().chain(scales_list).chain(biases).copied());
        operands.extend(slots);
        return device_dispatch(alloc, &operands, &shape, op);
    }
    let rows = tokens.checked_mul(k).ok_or(LanaError::Oom)?;
    let mut chosen = Vec::new();
    chosen.try_reserve_exact(rows).map_err(|_| LanaError::Oom)?;
    for row in 0..rows {
        let Some(s) = slots else {
            chosen.push(0);
            continue;
        };
        let slot = tensor_get_real(s, logical_index(s, row));
        if slot.fract() != 0.0 {
            return Err(LanaError::InvalidParameters);
        }
        if slot < 0.0 || slot >= experts as f64 {
            return Err(LanaError::Key);
        }
        chosen.push(slot as usize);
    }
    let shape = if slots.is_some() {
        vec![tokens, k, m]
    } else {
        vec![tokens, m]
    };
    let mut result = tensor_new_dtype(alloc, shape.len(), &shape, TensorDtype::F32)?;
    let mut operands = vec![x];
    operands.extend(qweights.iter().chain(scales_list).chain(biases).copied());
    operands.extend(slots);
    inherit_device(&mut result, &operands)?;
    for (row, &chosen_expert) in chosen.iter().enumerate() {
        let token = row / k;
        // A listed expert is its own tensor; a stacked one is an offset into the first.
        let (qweight, scales, expert) = if list {
            (qweights[chosen_expert], scales_list[chosen_expert], 0)
        } else {
            (qweight, scales, chosen_expert)
        };
        let bias_tensor = biases.get(if list { chosen_expert } else { 0 });
        // Element (o, word row r) of a [.., m, n/8] or [.., n/8, m] tensor, and of its scales.
        let at = |t: &Tensor, o: usize, r: usize| {
            let s = &t.strides;
            t.offset + expert * s[0] * stacked + o * s[m_axis] + r * s[n_axis]
        };
        for o in 0..m {
            // f64 sum of exact products: each decoded weight and each x * w fits in f64.
            let mut sum = 0.0f64;
            for r in 0..n / 8 {
                let word = tensor_get_real(qweight, at(qweight, o, r)) as u32;
                let group_row = r * 8 / group;
                let scale = tensor_get_real(scales, at(scales, o, group_row));
                let bias = bias_tensor.map(|b| tensor_get_real(b, at(b, o, group_row)));
                for j in 0..8 {
                    let nibble = ((word >> (4 * j)) & 15) as f64;
                    // GPTQ: scale * (q - 8); affine (D052): scale * q + bias.
                    let weight = match bias {
                        Some(bias) => scale * nibble + bias,
                        None => scale * (nibble - 8.0),
                    };
                    let i = 8 * r + j;
                    let xi = tensor_get_real(
                        x,
                        if per_slot {
                            x.offset
                                + token * x.strides[0]
                                + (row % k) * x.strides[1]
                                + i * x.strides[2]
                        } else {
                            x.offset + token * x.strides[0] + i * x.strides[1]
                        },
                    );
                    sum += xi * weight;
                }
            }
            tensor_set_real(&mut result, row * m + o, sum);
        }
    }
    promote_device(alloc, &mut result)?;
    Ok(result)
}

pub fn tensor_softmax_like(
    alloc: &crate::heap::Heap,
    source: &Tensor,
    axis_value: Option<&Value>,
    logsumexp: bool,
) -> Result<Value, LanaError> {
    if source.is_complex {
        return Err(LanaError::Type);
    }
    if source.ndim == 0 {
        return Err(LanaError::InvalidParameters);
    }
    let mut axis_number = match axis_value {
        None => -1.0,
        Some(v) => match v.kind {
            ValueKind::Number(n) => n,
            _ => return Err(LanaError::Type),
        },
    };
    if !axis_number.is_finite() || axis_number.floor() != axis_number {
        return Err(LanaError::InvalidParameters);
    }
    if axis_number < 0.0 {
        axis_number += source.ndim as f64;
    }
    if axis_number < 0.0 || axis_number >= source.ndim as f64 {
        return Err(LanaError::InvalidParameters);
    }
    let axis = axis_number as usize;
    let width = source.shape[axis];
    if width == 0 {
        return Err(LanaError::InvalidParameters);
    }
    let inner = source.shape[axis + 1..].iter().product::<usize>();
    let outer = source.shape[..axis].iter().product::<usize>();
    on_device!(alloc, source);
    if !logsumexp
        && inner == 1
        && source.device == TensorDevice::Metal
        && source.dtype == TensorDtype::F32
        && width <= u32::MAX as usize
        && resident_contiguous(source)
    {
        let op = metal::Op::Reduce(4, outer, width, 1);
        return Ok(Value::tensor(Arc::new(device_dispatch(
            alloc,
            &[source],
            &source.shape,
            op,
        )?)));
    }
    let mut shape = crate::heap::Buffer::new(alloc, source.ndim, 0)?;
    shape.extend(
        source
            .shape
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (!logsumexp || i != axis).then_some(*n)),
    )?;
    let mut result = tensor_new_dtype(alloc, shape.len(), &shape, source.dtype)?;
    inherit_device(&mut result, &[source])?;
    for o in 0..outer {
        for inner_index in 0..inner {
            let base = o * width * inner + inner_index;
            let mut maximum = f64::NEG_INFINITY;
            for k in 0..width {
                maximum = maximum.max(tensor_get_real(
                    source,
                    logical_index(source, base + k * inner),
                ));
            }
            let mut total = 0.0;
            for k in 0..width {
                total += (tensor_get_real(source, logical_index(source, base + k * inner))
                    - maximum)
                    .exp();
            }
            if !total.is_finite() || total <= 0.0 {
                return Err(LanaError::InvalidParameters);
            }
            if logsumexp {
                tensor_set_real(&mut result, o * inner + inner_index, maximum + total.ln());
            } else {
                for k in 0..width {
                    tensor_set_real(
                        &mut result,
                        base + k * inner,
                        (tensor_get_real(source, logical_index(source, base + k * inner))
                            - maximum)
                            .exp()
                            / total,
                    );
                }
            }
        }
    }
    promote_device(alloc, &mut result)?;
    Ok(Value::tensor(Arc::new(result)))
}

pub fn tensor_argmax(
    alloc: &crate::heap::Heap,
    source: &Tensor,
    axis_value: Option<&Value>,
) -> Result<Value, LanaError> {
    let count = tensor_element_count(source);
    if source.is_complex || count == 0 {
        return Err(LanaError::InvalidParameters);
    }
    if axis_value.is_none() {
        let mut best = 0usize;
        let mut maximum = tensor_get_real(source, logical_index(source, 0));
        for i in 1..count {
            let value = tensor_get_real(source, logical_index(source, i));
            if value > maximum {
                maximum = value;
                best = i;
            }
        }
        return Ok(Value::number(best as f64));
    }
    let mut axis_number = match axis_value.unwrap().kind {
        ValueKind::Number(n) => n,
        _ => return Err(LanaError::Type),
    };
    if !axis_number.is_finite() || axis_number.floor() != axis_number {
        return Err(LanaError::InvalidParameters);
    }
    if axis_number < 0.0 {
        axis_number += source.ndim as f64;
    }
    if axis_number < 0.0 || axis_number >= source.ndim as f64 {
        return Err(LanaError::InvalidParameters);
    }
    let axis = axis_number as usize;
    let width = source.shape[axis];
    if width == 0 {
        return Err(LanaError::InvalidParameters);
    }
    let inner = source.shape[axis + 1..].iter().product::<usize>();
    let outer = source.shape[..axis].iter().product::<usize>();
    let mut shape = crate::heap::Buffer::new(alloc, source.ndim - 1, 0)?;
    shape.extend(
        source
            .shape
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (i != axis).then_some(*n)),
    )?;
    let mut result = tensor_new_dtype(alloc, shape.len(), &shape, TensorDtype::F64)?;
    inherit_device(&mut result, &[source])?;
    for o in 0..outer {
        for inner_index in 0..inner {
            let base = o * width * inner + inner_index;
            let mut best = 0usize;
            let mut maximum = tensor_get_real(source, logical_index(source, base));
            for k in 1..width {
                let value = tensor_get_real(source, logical_index(source, base + k * inner));
                if value > maximum {
                    maximum = value;
                    best = k;
                }
            }
            tensor_set_real(&mut result, o * inner + inner_index, best as f64);
        }
    }
    promote_device(alloc, &mut result)?;
    Ok(Value::tensor(Arc::new(result)))
}

fn broadcast_shape(
    alloc: &crate::heap::Heap,
    a: &Tensor,
    b: &Tensor,
) -> Result<crate::heap::Buffer<usize>, LanaError> {
    let ndim = a.ndim.max(b.ndim);
    let mut shape = crate::heap::Buffer::filled(alloc, ndim, 0)?;
    for (i, item) in shape.iter_mut().enumerate() {
        let ai = if i < ndim - a.ndim {
            1
        } else {
            a.shape[i - (ndim - a.ndim)]
        };
        let bi = if i < ndim - b.ndim {
            1
        } else {
            b.shape[i - (ndim - b.ndim)]
        };
        *item = if ai == bi {
            ai
        } else if ai == 1 {
            bi
        } else if bi == 1 {
            ai
        } else {
            return Err(LanaError::InvalidParameters);
        };
    }
    Ok(shape)
}

fn broadcast_compatible(tensor: &Tensor, shape: &[usize]) -> bool {
    tensor.ndim <= shape.len()
        && tensor
            .shape
            .iter()
            .enumerate()
            .all(|(i, n)| *n == 1 || *n == shape[shape.len() - tensor.ndim + i])
}

pub fn broadcast_index(tensor: &Tensor, shape: &[usize], mut linear: usize) -> usize {
    let mut coordinates = [0; TENSOR_MAX_RANK];
    for i in (0..shape.len()).rev() {
        coordinates[i] = if shape[i] == 0 { 0 } else { linear % shape[i] };
        linear /= shape[i];
    }
    let offset = shape.len() - tensor.ndim;
    tensor
        .shape
        .iter()
        .enumerate()
        .fold(tensor.offset, |index, (i, n)| {
            index
                + if *n == 1 {
                    0
                } else {
                    coordinates[offset + i] * tensor.strides[i]
                }
        })
}

pub fn tensor_compare_values(
    alloc: &crate::heap::Heap,
    a: &Tensor,
    b: &Tensor,
    operation: &str,
) -> Result<Value, LanaError> {
    if a.dtype != b.dtype || a.is_complex || b.is_complex {
        return Err(LanaError::Type);
    }
    if a.device != b.device {
        return Err(LanaError::InvalidParameters);
    }
    let op = match operation {
        "eq" => 0,
        "ne" => 1,
        "lt" => 2,
        "le" => 3,
        "gt" => 4,
        "ge" => 5,
        _ => return Err(LanaError::InvalidParameters),
    };
    let shape = broadcast_shape(alloc, a, b)?;
    let mut result = tensor_new_dtype(alloc, shape.len(), &shape, a.dtype)?;
    inherit_device(&mut result, &[a, b])?;
    for i in 0..tensor_element_count(&result) {
        let av = tensor_get_real(a, broadcast_index(a, &shape, i));
        let bv = tensor_get_real(b, broadcast_index(b, &shape, i));
        let selected = match op {
            0 => av == bv,
            1 => av != bv,
            2 => av < bv,
            3 => av <= bv,
            4 => av > bv,
            _ => av >= bv,
        };
        tensor_set_real(&mut result, i, if selected { 1.0 } else { 0.0 });
    }
    promote_device(alloc, &mut result)?;
    Ok(Value::tensor(Arc::new(result)))
}

pub fn tensor_select_values(
    alloc: &crate::heap::Heap,
    mask: &Tensor,
    yes: &Tensor,
    no: &Tensor,
) -> Result<Value, LanaError> {
    if mask.is_complex || yes.dtype != no.dtype {
        return Err(LanaError::Type);
    }
    if mask.device != yes.device || yes.device != no.device {
        return Err(LanaError::InvalidParameters);
    }
    let shape = broadcast_shape(alloc, yes, no)?;
    if !broadcast_compatible(mask, &shape) {
        return Err(LanaError::InvalidParameters);
    }
    let mut result = tensor_new_dtype(alloc, shape.len(), &shape, yes.dtype)?;
    inherit_device(&mut result, &[yes, no, mask])?;
    for i in 0..tensor_element_count(&result) {
        let source = if tensor_get_real(mask, broadcast_index(mask, &shape, i)) != 0.0 {
            yes
        } else {
            no
        };
        let index = broadcast_index(source, &shape, i);
        tensor_set_real(&mut result, i, tensor_get_real(source, index));
        tensor_set_imag(&mut result, i, tensor_get_imag(source, index));
    }
    promote_device(alloc, &mut result)?;
    Ok(Value::tensor(Arc::new(result)))
}

pub fn tensor_gather_values(
    alloc: &crate::heap::Heap,
    source: &Tensor,
    indices: &Tensor,
    axis_value: &Value,
) -> Result<Value, LanaError> {
    // D053: a u32 source is copied exactly; u32 indices are not numbers to select by.
    if indices.is_complex || indices.dtype == TensorDtype::U32 {
        return Err(LanaError::Type);
    }
    if source.device != indices.device {
        return Err(LanaError::InvalidParameters);
    }
    let ValueKind::Number(mut axis_number) = axis_value.kind else {
        return Err(LanaError::Type);
    };
    if !axis_number.is_finite() || axis_number.floor() != axis_number {
        return Err(LanaError::InvalidParameters);
    }
    if axis_number < 0.0 {
        axis_number += source.ndim as f64;
    }
    if axis_number < 0.0 || axis_number >= source.ndim as f64 {
        return Err(LanaError::InvalidParameters);
    }
    let axis = axis_number as usize;
    if source.ndim - 1 + indices.ndim > TENSOR_MAX_RANK {
        return Err(LanaError::InvalidParameters);
    }
    let mut shape = source.shape[..axis].to_vec();
    shape.extend_from_slice(&indices.shape);
    shape.extend_from_slice(&source.shape[axis + 1..]);
    // Embedding lookup: whole rows of a table of any device dtype selected by F32 ids (D053).
    let words = source.shape[1..].iter().product::<usize>() * tensor_elem_bytes(source) / 2;
    on_device!(alloc, source);
    on_device!(alloc, indices);
    if axis == 0
        && source.device == TensorDevice::Metal
        && matches!(
            source.dtype,
            TensorDtype::F16 | TensorDtype::F32 | TensorDtype::Bf16 | TensorDtype::U32
        )
        && indices.dtype == TensorDtype::F32
        && source.shape[0] <= 1 << 24
        && tensor_element_count(indices) < 1 << 30
        && tensor_element_count(indices)
            .checked_mul(words)
            .is_some_and(|n| n <= u32::MAX as usize)
        && resident_contiguous(source)
        && resident_contiguous(indices)
    {
        let ids = indices
            .device_buffer
            .as_deref()
            .ok_or(LanaError::UnsupportedOperation)?;
        let op = metal::Op::Gather(ids, source.shape[0], words);
        return Ok(Value::tensor(Arc::new(device_dispatch(
            alloc,
            &[source, indices],
            &shape,
            op,
        )?)));
    }
    let mut result = tensor_new_dtype(alloc, shape.len(), &shape, source.dtype)?;
    inherit_device(&mut result, &[source, indices])?;
    let mut coordinates = [0; TENSOR_MAX_RANK];
    for linear in 0..tensor_element_count(&result) {
        let mut rem = linear;
        for i in (0..shape.len()).rev() {
            coordinates[i] = if shape[i] == 0 { 0 } else { rem % shape[i] };
            rem /= shape[i];
        }
        let index_linear = indices
            .shape
            .iter()
            .enumerate()
            .fold(0, |n, (i, width)| n * width + coordinates[axis + i]);
        let mut requested = tensor_get_real(indices, logical_index(indices, index_linear));
        if !requested.is_finite() || requested.floor() != requested {
            return Err(LanaError::InvalidParameters);
        }
        if requested < 0.0 {
            requested += source.shape[axis] as f64;
        }
        if requested < 0.0 || requested >= source.shape[axis] as f64 {
            return Err(LanaError::Key);
        }
        let mut source_index = source.offset;
        for (i, coordinate) in coordinates.iter().take(axis).enumerate() {
            source_index += coordinate * source.strides[i];
        }
        source_index += requested as usize * source.strides[axis];
        for i in axis + 1..source.ndim {
            source_index += coordinates[i - 1 + indices.ndim] * source.strides[i];
        }
        tensor_set_real(&mut result, linear, tensor_get_real(source, source_index));
        tensor_set_imag(&mut result, linear, tensor_get_imag(source, source_index));
    }
    promote_device(alloc, &mut result)?;
    Ok(Value::tensor(Arc::new(result)))
}

fn random_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn random_unit(state: &mut u64) -> f64 {
    (random_next(state) >> 11) as f64 * (1.0 / 9007199254740992.0)
}

pub fn tensor_random(
    alloc: &crate::heap::Heap,
    shape_value: &Value,
    seed_value: &Value,
    normal: bool,
) -> Result<Value, LanaError> {
    let ValueKind::Number(seed) = seed_value.kind else {
        return Err(LanaError::InvalidParameters);
    };
    if !seed.is_finite() || seed < 0.0 || seed >= 9007199254740992.0 || seed.floor() != seed {
        return Err(LanaError::InvalidParameters);
    }
    let shape = tensor_shape_from_array(alloc, shape_value)?;
    let mut result = tensor_new_dtype(alloc, shape.len(), &shape, TensorDtype::F64)?;
    let mut state = seed as u64;
    let count = tensor_element_count(&result);
    let mut i = 0;
    while i < count {
        if !normal {
            tensor_set_real(&mut result, i, random_unit(&mut state));
            i += 1;
            continue;
        }
        let mut u1 = random_unit(&mut state);
        let u2 = random_unit(&mut state);
        if u1 == 0.0 {
            u1 = 1.0 / 9007199254740992.0;
        }
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        tensor_set_real(&mut result, i, radius * angle.cos());
        i += 1;
        if i < count {
            tensor_set_real(&mut result, i, radius * angle.sin());
            i += 1;
        }
    }
    promote_device(alloc, &mut result)?;
    Ok(Value::tensor(Arc::new(result)))
}

pub fn tensor_cholesky_solve(
    alloc: &crate::heap::Heap,
    matrix: &Tensor,
    rhs: &Tensor,
) -> Result<Value, LanaError> {
    if matrix.is_complex || rhs.is_complex || matrix.dtype != rhs.dtype {
        return Err(LanaError::Type);
    }
    if matrix.device != rhs.device {
        return Err(LanaError::InvalidParameters);
    }
    if matrix.ndim != 2
        || matrix.shape[0] != matrix.shape[1]
        || (rhs.ndim != 1 && rhs.ndim != 2)
        || rhs.shape[0] != matrix.shape[0]
    {
        return Err(LanaError::InvalidParameters);
    }
    let n = matrix.shape[0];
    let columns = if rhs.ndim == 1 { 1 } else { rhs.shape[1] };
    let mut lower = crate::heap::Buffer::filled(alloc, n * n, 0.0)?;
    let mut work = crate::heap::Buffer::filled(alloc, n * columns, 0.0)?;
    for i in 0..n {
        for j in 0..=i {
            let aij = tensor_get_real(matrix, logical_index(matrix, i * n + j));
            let aji = tensor_get_real(matrix, logical_index(matrix, j * n + i));
            if !aij.is_finite() || !aji.is_finite() || aij != aji {
                return Err(LanaError::InvalidParameters);
            }
            let mut value = aij;
            for k in 0..j {
                value -= lower[i * n + k] * lower[j * n + k];
            }
            if i == j {
                if !(value > 0.0) || !value.is_finite() {
                    return Err(LanaError::InvalidParameters);
                }
                lower[i * n + j] = value.sqrt();
            } else {
                lower[i * n + j] = value / lower[j * n + j];
            }
        }
    }
    for column in 0..columns {
        for i in 0..n {
            let mut value = tensor_get_real(rhs, logical_index(rhs, i * columns + column));
            if !value.is_finite() {
                return Err(LanaError::InvalidParameters);
            }
            for k in 0..i {
                value -= lower[i * n + k] * work[k * columns + column];
            }
            work[i * columns + column] = value / lower[i * n + i];
        }
        for i in (0..n).rev() {
            let mut value = work[i * columns + column];
            for k in i + 1..n {
                value -= lower[k * n + i] * work[k * columns + column];
            }
            work[i * columns + column] = value / lower[i * n + i];
        }
    }
    let mut result = tensor_new_dtype(alloc, rhs.ndim, &rhs.shape, rhs.dtype)?;
    inherit_device(&mut result, &[rhs, matrix])?;
    for (i, value) in work.iter().copied().enumerate() {
        tensor_set_real(&mut result, i, value);
    }
    Ok(Value::tensor(Arc::new(result)))
}

/// Compute the row-major broadcast strides of `t` against an output shape of
/// `out_ndim` dims, mirroring `tensor_broadcast_strides`.
fn tensor_broadcast_strides(
    t: &Tensor,
    out_ndim: usize,
    out_shape: &[usize],
    strides: &mut [usize],
) {
    let offset = out_ndim - t.ndim;
    for i in 0..out_ndim {
        if i < offset {
            strides[i] = 0;
        } else {
            let ti = i - offset;
            strides[i] = if t.shape[ti] == 1 && out_shape[i] != 1 {
                0
            } else {
                t.strides[ti]
            };
        }
    }
}

/// Element-wise binary op with NumPy broadcasting, mirroring
/// `tensor_elementwise`. `op`: 0=add 1=sub 2=mul 3=div.
pub fn tensor_elementwise(
    alloc: &crate::heap::Heap,
    a: &Tensor,
    b: &Tensor,
    op: u32,
) -> Result<Tensor, LanaError> {
    // docs/authority/SPEC.md dtype contract: element-wise requires the same dtype; no silent promotion.
    if a.device != b.device {
        return Err(LanaError::InvalidParameters);
    }
    if a.dtype != b.dtype {
        return Err(LanaError::Type);
    }
    let out_ndim = a.ndim.max(b.ndim);
    let mut out_shape = crate::heap::Buffer::filled(alloc, out_ndim, 0usize)?;
    for i in 0..out_ndim {
        let ai = if i < out_ndim - a.ndim {
            1
        } else {
            a.shape[i - (out_ndim - a.ndim)]
        };
        let bi = if i < out_ndim - b.ndim {
            1
        } else {
            b.shape[i - (out_ndim - b.ndim)]
        };
        if ai == bi {
            out_shape[i] = ai;
        } else if ai == 1 {
            out_shape[i] = bi;
        } else if bi == 1 {
            out_shape[i] = ai;
        } else {
            return Err(LanaError::InvalidParameters);
        }
    }
    let mut a_strides = crate::heap::Buffer::filled(alloc, out_ndim, 0usize)?;
    let mut b_strides = crate::heap::Buffer::filled(alloc, out_ndim, 0usize)?;
    tensor_broadcast_strides(a, out_ndim, &out_shape, &mut a_strides);
    tensor_broadcast_strides(b, out_ndim, &out_shape, &mut b_strides);
    if let (TensorDevice::Metal, TensorDtype::F32, Some(_), Some(b_buffer)) = (
        a.device,
        a.dtype,
        &a.device_buffer,
        b.device_buffer.as_deref(),
    ) {
        // Kernel indices are u32; larger views keep the host path.
        let mut params = crate::heap::Buffer::filled(alloc, 4 + 3 * out_ndim, 0u32)?;
        let fields = [op as usize, out_ndim, a.offset, b.offset]
            .into_iter()
            .chain(out_shape.iter().copied())
            .chain(a_strides.iter().copied())
            .chain(b_strides.iter().copied());
        let mut fits = out_shape
            .iter()
            .try_fold(1usize, |total, &s| total.checked_mul(s))
            .is_some_and(|total| total <= u32::MAX as usize);
        for (slot, value) in params.iter_mut().zip(fields) {
            match u32::try_from(value) {
                Ok(value) => *slot = value,
                Err(_) => fits = false,
            }
        }
        if fits {
            return device_dispatch(
                alloc,
                &[a, b],
                &out_shape,
                metal::Op::Binary(b_buffer, &params),
            );
        }
    }
    let mut r = tensor_new_dtype(alloc, out_ndim, &out_shape, a.dtype)?;
    inherit_device(&mut r, &[a, b])?;
    let mut total: usize = 1;
    for i in 0..out_ndim {
        total *= out_shape[i];
    }
    let mut idx = crate::heap::Buffer::filled(alloc, out_ndim, 0usize)?;
    let complex = a.is_complex;
    for lin in 0..total {
        let mut rem = lin;
        for i in (0..out_ndim).rev() {
            idx[i] = if out_shape[i] == 0 {
                0
            } else {
                rem % out_shape[i]
            };
            rem /= out_shape[i];
        }
        let mut ai = 0usize;
        let mut bi = 0usize;
        for i in 0..out_ndim {
            ai += idx[i] * a_strides[i];
            bi += idx[i] * b_strides[i];
        }
        if complex {
            let ar = tensor_get_real(a, a.offset + ai);
            let aim = tensor_get_imag(a, a.offset + ai);
            let br = tensor_get_real(b, b.offset + bi);
            let bim = tensor_get_imag(b, b.offset + bi);
            let (rr, ri) = match op {
                0 => (ar + br, aim + bim),
                1 => (ar - br, aim - bim),
                2 => (ar * br - aim * bim, ar * bim + aim * br),
                _ => {
                    let den = br * br + bim * bim;
                    if den == 0.0 {
                        return Err(LanaError::InvalidParameters);
                    }
                    ((ar * br + aim * bim) / den, (aim * br - ar * bim) / den)
                }
            };
            tensor_set_real(&mut r, lin, rr);
            tensor_set_imag(&mut r, lin, ri);
        } else {
            let av = tensor_get_real(a, a.offset + ai);
            let bv = tensor_get_real(b, b.offset + bi);
            tensor_set_real(
                &mut r,
                lin,
                match op {
                    0 => av + bv,
                    1 => av - bv,
                    2 => av * bv,
                    _ => {
                        if bv == 0.0 {
                            return Err(LanaError::InvalidParameters);
                        }
                        av / bv
                    }
                },
            );
        }
    }
    promote_device(alloc, &mut r)?;
    Ok(r)
}

/// docs/authority/SPEC.md dtype contract: element-wise between a tensor and a scalar number. The scalar
/// adopts the tensor's dtype (rounded to it first), so `f16_tensor + 1.0` is "f16".
/// `t op s`, or `s op t` when `scalar_left` is set. `op` is 0 add, 1 subtract,
/// 2 multiply, 3 divide; any other code is a type error.
pub fn tensor_elementwise_scalar(
    alloc: &crate::heap::Heap,
    t: &Tensor,
    s: f64,
    op: u32,
    scalar_left: bool,
) -> Result<Tensor, LanaError> {
    if op > 3 {
        return Err(LanaError::Type);
    }
    let s = match t.dtype {
        TensorDtype::F32 => s as f32 as f64,
        TensorDtype::F16 => f16_bits_to_f64(f64_to_f16_bits(s)),
        TensorDtype::Bf16 => bf16_bits_to_f64(f64_to_bf16_bits(s)),
        TensorDtype::F64 | TensorDtype::Complex => s,
        TensorDtype::U32 => return Err(LanaError::Type),
    };
    if let (TensorDevice::Metal, TensorDtype::F32, Some(_)) = (t.device, t.dtype, &t.device_buffer)
    {
        // shortcut: uploads the scalar as a 4-byte 0-D tensor per call; pass it as a kernel constant if that cost shows up.
        let mut scalar = tensor_new_dtype(alloc, 0, &[], TensorDtype::F32)?;
        tensor_set_real(&mut scalar, 0, s);
        inherit_device(&mut scalar, &[t])?;
        promote_device(alloc, &mut scalar)?;
        return if scalar_left {
            tensor_elementwise(alloc, &scalar, t, op)
        } else {
            tensor_elementwise(alloc, t, &scalar, op)
        };
    }
    let mut r = tensor_new_dtype(alloc, t.ndim, &t.shape, t.dtype)?;
    inherit_device(&mut r, &[t])?;
    let total: usize = t.shape.iter().product();
    let mut idx = crate::heap::Buffer::filled(alloc, t.ndim, 0usize)?;
    for lin in 0..total {
        let mut rem = lin;
        for i in (0..t.ndim).rev() {
            idx[i] = if t.shape[i] == 0 { 0 } else { rem % t.shape[i] };
            rem /= t.shape[i];
        }
        let mut src = 0usize;
        for i in 0..t.ndim {
            src += idx[i] * t.strides[i];
        }
        if t.is_complex {
            let ar = tensor_get_real(t, t.offset + src);
            let aim = tensor_get_imag(t, t.offset + src);
            let (rr, ri) = match (op, scalar_left) {
                (0, _) => (ar + s, aim),
                (1, false) => (ar - s, aim),
                // `s` is the complex number (s, 0); same formulas as tensor-tensor.
                (1, true) => (s - ar, 0.0 - aim),
                (2, _) => (ar * s, aim * s),
                (_, false) => {
                    if s == 0.0 {
                        return Err(LanaError::InvalidParameters);
                    }
                    (ar / s, aim / s)
                }
                (_, true) => {
                    let den = ar * ar + aim * aim;
                    if den == 0.0 {
                        return Err(LanaError::InvalidParameters);
                    }
                    ((s * ar + 0.0 * aim) / den, (0.0 * ar - s * aim) / den)
                }
            };
            tensor_set_real(&mut r, lin, rr);
            tensor_set_imag(&mut r, lin, ri);
        } else {
            let v = tensor_get_real(t, t.offset + src);
            let (x, z) = if scalar_left { (s, v) } else { (v, s) };
            tensor_set_real(
                &mut r,
                lin,
                match op {
                    0 => x + z,
                    1 => x - z,
                    2 => x * z,
                    _ => {
                        if z == 0.0 {
                            return Err(LanaError::InvalidParameters);
                        }
                        x / z
                    }
                },
            );
        }
    }
    promote_device(alloc, &mut r)?;
    Ok(r)
}

/// General matmul following NumPy semantics, mirroring `tensor_matmul`.
/// docs/authority/SPEC.md dtype contract: relative precision rank used to pick the default matmul output
/// dtype for a mixed-dtype pair. Higher rank wins on a tie; f16 and bf16 are
/// equal (both 16-bit). Complex is handled separately by the caller.
fn dtype_rank(d: TensorDtype) -> i32 {
    match d {
        TensorDtype::F64 => 3,
        TensorDtype::F32 => 2,
        TensorDtype::F16 | TensorDtype::Bf16 => 1,
        TensorDtype::Complex | TensorDtype::U32 => 0,
    }
}

/// docs/authority/SPEC.md dtype contract: default matmul output dtype. Same dtype -> that dtype; otherwise
/// the higher-precision operand (f64/f32 mix -> f64, f32/f16 -> f32).
pub fn matmul_default_dtype(a: &Tensor, b: &Tensor) -> TensorDtype {
    if a.dtype == b.dtype || dtype_rank(a.dtype) >= dtype_rank(b.dtype) {
        a.dtype
    } else {
        b.dtype
    }
}

/// docs/authority/SPEC.md dtype contract: whether matmul accumulates in binary32. f16/bf16 inputs always
/// accumulate in fp32 regardless of the output dtype; f32 x f32 also uses fp32.
/// A binary64 (or complex) input forces fp64 accumulation so it is never
/// silently downcast.
pub fn matmul_accumulation_fp32(a: &Tensor, b: &Tensor) -> bool {
    if a.dtype == TensorDtype::F16
        || a.dtype == TensorDtype::Bf16
        || b.dtype == TensorDtype::F16
        || b.dtype == TensorDtype::Bf16
    {
        return true;
    }
    a.dtype == TensorDtype::F32 && b.dtype == TensorDtype::F32
}

pub fn tensor_matmul(
    alloc: &crate::heap::Heap,
    a: &Tensor,
    b: &Tensor,
    out_dtype: TensorDtype,
) -> Result<Tensor, LanaError> {
    if a.device != b.device {
        return Err(LanaError::InvalidParameters);
    }
    if a.is_complex != b.is_complex {
        return Err(LanaError::Type);
    }
    if a.ndim == 0 || b.ndim == 0 {
        return Err(LanaError::InvalidParameters);
    }
    let complex = a.is_complex;
    // docs/authority/SPEC.md dtype contract: the output dtype must agree with the complexness of the inputs:
    // complex inputs require a complex output, real inputs a real output.
    if complex != (out_dtype == TensorDtype::Complex) {
        return Err(LanaError::Type);
    }
    // The router and lm_head: f32 activations times `transpose(w)` for a contiguous f16 or f32
    // (D056) `w [n, k]`, one SIMD group per output instead of sgemm's 16x16 tiles.
    on_device!(alloc, a);
    if a.device == TensorDevice::Metal
        && a.dtype == TensorDtype::F32
        && matches!(b.dtype, TensorDtype::F16 | TensorDtype::F32)
        && out_dtype == TensorDtype::F32
        && a.ndim == 2
        && b.ndim == 2
        && resident_contiguous(a)
        && b.strides == [1, b.shape[0]]
        && b.offset == 0
        && b.data.len() == b.shape[0] * b.shape[1] * tensor_elem_bytes(b)
    {
        if let Some(weight) = b.device_buffer.as_deref() {
            if a.shape[1] != b.shape[0] {
                return Err(LanaError::InvalidParameters);
            }
            let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
            let op = if b.dtype == TensorDtype::F16 {
                metal::Op::MatmulF16T(weight, m, k, n)
            } else {
                metal::Op::MatmulF32T(weight, m, k, n)
            };
            return device_dispatch(alloc, &[a, b], &[m, n], op);
        }
    }
    on_device!(alloc, b);
    if a.device == TensorDevice::Metal
        && a.dtype == TensorDtype::F32
        && b.dtype == TensorDtype::F32
        && out_dtype == TensorDtype::F32
        && a.ndim == 2
        && b.ndim == 2
        && resident_contiguous(a)
        && resident_contiguous(b)
    {
        if a.shape[1] != b.shape[0] {
            return Err(LanaError::InvalidParameters);
        }
        let b_buffer = b
            .device_buffer
            .as_deref()
            .ok_or(LanaError::UnsupportedOperation)?;
        return device_dispatch(
            alloc,
            &[a, b],
            &[a.shape[0], b.shape[1]],
            metal::Op::Matmul(b_buffer, a.shape[0], a.shape[1], b.shape[1]),
        );
    }
    let a_ndim = a.ndim;
    let b_ndim = b.ndim;
    let a_rows = if a_ndim == 1 { 1 } else { a.shape[a_ndim - 2] };
    let a_cols = a.shape[a_ndim - 1];
    let b_rows = if b_ndim == 1 {
        b.shape[0]
    } else {
        b.shape[b_ndim - 2]
    };
    let b_cols = if b_ndim == 1 { 1 } else { b.shape[b_ndim - 1] };
    if a_cols != b_rows {
        return Err(LanaError::InvalidParameters);
    }
    let k = a_cols;
    let a_batch = a_ndim.saturating_sub(2);
    let b_batch = b_ndim.saturating_sub(2);
    let batch_ndim = a_batch.max(b_batch);
    let mut batch_shape = crate::heap::Buffer::filled(alloc, batch_ndim, 0usize)?;
    for i in 0..batch_ndim {
        let ai = if i < batch_ndim - a_batch {
            1
        } else {
            a.shape[i - (batch_ndim - a_batch)]
        };
        let bi = if i < batch_ndim - b_batch {
            1
        } else {
            b.shape[i - (batch_ndim - b_batch)]
        };
        if ai == bi {
            batch_shape[i] = ai;
        } else if ai == 1 {
            batch_shape[i] = bi;
        } else if bi == 1 {
            batch_shape[i] = ai;
        } else {
            return Err(LanaError::InvalidParameters);
        }
    }
    let a_vec = a_ndim == 1;
    let b_vec = b_ndim == 1;
    let out_ndim = batch_ndim + if a_vec { 0 } else { 1 } + if b_vec { 0 } else { 1 };
    let mut out_shape = crate::heap::Buffer::filled(alloc, out_ndim, 0usize)?;
    for i in 0..batch_ndim {
        out_shape[i] = batch_shape[i];
    }
    let mut pos = batch_ndim;
    if !a_vec {
        out_shape[pos] = a_rows;
        pos += 1;
    }
    if !b_vec {
        out_shape[pos] = b_cols;
    }
    let mut r = tensor_new_dtype(alloc, out_ndim, &out_shape, out_dtype)?;
    inherit_device(&mut r, &[a, b])?;
    let mut a_batch_strides = crate::heap::Buffer::filled(alloc, batch_ndim, 0usize)?;
    let mut b_batch_strides = crate::heap::Buffer::filled(alloc, batch_ndim, 0usize)?;
    for i in 0..batch_ndim {
        let a_dim = if i < batch_ndim - a_batch {
            1
        } else {
            a.shape[i - (batch_ndim - a_batch)]
        };
        let a_stride = if i < batch_ndim - a_batch {
            0
        } else {
            a.strides[i - (batch_ndim - a_batch)]
        };
        a_batch_strides[i] = if a_dim == 1 && batch_shape[i] != 1 {
            0
        } else {
            a_stride
        };
        let b_dim = if i < batch_ndim - b_batch {
            1
        } else {
            b.shape[i - (batch_ndim - b_batch)]
        };
        let b_stride = if i < batch_ndim - b_batch {
            0
        } else {
            b.strides[i - (batch_ndim - b_batch)]
        };
        b_batch_strides[i] = if b_dim == 1 && batch_shape[i] != 1 {
            0
        } else {
            b_stride
        };
    }
    let mut batch_total: usize = 1;
    for i in 0..batch_ndim {
        batch_total *= batch_shape[i];
    }
    let a_row_stride = if a_ndim == 1 {
        0
    } else {
        a.strides[a_ndim - 2]
    };
    let a_col_stride = a.strides[a_ndim - 1];
    let b_row_stride = if b_ndim == 1 {
        b.strides[0]
    } else {
        b.strides[b_ndim - 2]
    };
    let b_col_stride = if b_ndim == 1 {
        0
    } else {
        b.strides[b_ndim - 1]
    };
    let m = a_rows;
    let n = b_cols;
    let mult = if complex { 2 } else { 1 };
    // BLAS needs row-major contiguous cores. A promoted vector is contiguous
    // when its one live stride is 1; a matrix operand when its column stride
    // is 1. Anything else is gathered into accounted scratch per batch
    // element (docs/authority/SPEC.md tensor contract section 5).
    // docs/authority/SPEC.md dtype contract: a non-f64 real dtype stores compact bytes (2/4 per element), so
    // the direct `*const f64` fast path is invalid; gather it into a double
    // scratch buffer via tensor_get_real. Complex (interleaved doubles) and
    // f64 read directly.
    // BLAS requires a row-major leading dimension of at least the row length.
    // A view whose rows overlap (for example a transposed column vector,
    // strides [1, 1]) cannot be passed directly; pack it. A single-row core
    // never steps to a second row, so it can take the row length as its ld.
    let a_rows_overlap = !a_vec && m > 1 && a_row_stride < k;
    let b_rows_overlap = !b_vec && k > 1 && b_row_stride < n;
    let pack_a = a_col_stride != 1
        || a_rows_overlap
        || (a.dtype != TensorDtype::F64 && a.dtype != TensorDtype::Complex)
        || !(a.data.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f64>());
    let pack_b = b_col_stride != 1
        || b_rows_overlap
        || (b.dtype != TensorDtype::F64 && b.dtype != TensorDtype::Complex)
        || !(b.data.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f64>());
    // Leading dimensions for direct (non-packed) operands: the true row
    // stride of the view, which BLAS accepts instead of a copy. A promoted
    // vector has one row (lda = K) or one column (ldb = its row stride).
    let a_ld = if pack_a || a_vec || m <= 1 {
        k
    } else {
        a_row_stride
    };
    let b_ld = if pack_b || k <= 1 { n } else { b_row_stride };
    let a_core = m * k * mult;
    let b_core = k * n * mult;
    let mut a_packed: crate::heap::Buffer<f64> = crate::heap::Buffer::new(alloc, 0, 0)?;
    let mut b_packed: crate::heap::Buffer<f64> = crate::heap::Buffer::new(alloc, 0, 0)?;
    if pack_a && a_core > 0 {
        a_packed = crate::heap::Buffer::filled(alloc, a_core, 0.0)?;
    }
    if pack_b && b_core > 0 {
        b_packed = crate::heap::Buffer::filled(alloc, b_core, 0.0)?;
    }
    // docs/authority/SPEC.md dtype contract: the backend gemm accumulates in binary64. When the output dtype
    // is narrower than f64 (f32/f16/bf16), the result is staged in a scratch
    // buffer and converted element-wise into the compact output buffer.
    let c_core = m * n * mult;
    let mut c_scratch: crate::heap::Buffer<f64> = crate::heap::Buffer::new(alloc, 0, 0)?;
    if c_core > 0 {
        c_scratch = crate::heap::Buffer::filled(alloc, c_core, 0.0)?;
    }
    for batch in 0..batch_total {
        let mut rem = batch;
        let mut a_off = 0usize;
        let mut b_off = 0usize;
        for i in (0..batch_ndim).rev() {
            let bi = if batch_shape[i] == 0 {
                0
            } else {
                rem % batch_shape[i]
            };
            rem /= batch_shape[i];
            a_off += bi * a_batch_strides[i];
            b_off += bi * b_batch_strides[i];
        }
        let mut a_ptr = unsafe { (a.data.as_ptr() as *const f64).add((a.offset + a_off) * mult) };
        let mut b_ptr = unsafe { (b.data.as_ptr() as *const f64).add((b.offset + b_off) * mult) };
        if pack_a && a_core > 0 {
            for i in 0..m {
                for kk in 0..k {
                    let elem = a.offset + a_off + i * a_row_stride + kk * a_col_stride;
                    let dst = (i * k + kk) * mult;
                    a_packed[dst] = tensor_get_real(a, elem);
                    if mult == 2 {
                        a_packed[dst + 1] = tensor_get_imag(a, elem);
                    }
                }
            }
            a_ptr = a_packed.as_ptr();
        }
        if pack_b && b_core > 0 {
            for kk in 0..k {
                for j in 0..n {
                    let elem = b.offset + b_off + kk * b_row_stride + j * b_col_stride;
                    let dst = (kk * n + j) * mult;
                    b_packed[dst] = tensor_get_real(b, elem);
                    if mult == 2 {
                        b_packed[dst + 1] = tensor_get_imag(b, elem);
                    }
                }
            }
            b_ptr = b_packed.as_ptr();
        }
        let c_ptr = c_scratch.as_mut_ptr();
        // Packed operands and aligned direct buffers satisfy backend_gemm's pointer contract.
        unsafe {
            backend::backend_gemm(
                m,
                k,
                n,
                complex,
                matmul_accumulation_fp32(a, b),
                a_ptr,
                a_ld,
                b_ptr,
                b_ld,
                c_ptr,
            );
        }
        // Stage the binary64 result into the compact output buffer.
        for i in 0..c_core {
            let elem = batch * m * n + i / mult;
            if mult == 2 {
                if i % 2 == 0 {
                    tensor_set_real(&mut r, elem, c_scratch[i]);
                } else {
                    tensor_set_imag(&mut r, elem, c_scratch[i]);
                }
            } else {
                tensor_set_real(&mut r, elem, c_scratch[i]);
            }
        }
    }
    promote_device(alloc, &mut r)?;
    Ok(r)
}

/// Reduce one strided fiber. `op`: 0=sum 1=mean 2=max 3=min. `offset` is
/// relative to the tensor's first element; the tensor's own view offset is
/// folded in here so every caller is automatically view-correct.
/// docs/authority/SPEC.md dtype contract: sum/mean accumulate in binary32 for f16/bf16 inputs.
fn reduction_accumulation_fp32(t: &Tensor) -> bool {
    t.dtype == TensorDtype::F16 || t.dtype == TensorDtype::Bf16
}

fn tensor_reduce_fiber(
    t: &Tensor,
    offset: usize,
    count: usize,
    stride: usize,
    op: u32,
    fp32: bool,
) -> Result<(f64, f64), LanaError> {
    if t.is_complex && op >= 2 {
        return Err(LanaError::Type);
    }
    if count == 0 && op != 0 {
        return Err(LanaError::InvalidParameters);
    }
    let mut re = if op == 2 {
        f64::NEG_INFINITY
    } else if op == 3 {
        f64::INFINITY
    } else {
        0.0
    };
    let mut re32 = 0.0f32;
    let mut im = 0.0;
    for i in 0..count {
        let index = t.offset + offset + i * stride;
        let v = tensor_get_real(t, index);
        if !v.is_finite() {
            return Err(LanaError::InvalidParameters);
        }
        if op < 2 {
            if fp32 {
                re32 += v as f32;
            } else {
                re += v;
            }
        } else if if op == 2 { v > re } else { v < re } {
            re = v;
        }
        if t.is_complex {
            let component = tensor_get_imag(t, index);
            if !component.is_finite() {
                return Err(LanaError::InvalidParameters);
            }
            im += component;
        }
    }
    if fp32 && op < 2 {
        re = re32 as f64;
    }
    if op == 1 {
        re /= count as f64;
        im /= count as f64;
    }
    if !re.is_finite() || !im.is_finite() {
        return Err(LanaError::InvalidParameters);
    }
    Ok((re, im))
}

/// Full reductions return a number or a rank-zero complex tensor. A view may
/// be non-contiguous, so this traverses the strided layout per dimension
/// instead of assuming a flat fiber.
pub fn tensor_reduce(alloc: &crate::heap::Heap, t: &Tensor, op: u32) -> Result<Value, LanaError> {
    if t.is_complex && op >= 2 {
        return Err(LanaError::Type);
    }
    let total: usize = t.shape.iter().product();
    if total == 0 && op != 0 {
        return Err(LanaError::InvalidParameters);
    }
    // D044: max and min (exact on both devices) reduce on Metal and read back one value. A
    // revoked tensor takes the host path, since reads into host values stay allowed (D040).
    on_device!(alloc, t);
    if (op == 2 || op == 3)
        && t.device == TensorDevice::Metal
        && t.dtype == TensorDtype::F32
        && total <= u32::MAX as usize
        && resident_contiguous(t)
        && device_grants(&[t]).is_ok()
    {
        let r = device_dispatch(alloc, &[t], &[], metal::Op::Reduce(op, 1, total, 1))?;
        // D046: a reduction to a number reads the device, so it reports a failed dispatch itself.
        if let Some(buffer) = &r.device_buffer {
            buffer.ready()?;
        }
        return Ok(Value::number(tensor_get_real(&r, 0)));
    }
    let fp32 = reduction_accumulation_fp32(t);
    let mut re = if op == 2 {
        f64::NEG_INFINITY
    } else if op == 3 {
        f64::INFINITY
    } else {
        0.0
    };
    let mut re32 = 0.0f32;
    let mut im = 0.0;
    for lin in 0..total {
        let mut rem = lin;
        let mut index = t.offset;
        for d in (0..t.ndim).rev() {
            index += if t.shape[d] == 0 { 0 } else { rem % t.shape[d] } * t.strides[d];
            rem /= t.shape[d];
        }
        let v = tensor_get_real(t, index);
        if !v.is_finite() {
            return Err(LanaError::InvalidParameters);
        }
        if op < 2 {
            if fp32 {
                re32 += v as f32;
            } else {
                re += v;
            }
        } else if if op == 2 { v > re } else { v < re } {
            re = v;
        }
        if t.is_complex {
            let component = tensor_get_imag(t, index);
            if !component.is_finite() {
                return Err(LanaError::InvalidParameters);
            }
            im += component;
        }
    }
    if fp32 && op < 2 {
        re = re32 as f64;
    }
    if op == 1 {
        re /= total as f64;
        im /= total as f64;
    }
    if !re.is_finite() || !im.is_finite() {
        return Err(LanaError::InvalidParameters);
    }
    if !t.is_complex {
        return Ok(Value::number(re));
    }
    let mut r = tensor_new(alloc, 0, &[], true)?;
    tensor_set_real(&mut r, 0, re);
    tensor_set_imag(&mut r, 0, im);
    promote_device(alloc, &mut r)?;
    Ok(Value::tensor(Arc::new(r)))
}

/// Axis reductions remove the selected dimension, preserving the element type.
pub fn tensor_reduce_axis(
    alloc: &crate::heap::Heap,
    t: &Tensor,
    op: u32,
    axis: &Value,
) -> Result<Value, LanaError> {
    if t.is_complex && op >= 2 {
        return Err(LanaError::Type);
    }
    let ValueKind::Number(n) = axis.kind else {
        return Err(LanaError::Type);
    };
    if !n.is_finite() || n.floor() != n || n < -(t.ndim as f64) || n >= t.ndim as f64 {
        return Err(LanaError::InvalidParameters);
    }
    let axis = if n < 0.0 { n + t.ndim as f64 } else { n } as usize;
    let count = t.shape[axis];
    if count == 0 && op != 0 {
        return Err(LanaError::InvalidParameters);
    }
    let mut shape = [0; TENSOR_MAX_RANK];
    let mut j = 0;
    for (i, &dim) in t.shape.iter().enumerate() {
        if i != axis {
            shape[j] = dim;
            j += 1;
        }
    }
    // D044: any axis, as the middle axis of [outer, count, inner].
    let inner: usize = t.shape[axis + 1..t.ndim].iter().product();
    on_device!(alloc, t);
    if t.device == TensorDevice::Metal
        && t.dtype == TensorDtype::F32
        && count <= u32::MAX as usize
        && inner <= u32::MAX as usize
        && resident_contiguous(t)
    {
        let rows = shape[..j].iter().product();
        let op = metal::Op::Reduce(op, rows, count, inner.max(1));
        let result = device_dispatch(alloc, &[t], &shape[..j], op)?;
        return Ok(Value::tensor(Arc::new(result)));
    }
    let mut r = tensor_new_dtype(alloc, t.ndim - 1, &shape[..j], t.dtype)?;
    inherit_device(&mut r, &[t])?;
    let total = r.shape.iter().product();
    let fp32 = reduction_accumulation_fp32(t);
    for i in 0..total {
        let mut offset = 0;
        let mut remaining = i;
        for d in (0..t.ndim).rev() {
            if d == axis {
                continue;
            }
            offset += (remaining % t.shape[d]) * t.strides[d];
            remaining /= t.shape[d];
        }
        let (re, im) = tensor_reduce_fiber(t, offset, count, t.strides[axis], op, fp32)?;
        tensor_set_real(&mut r, i, re);
        if t.is_complex {
            tensor_set_imag(&mut r, i, im);
        }
    }
    promote_device(alloc, &mut r)?;
    Ok(Value::tensor(Arc::new(r)))
}

/// Total number of real elements in a tensor (autodiff is real-only),
/// mirroring `tensor_element_count` in `6aacbde2f67f:vm/c/vm.c`.
pub fn tensor_element_count(t: &Tensor) -> usize {
    let mut total = 1usize;
    for i in 0..t.ndim {
        total *= t.shape[i];
    }
    total
}

/// Whether two tensors have identical shape, mirroring `tensor_shape_equal`.
pub fn tensor_shape_equal(a: &Tensor, b: &Tensor) -> bool {
    if a.ndim != b.ndim {
        return false;
    }
    for i in 0..a.ndim {
        if a.shape[i] != b.shape[i] {
            return false;
        }
    }
    true
}

/* ===== docs/authority/SPEC.md uncertainty-tensor contract uncertainty-carrying tensor helpers ===== */

/// Detect an uncertain tensor: a map with exactly the "prediction" and
/// "uncertainty" keys, both tensors. Returns (prediction, variance, is_uncertain).
/// A bare tensor is certain (variance `None`). Any other value is a type error.
pub fn tensor_uncertainty_unpack(
    v: &Value,
) -> Result<(Arc<Tensor>, Option<Arc<Tensor>>, bool), LanaError> {
    match &v.kind {
        ValueKind::Tensor(t) => Ok((t.clone(), None, false)),
        ValueKind::Map(map) => {
            let map = map.lock().unwrap();
            if map.entries.len() != 2 {
                return Err(LanaError::Type);
            }
            let pred = map.get("prediction").ok_or(LanaError::Type)?;
            let var = map.get("uncertainty").ok_or(LanaError::Type)?;
            let (ValueKind::Tensor(p), ValueKind::Tensor(v)) = (&pred.kind, &var.kind) else {
                return Err(LanaError::Type);
            };
            Ok((p.clone(), Some(v.clone()), true))
        }
        _ => Err(LanaError::Type),
    }
}

/// Build the { prediction, uncertainty } map result, mirroring
/// `tensor_uncertain_result`.
pub fn tensor_uncertain_result(
    heap: &crate::heap::Heap,
    pred: Arc<Tensor>,
    var: Arc<Tensor>,
) -> Result<Value, LanaError> {
    let mut map = Map::new(heap, 2)?;
    map.set(Arc::from("prediction"), Value::tensor(pred), false)?;
    map.set(Arc::from("uncertainty"), Value::tensor(var), false)?;
    Ok(Value::map(Arc::new(Mutex::new(map))))
}

/// A zero real tensor with the same shape as `t` (the variance of a certain
/// operand), mirroring `tensor_zeros_like`.
pub fn tensor_zeros_like(alloc: &crate::heap::Heap, t: &Tensor) -> Result<Tensor, LanaError> {
    tensor_new(alloc, t.ndim, &t.shape, false)
}

/// Whether every element of a freshly-allocated (contiguous) tensor is finite,
/// mirroring `tensor_all_finite`.
pub fn tensor_all_finite(t: &Tensor) -> bool {
    let total: usize = t.shape.iter().product();
    let mult = if t.is_complex { 2 } else { 1 };
    for i in 0..total * mult {
        if !tensor_get_real(t, t.offset + i).is_finite() {
            return false;
        }
    }
    true
}

/// First-order variance propagation for element-wise + - * / (real-only),
/// mirroring `tensor_elementwise_uncertain`.
pub fn tensor_elementwise_uncertain(
    alloc: &crate::heap::Heap,
    a_pred: &Tensor,
    a_var: &Tensor,
    b_pred: &Tensor,
    b_var: &Tensor,
    op: u32,
) -> Result<Value, LanaError> {
    if a_pred.is_complex || b_pred.is_complex || a_var.is_complex || b_var.is_complex {
        return Err(LanaError::Type);
    }
    let pred = tensor_elementwise(alloc, a_pred, b_pred, op)?;
    let var = if op == 0 || op == 1 {
        tensor_elementwise(alloc, a_var, b_var, 0)?
    } else if op == 2 {
        let b_sq = tensor_elementwise(alloc, b_pred, b_pred, 2)?;
        let a_sq = tensor_elementwise(alloc, a_pred, a_pred, 2)?;
        let t1 = tensor_elementwise(alloc, a_var, &b_sq, 2)?;
        let t2 = tensor_elementwise(alloc, b_var, &a_sq, 2)?;
        tensor_elementwise(alloc, &t1, &t2, 0)?
    } else {
        let b_sq = tensor_elementwise(alloc, b_pred, b_pred, 2)?;
        let b_4 = tensor_elementwise(alloc, &b_sq, &b_sq, 2)?;
        let a_sq = tensor_elementwise(alloc, a_pred, a_pred, 2)?;
        let t1 = tensor_elementwise(alloc, a_var, &b_sq, 3)?;
        let t2 = tensor_elementwise(alloc, b_var, &a_sq, 2)?;
        let t3 = tensor_elementwise(alloc, &t2, &b_4, 3)?;
        tensor_elementwise(alloc, &t1, &t3, 0)?
    };
    if !tensor_all_finite(&var) {
        return Err(LanaError::InvalidParameters);
    }
    tensor_uncertain_result(alloc, Arc::new(pred), Arc::new(var))
}

/// First-order variance propagation for matmul (real-only), mirroring
/// `tensor_matmul_uncertain`.
pub fn tensor_matmul_uncertain(
    alloc: &crate::heap::Heap,
    a_pred: &Tensor,
    a_var: &Tensor,
    b_pred: &Tensor,
    b_var: &Tensor,
) -> Result<Value, LanaError> {
    if a_pred.is_complex || b_pred.is_complex || a_var.is_complex || b_var.is_complex {
        return Err(LanaError::Type);
    }
    let pred = tensor_matmul(alloc, a_pred, b_pred, matmul_default_dtype(a_pred, b_pred))?;
    let b_sq = tensor_elementwise(alloc, b_pred, b_pred, 2)?;
    let a_sq = tensor_elementwise(alloc, a_pred, a_pred, 2)?;
    let t1 = tensor_matmul(alloc, a_var, &b_sq, matmul_default_dtype(a_var, &b_sq))?;
    let t2 = tensor_matmul(alloc, &a_sq, b_var, matmul_default_dtype(&a_sq, b_var))?;
    let var = tensor_elementwise(alloc, &t1, &t2, 0)?;
    if !tensor_all_finite(&var) {
        return Err(LanaError::InvalidParameters);
    }
    tensor_uncertain_result(alloc, Arc::new(pred), Arc::new(var))
}

/// Reduce to a tensor, wrapping a full-reduction number in a rank-0 tensor,
/// mirroring `tensor_reduce_tensor`.
pub fn tensor_reduce_tensor(
    alloc: &crate::heap::Heap,
    t: &Tensor,
    op: u32,
    axis: Option<&Value>,
) -> Result<Arc<Tensor>, LanaError> {
    let result = match axis {
        Some(axis) => tensor_reduce_axis(alloc, t, op, axis)?,
        None => tensor_reduce(alloc, t, op)?,
    };
    match result.kind {
        ValueKind::Tensor(t) => Ok(t),
        ValueKind::Number(n) => {
            let mut r = tensor_new(alloc, 0, &[], false)?;
            tensor_set_real(&mut r, 0, n);
            Ok(Arc::new(r))
        }
        _ => Err(LanaError::Type),
    }
}

/// Scale a freshly-allocated (contiguous) tensor by a constant factor,
/// mirroring `tensor_scale`.
pub fn tensor_scale(
    alloc: &crate::heap::Heap,
    t: &Tensor,
    factor: f64,
) -> Result<Tensor, LanaError> {
    let mut r = tensor_new(alloc, t.ndim, &t.shape, t.is_complex)?;
    let total: usize = t.shape.iter().product();
    for e in 0..total {
        tensor_set_real(&mut r, e, tensor_get_real(t, t.offset + e) * factor);
        tensor_set_imag(&mut r, e, tensor_get_imag(t, t.offset + e) * factor);
    }
    Ok(r)
}

/// First-order variance propagation for sum/mean reductions (real-only),
/// mirroring `tensor_reduce_uncertain`.
pub fn tensor_reduce_uncertain(
    alloc: &crate::heap::Heap,
    pred: &Tensor,
    var: &Tensor,
    op: u32,
    axis: Option<&Value>,
) -> Result<Value, LanaError> {
    if pred.is_complex || var.is_complex {
        return Err(LanaError::Type);
    }
    let pred_tensor = tensor_reduce_tensor(alloc, pred, op, axis)?;
    let mut var_tensor = tensor_reduce_tensor(alloc, var, 0, axis)?;
    if op == 1 {
        let n = match axis {
            None => pred.shape.iter().product::<usize>(),
            Some(axis_value) => {
                let n = axis_value.as_number();
                let axis = if n < 0.0 { n + pred.ndim as f64 } else { n } as usize;
                pred.shape[axis]
            }
        };
        let factor = (n as f64) * (n as f64);
        var_tensor = Arc::new(tensor_scale(alloc, &var_tensor, 1.0 / factor)?);
    }
    if !tensor_all_finite(&var_tensor) {
        return Err(LanaError::InvalidParameters);
    }
    tensor_uncertain_result(alloc, pred_tensor, var_tensor)
}

/// A view of `t` with its last two axes swapped, mirroring
/// `tensor_transpose_last_two`. Shares the source buffer.
pub fn tensor_transpose_last_two(
    heap: &crate::heap::Heap,
    t: &Tensor,
) -> Result<Tensor, LanaError> {
    let mut view = t.try_clone(heap)?;
    if t.ndim >= 2 {
        view.shape.swap(t.ndim - 1, t.ndim - 2);
        view.strides.swap(t.ndim - 1, t.ndim - 2);
    }
    Ok(view)
}

/// Outer product of two 1-D tensors: `out[i,j] = u[i] * v[j]`, mirroring
/// `tensor_outer`.
pub fn tensor_outer(
    alloc: &crate::heap::Heap,
    u: &Tensor,
    v: &Tensor,
) -> Result<Tensor, LanaError> {
    let k = u.shape[0];
    let n = v.shape[0];
    let shape = [k, n];
    let mut r = tensor_new(alloc, 2, &shape, false)?;
    for i in 0..k {
        for j in 0..n {
            tensor_set_real(
                &mut r,
                i * n + j,
                tensor_get_real(u, u.offset + i * u.strides[0])
                    * tensor_get_real(v, v.offset + j * v.strides[0]),
            );
        }
    }
    Ok(r)
}

/// Negate a tensor into a fresh base tensor (view-correct), mirroring
/// `tensor_negate`.
pub fn tensor_negate(alloc: &crate::heap::Heap, t: &Tensor) -> Result<Tensor, LanaError> {
    let mut r = tensor_new(alloc, t.ndim, &t.shape, false)?;
    let total = tensor_element_count(t);
    for lin in 0..total {
        let mut rem = lin;
        let mut index = t.offset;
        for d in (0..t.ndim).rev() {
            index += (if t.shape[d] == 0 { 0 } else { rem % t.shape[d] }) * t.strides[d];
            rem /= t.shape[d];
        }
        tensor_set_real(&mut r, lin, -tensor_get_real(t, index));
    }
    Ok(r)
}

/// D063: `t` broadcast to `shape` (numpy rules), materialized on `t`'s device through a
/// stride-0 view.
pub(crate) fn tensor_broadcast_to(
    alloc: &crate::heap::Heap,
    t: &Tensor,
    shape: &[usize],
) -> Result<Tensor, LanaError> {
    if t.ndim > shape.len() {
        return Err(LanaError::InvalidParameters);
    }
    let lead = shape.len() - t.ndim;
    let mut strides = vec![0usize; shape.len()];
    for axis in 0..t.ndim {
        let size = t.shape[axis];
        if size != 1 && size != shape[lead + axis] {
            return Err(LanaError::InvalidParameters);
        }
        strides[lead + axis] = if size == 1 { 0 } else { t.strides[axis] };
    }
    let view = t.view(alloc, shape, &strides, t.offset)?;
    match device_view_copy(alloc, &view)? {
        Some(copy) => Ok(copy),
        None => Ok(view),
    }
}

/// D063: a cotangent reduced over `axis` (or all axes when `axis < 0`) reshaped back to
/// `like`'s rank with that axis kept as 1, ready to broadcast.
pub(crate) fn tensor_keepdim(
    alloc: &crate::heap::Heap,
    g: &Tensor,
    like: &Tensor,
    axis: i32,
) -> Result<Tensor, LanaError> {
    let shape: Vec<usize> = (0..like.ndim)
        .map(|i| {
            if axis < 0 || i == axis as usize {
                1
            } else {
                like.shape[i]
            }
        })
        .collect();
    let g = match device_view_copy(alloc, g)? {
        Some(copy) => copy,
        None => g.try_clone(alloc)?,
    };
    tensor_reshape_dims(alloc, &g, &shape)
}

/// Sum `g` over the broadcast dimensions so the result has `target`'s shape,
/// mirroring `tensor_unbroadcast`. `g` is a contiguous base tensor; `target`
/// supplies only its shape.
pub fn tensor_unbroadcast(
    alloc: &crate::heap::Heap,
    g: &Tensor,
    target: &Tensor,
) -> Result<Tensor, LanaError> {
    if g.shape == target.shape {
        return g.try_clone(alloc);
    }
    // D063: a device cotangent sums its broadcast axes on the device.
    if g.device != TensorDevice::Cpu {
        let axis_sum = |t: &Tensor, axis: usize| -> Result<Tensor, LanaError> {
            match tensor_reduce_axis(alloc, t, 0, &Value::number(axis as f64))?.kind {
                ValueKind::Tensor(r) => r.try_clone(alloc),
                _ => Err(LanaError::Type),
            }
        };
        let mut r = g.try_clone(alloc)?;
        for _ in 0..g.ndim - target.ndim {
            r = axis_sum(&r, 0)?;
        }
        for axis in (0..target.ndim).rev() {
            if target.shape[axis] == 1 && r.shape[axis] != 1 {
                let mut shape = r.shape.clone();
                shape[axis] = 1;
                r = tensor_reshape_dims(alloc, &axis_sum(&r, axis)?, &shape)?;
            }
        }
        return Ok(r);
    }
    let out_ndim = target.ndim;
    let mut r = tensor_new(alloc, out_ndim, &target.shape, false)?;
    let total = tensor_element_count(g);
    let mut idx = crate::heap::Buffer::filled(alloc, g.ndim, 0usize)?;
    let offset = g.ndim - out_ndim;
    for lin in 0..total {
        let mut rem = lin;
        for i in (0..g.ndim).rev() {
            idx[i] = if g.shape[i] == 0 { 0 } else { rem % g.shape[i] };
            rem /= g.shape[i];
        }
        let mut ti = 0usize;
        for i in 0..out_ndim {
            let gi = i + offset;
            let coord = if target.shape[i] == 1 { 0 } else { idx[gi] };
            ti = ti * target.shape[i] + coord;
        }
        let cur = tensor_get_real(&r, ti);
        tensor_set_real(&mut r, ti, cur + tensor_get_real(g, g.offset + lin));
    }
    Ok(r)
}

/// Broadcast a reduced gradient `g` back to `input`'s shape, scaled by `scale`,
/// mirroring `tensor_broadcast_reduce`. `axis` is the reduced axis (-1 for a
/// full reduction).
pub fn tensor_broadcast_reduce(
    alloc: &crate::heap::Heap,
    g: &Tensor,
    input: &Tensor,
    axis: i32,
    scale: f64,
) -> Result<Tensor, LanaError> {
    let mut r = tensor_new(alloc, input.ndim, &input.shape, false)?;
    let total = tensor_element_count(input);
    let mut idx = crate::heap::Buffer::filled(alloc, input.ndim, 0usize)?;
    let mut g_strides = [0usize; TENSOR_MAX_RANK];
    let mut stride = 1usize;
    for i in (0..g.ndim).rev() {
        g_strides[i] = stride;
        stride *= g.shape[i];
    }
    for lin in 0..total {
        let mut rem = lin;
        for i in (0..input.ndim).rev() {
            idx[i] = if input.shape[i] == 0 {
                0
            } else {
                rem % input.shape[i]
            };
            rem /= input.shape[i];
        }
        let mut gi = 0usize;
        if axis < 0 {
            gi = 0;
        } else {
            let mut gd = 0usize;
            for i in 0..input.ndim {
                if i == axis as usize {
                    continue;
                }
                gi += idx[i] * g_strides[gd];
                gd += 1;
            }
        }
        tensor_set_real(&mut r, lin, tensor_get_real(g, g.offset + gi) * scale);
    }
    Ok(r)
}

/// Recursively infer the shape of a nested array of numbers, mirroring
/// `tensor_infer_shape`. Ragged input raises `InvalidParameters`; non-number
/// leaves raise `Type`. Every per-level shape buffer is accounted through
/// `alloc`.
pub fn tensor_infer_shape(
    alloc: &crate::heap::Heap,
    v: &Value,
) -> Result<crate::heap::Buffer<usize>, LanaError> {
    tensor_infer_shape_at(alloc, v, 0)
}

fn tensor_infer_shape_at(
    alloc: &crate::heap::Heap,
    v: &Value,
    depth: usize,
) -> Result<crate::heap::Buffer<usize>, LanaError> {
    match &v.kind {
        ValueKind::Number(_) => crate::heap::Buffer::new(alloc, 0, 0),
        ValueKind::Array(array) => {
            if depth == TENSOR_MAX_RANK {
                return Err(LanaError::InvalidParameters);
            }
            // A recursive lock here means an array contains itself.
            let array = array.try_lock().map_err(|_| LanaError::InvalidParameters)?;
            if array.items.is_empty() {
                return crate::heap::Buffer::filled(alloc, 1, 0);
            }
            let sub_shape = tensor_infer_shape_at(alloc, &array.items[0], depth + 1)?;
            for item in &array.items[1..] {
                let s_shape = tensor_infer_shape_at(alloc, item, depth + 1)?;
                if s_shape.len() != sub_shape.len() {
                    return Err(LanaError::InvalidParameters);
                }
                for d in 0..sub_shape.len() {
                    if s_shape[d] != sub_shape[d] {
                        return Err(LanaError::InvalidParameters);
                    }
                }
            }
            let mut shape = crate::heap::Buffer::new(alloc, sub_shape.len() + 1, 0)?;
            shape.push(array.items.len())?;
            shape.extend(sub_shape.iter().copied())?;
            Ok(shape)
        }
        _ => Err(LanaError::Type),
    }
}

/// Recursively fill a tensor's data buffer in row-major order from a nested
/// array of numbers, mirroring `tensor_fill_data`. Writes through
/// `tensor_set_real`, which converts to the storage dtype (rounding f16/bf16).
pub fn tensor_fill_data(v: &Value, t: &mut Tensor, offset: &mut usize) -> Result<(), LanaError> {
    match &v.kind {
        ValueKind::Number(n) => {
            // D039: a u32 element is an exact integer word.
            if t.dtype == TensorDtype::U32
                && !(n.fract() == 0.0 && (0.0..=u32::MAX as f64).contains(n))
            {
                return Err(LanaError::InvalidParameters);
            }
            tensor_set_real(t, *offset, *n);
            *offset += 1;
            Ok(())
        }
        ValueKind::Array(array) => {
            let array = array.lock().unwrap();
            for item in &array.items {
                tensor_fill_data(item, t, offset)?;
            }
            Ok(())
        }
        _ => Err(LanaError::Type),
    }
}

/// Recursively fill a complex tensor's interleaved `[re, im]` buffer from two
/// parallel nested arrays, mirroring `tensor_fill_complex`. Shape mismatch
/// raises `InvalidParameters`.
pub fn tensor_fill_complex(
    re: &Value,
    im: &Value,
    t: &mut Tensor,
    offset: &mut usize,
) -> Result<(), LanaError> {
    match (&re.kind, &im.kind) {
        (ValueKind::Number(re_n), ValueKind::Number(im_n)) => {
            tensor_set_real(t, *offset, *re_n);
            tensor_set_imag(t, *offset, *im_n);
            *offset += 1;
            Ok(())
        }
        (ValueKind::Array(ra), ValueKind::Array(ia)) => {
            // Components may alias. Never hold two array locks, or keep a
            // parent's lock while recursively reading a component.
            let len = ra.lock().unwrap().items.len();
            if len != ia.lock().unwrap().items.len() {
                return Err(LanaError::InvalidParameters);
            }
            for i in 0..len {
                let re = ra.lock().unwrap().items[i].clone();
                let im = ia.lock().unwrap().items[i].clone();
                tensor_fill_complex(&re, &im, t, offset)?;
            }
            Ok(())
        }
        _ => Err(LanaError::Type),
    }
}

/// docs/authority/SPEC.md tensor contract indexing: resolve one integer position against a dimension of
/// length `dim`. Negative counts from the end; a non-integer or non-finite
/// number is `Type`, an adjusted position outside `[0, dim)` is `Key`.
fn tensor_resolve_index(n: f64, dim: usize) -> Result<usize, LanaError> {
    if !n.is_finite() || n.floor() != n {
        return Err(LanaError::Type);
    }
    if n < -(dim as f64) || n >= dim as f64 {
        return Err(LanaError::Key);
    }
    Ok((if n < 0.0 { n + dim as f64 } else { n }) as usize)
}

/// docs/authority/SPEC.md tensor contract slicing: resolve one slice bound against a dimension of length
/// `dim`. Negative counts from the end, then clamps into `[0, dim]`; slice
/// bounds never range-error. Non-integer numbers are `Type`.
fn tensor_resolve_slice_bound(n: f64, dim: usize) -> Result<usize, LanaError> {
    if !n.is_finite() || n.floor() != n {
        return Err(LanaError::Type);
    }
    let adjusted = if n < 0.0 { n + dim as f64 } else { n };
    Ok(adjusted.clamp(0.0, dim as f64) as usize)
}

/// docs/authority/SPEC.md tensor contract indexing and slicing: build a view (or scalar) of `t` from a spec,
/// mirroring `tensor_index` in `6aacbde2f67f:vm/c/vm.c`. The spec is a single number (one
/// integer position) or an array of positions, each a number (integer) or a
/// two-element array `[start, end]` (slice). Fewer positions than the rank
/// keep the remaining trailing axes whole. Integer positions drop their axis;
/// slices keep it. Every non-fully-integer result shares the source buffer
/// (through `Arc`) as a view.
pub fn tensor_index(
    alloc: &crate::heap::Heap,
    t: &Tensor,
    spec: &Value,
) -> Result<Value, LanaError> {
    let mut is_int = [false; TENSOR_MAX_RANK];
    let mut start = [0usize; TENSOR_MAX_RANK];
    let mut count = [0usize; TENSOR_MAX_RANK];

    let positions: usize = match &spec.kind {
        ValueKind::Number(n) => {
            if t.ndim == 0 {
                return Err(LanaError::InvalidParameters);
            }
            start[0] = tensor_resolve_index(*n, t.shape[0])?;
            is_int[0] = true;
            count[0] = 1;
            1
        }
        ValueKind::Array(array) => {
            let array = array.lock().unwrap();
            if array.items.len() > t.ndim {
                return Err(LanaError::InvalidParameters);
            }
            if array.items.len() > TENSOR_MAX_RANK {
                return Err(LanaError::InvalidParameters);
            }
            for (i, item) in array.items.iter().enumerate() {
                match &item.kind {
                    ValueKind::Number(n) => {
                        start[i] = tensor_resolve_index(*n, t.shape[i])?;
                        is_int[i] = true;
                        count[i] = 1;
                    }
                    ValueKind::Array(pair) => {
                        let pair = pair.lock().unwrap();
                        if pair.items.len() != 2
                            || !matches!(pair.items[0].kind, ValueKind::Number(_))
                            || !matches!(pair.items[1].kind, ValueKind::Number(_))
                        {
                            return Err(LanaError::Type);
                        }
                        let ValueKind::Number(s) = &pair.items[0].kind else {
                            unreachable!()
                        };
                        let ValueKind::Number(e) = &pair.items[1].kind else {
                            unreachable!()
                        };
                        let from = tensor_resolve_slice_bound(*s, t.shape[i])?;
                        let to = tensor_resolve_slice_bound(*e, t.shape[i])?;
                        is_int[i] = false;
                        start[i] = from;
                        count[i] = to.saturating_sub(from);
                    }
                    _ => return Err(LanaError::Type),
                }
            }
            array.items.len()
        }
        _ => return Err(LanaError::Type),
    };

    // Fold every axis into the view: integer axes contribute their offset and
    // drop out; slice axes keep their (clamped) extent; trailing axes beyond
    // the position list are full slices.
    let mut all_int = true;
    let mut view_offset = t.offset;
    let mut view_shape = [0usize; TENSOR_MAX_RANK];
    let mut view_strides = [0usize; TENSOR_MAX_RANK];
    let mut view_ndim = 0usize;
    for i in 0..t.ndim {
        let integer = i < positions && is_int[i];
        let axis_start = if i < positions { start[i] } else { 0 };
        let axis_count = if i < positions { count[i] } else { t.shape[i] };
        view_offset += axis_start * t.strides[i];
        if integer {
            continue;
        }
        all_int = false;
        view_shape[view_ndim] = axis_count;
        view_strides[view_ndim] = t.strides[i];
        view_ndim += 1;
    }

    if all_int {
        // A full set of integer positions selects one element: a number, or
        // the established rank-zero complex tensor for complex tensors.
        if !t.is_complex {
            return Ok(Value::number(tensor_get_real(t, view_offset)));
        }
        let mut r = tensor_new(alloc, 0, &[], true)?;
        tensor_set_real(&mut r, 0, tensor_get_real(t, view_offset));
        tensor_set_imag(&mut r, 0, tensor_get_imag(t, view_offset));
        return Ok(Value::tensor(Arc::new(r)));
    }
    // D040: a device view is a device operation; reading one element above is a read.
    device_grants(&[t])?;
    Ok(Value::tensor(Arc::new(t.view(
        alloc,
        &view_shape[..view_ndim],
        &view_strides[..view_ndim],
        view_offset,
    )?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn array(items: Vec<Value>) -> Value {
        let heap = crate::heap::Heap::new(256 * 1024 * 1024);
        Value::array(Arc::new(std::sync::Mutex::new(
            crate::value::Array::from_items(&heap, items).unwrap(),
        )))
    }

    #[test]
    fn scalar_operand_order_and_dtype_rounding() {
        let heap = crate::heap::Heap::new(1024 * 1024);
        let real = |dtype, values: &[f64]| {
            let mut t = tensor_new_dtype(&heap, 1, &[values.len()], dtype).unwrap();
            for (i, v) in values.iter().enumerate() {
                tensor_set_real(&mut t, i, *v);
            }
            t
        };
        let values = |t: &Tensor| {
            (0..tensor_element_count(t))
                .map(|i| tensor_get_real(t, i))
                .collect::<Vec<_>>()
        };
        let x = real(TensorDtype::F64, &[1., 4.]);
        let run = |s, op, left| values(&tensor_elementwise_scalar(&heap, &x, s, op, left).unwrap());
        assert_eq!(run(1., 1, true), [0., -3.]);
        assert_eq!(run(1., 1, false), [0., 3.]);
        assert_eq!(run(8., 3, true), [8., 2.]);
        assert_eq!(run(8., 3, false), [0.125, 0.5]);
        assert_eq!(run(2., 0, true), run(2., 0, false));
        assert_eq!(run(2., 2, true), run(2., 2, false));
        let zero = real(TensorDtype::F64, &[1., 0.]);
        assert_eq!(
            tensor_elementwise_scalar(&heap, &zero, 1., 3, true).unwrap_err(),
            LanaError::InvalidParameters
        );
        assert!(tensor_elementwise_scalar(&heap, &zero, 0., 3, true).is_err());
        // Complex: `s` acts as (s, 0) with the tensor-tensor formulas.
        let mut c = tensor_new(&heap, 1, &[1], true).unwrap();
        tensor_set_real(&mut c, 0, 1.);
        tensor_set_imag(&mut c, 0, 1.);
        let sub = tensor_elementwise_scalar(&heap, &c, 3., 1, true).unwrap();
        assert_eq!(
            (tensor_get_real(&sub, 0), tensor_get_imag(&sub, 0)),
            (2., -1.)
        );
        let div = tensor_elementwise_scalar(&heap, &c, 2., 3, true).unwrap();
        assert_eq!(
            (tensor_get_real(&div, 0), tensor_get_imag(&div, 0)),
            (1., -1.)
        );
        // Each scalar sits just above a rounding tie at 1.0. Rounded to the dtype
        // first, the tie goes to even (1.0); unrounded, it would round up.
        for (dtype, bits) in [
            (TensorDtype::F32, 24),
            (TensorDtype::F16, 11),
            (TensorDtype::Bf16, 8),
        ] {
            // 2^-50 survives in f64 next to 1.0 but not when `s` is rounded to the dtype.
            let s = 2f64.powi(-bits) + 2f64.powi(-50);
            let one = real(dtype, &[1.]);
            let sum = tensor_elementwise_scalar(&heap, &one, s, 0, false).unwrap();
            assert_eq!(tensor_get_real(&sum, 0), 1., "{dtype:?}");
        }
    }

    #[test]
    fn tensor_reservations_release_and_views_charge_the_backing_once() {
        let heap = crate::heap::Heap::new(16384);
        for _ in 0..1000 {
            let tensor = tensor_new(&heap, 2, &[2, 128], false).unwrap();
            let base_bytes = heap.live_bytes();
            let view = tensor_index(&heap, &tensor, &Value::number(0.)).unwrap();
            let view_bytes = std::mem::size_of::<Tensor>() + 2 * std::mem::size_of::<usize>();
            assert_eq!(heap.live_bytes(), base_bytes + view_bytes);
            let alias = view.clone();
            assert_eq!(heap.live_bytes(), base_bytes + view_bytes);
            drop(tensor);
            assert_eq!(heap.live_bytes(), 256 * 8 + view_bytes);
            drop(view);
            assert_eq!(heap.live_bytes(), 256 * 8 + view_bytes);
            drop(alias);
            assert_eq!(heap.live_bytes(), 0);
        }
        assert!(heap.peak_bytes() <= 16384);
    }

    #[test]
    fn tensor_budget_failure_rolls_back_all_partial_allocations() {
        let bytes = std::mem::size_of::<Tensor>() + 4 * std::mem::size_of::<usize>() + 256 * 8;
        for limit in [0, 1, bytes / 2, bytes - 1, bytes] {
            let heap = crate::heap::Heap::new(limit);
            let result = tensor_new(&heap, 2, &[2, 128], false);
            assert_eq!(result.is_ok(), limit == bytes);
            drop(result);
            assert_eq!(heap.live_bytes(), 0);
            assert!(heap.peak_bytes() <= limit);
        }
        let heap = crate::heap::Heap::default();
        assert!(matches!(
            tensor_new(&heap, 2, &[usize::MAX, 2], false),
            Err(LanaError::Oom)
        ));
        assert_eq!(heap.live_bytes(), 0);
    }

    #[test]
    fn tensor_scratch_is_released_after_success_and_failure() {
        let heap = crate::heap::Heap::new(65536);
        let a = tensor_new(&heap, 2, &[8, 8], false).unwrap();
        let b = tensor_new(&heap, 2, &[8, 8], false).unwrap();
        let baseline = heap.live_bytes();
        for _ in 0..100 {
            let result = tensor_matmul(&heap, &a, &b, TensorDtype::F64).unwrap();
            assert!(heap.live_bytes() > baseline);
            drop(result);
            assert_eq!(heap.live_bytes(), baseline);
            assert!(matches!(
                tensor_elementwise(&heap, &a, &b, 3),
                Err(LanaError::InvalidParameters)
            ));
            assert_eq!(heap.live_bytes(), baseline);
        }
        heap.set_limit(baseline + 8).unwrap();
        assert!(matches!(
            tensor_matmul(&heap, &a, &b, TensorDtype::F64),
            Err(LanaError::Oom)
        ));
        assert_eq!(heap.live_bytes(), baseline);
        drop((a, b));
        assert_eq!(heap.live_bytes(), 0);
    }

    #[test]
    fn memory_accounting_uses_element_width() {
        // docs/authority/SPEC.md dtype contract B18: a tensor's buffer accounts the actual element width, so
        // an f16 buffer is a quarter of an f64 buffer. The data-buffer
        // allocation dominates the struct/shape overhead.
        let heap16 = crate::heap::Heap::default();
        let t16 = tensor_new_dtype(&heap16, 1, &[100000], TensorDtype::F16).unwrap();
        assert_eq!(t16.dtype, TensorDtype::F16);

        let heap64 = crate::heap::Heap::default();
        let t64 = tensor_new_dtype(&heap64, 1, &[100000], TensorDtype::F64).unwrap();
        assert_eq!(t64.dtype, TensorDtype::F64);

        assert_eq!(t16.data.len(), 200000);
        assert_eq!(t64.data.len(), 800000);
        assert_eq!(heap64.live_bytes() - heap16.live_bytes(), 600000);
        drop((t16, t64));
        assert_eq!(heap16.live_bytes(), 0);
        assert_eq!(heap64.live_bytes(), 0);
    }

    #[test]
    fn indexing_selects_positions_slices_and_views() {
        let t = tensor(&[2, 3], &[1., 2., 3., 4., 5., 6.]);

        // One integer position selects a row: a rank-1 view sharing the buffer.
        let row = tensor_index(&crate::heap::Heap::default(), &t, &Value::number(1.)).unwrap();
        let ValueKind::Tensor(r) = &row.kind else {
            panic!("expected tensor")
        };
        assert_eq!(r.shape, [3]);
        assert_eq!(r.strides, [1]);
        assert_eq!(r.offset, 3);
        assert_eq!(tensor_f64(r), [1., 2., 3.]); // logical elements of the row view
        assert!(Arc::ptr_eq(&r.data, &t.data));
        let neg = tensor_index(&crate::heap::Heap::default(), &t, &Value::number(-1.)).unwrap();
        let ValueKind::Tensor(r) = &neg.kind else {
            panic!("expected tensor")
        };
        assert_eq!(r.shape.as_slice(), [3].as_slice());
        assert_eq!(r.offset, 3);

        // Out-of-range integer positions are Key errors (after negative wrap).
        for n in [2., -3., 1e100] {
            assert!(matches!(
                tensor_index(&crate::heap::Heap::default(), &t, &Value::number(n)),
                Err(LanaError::Key)
            ));
        }

        // Non-number, non-integer, and non-finite positions are Type errors.
        for n in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5, -0.5] {
            assert!(matches!(
                tensor_index(&crate::heap::Heap::default(), &t, &Value::number(n)),
                Err(LanaError::Type)
            ));
        }
        assert!(matches!(
            tensor_index(&crate::heap::Heap::default(), &t, &Value::boolean(true)),
            Err(LanaError::Type)
        ));

        // A full set of integer positions selects one element as a number.
        let full = array(vec![Value::number(1.), Value::number(2.)]);
        assert!(matches!(
            tensor_index(&crate::heap::Heap::default(), &t, &full)
                .unwrap()
                .kind,
            ValueKind::Number(6.0)
        ));
        let wrapped = array(vec![Value::number(-1.), Value::number(-3.)]);
        assert!(matches!(
            tensor_index(&crate::heap::Heap::default(), &t, &wrapped)
                .unwrap()
                .kind,
            ValueKind::Number(4.0)
        ));

        // More positions than the rank is InvalidParameters.
        let extra = array(vec![
            Value::number(0.),
            Value::number(0.),
            Value::number(0.),
        ]);
        assert!(matches!(
            tensor_index(&crate::heap::Heap::default(), &t, &extra),
            Err(LanaError::InvalidParameters)
        ));

        // Slices keep their axis and may be non-contiguous: t[0:2, 1].
        let col_spec = array(vec![
            array(vec![Value::number(0.), Value::number(2.)]),
            Value::number(1.),
        ]);
        let col_value = tensor_index(&crate::heap::Heap::default(), &t, &col_spec).unwrap();
        let ValueKind::Tensor(col) = &col_value.kind else {
            panic!("expected tensor")
        };
        assert_eq!(col.shape, [2]);
        assert_eq!(col.strides, [3]);
        assert_eq!(col.offset, 1);
        assert!(Arc::ptr_eq(&col.data, &t.data));

        // Views chain: selecting the column view again still reads through
        // offset and strides.
        assert!(matches!(
            tensor_index(&crate::heap::Heap::default(), col, &Value::number(1.))
                .unwrap()
                .kind,
            ValueKind::Number(5.0)
        ));
        assert!(matches!(
            tensor_index(&crate::heap::Heap::default(), col, &Value::number(-1.))
                .unwrap()
                .kind,
            ValueKind::Number(5.0)
        ));
        assert!(matches!(
            tensor_index(&crate::heap::Heap::default(), col, &Value::number(2.)),
            Err(LanaError::Key)
        ));

        // Strided traversal: arithmetic and full reduction over the view
        // follow its strides rather than assuming a contiguous fiber.
        let doubled = tensor_elementwise(&crate::heap::Heap::default(), col, col, 0).unwrap();
        assert_eq!(tensor_f64(&doubled), [4.0, 10.0]);
        assert!(matches!(
            tensor_reduce(&crate::heap::Heap::default(), col, 0)
                .unwrap()
                .kind,
            ValueKind::Number(7.0)
        ));

        // Fewer positions than the rank keep trailing axes whole; slice bounds
        // clamp and never range-error; start > end is an empty axis.
        let whole = tensor_index(
            &crate::heap::Heap::default(),
            &t,
            &array(vec![array(vec![Value::number(-10.), Value::number(10.)])]),
        )
        .unwrap();
        let ValueKind::Tensor(r) = &whole.kind else {
            panic!("expected tensor")
        };
        assert_eq!(r.shape, [2, 3]);
        assert_eq!(r.offset, 0);
        let empty = tensor_index(
            &crate::heap::Heap::default(),
            &t,
            &array(vec![array(vec![Value::number(5.), Value::number(10.)])]),
        )
        .unwrap();
        let ValueKind::Tensor(r) = &empty.kind else {
            panic!("expected tensor")
        };
        assert_eq!(r.shape, [0, 3]);
        let back = tensor_index(
            &crate::heap::Heap::default(),
            &t,
            &array(vec![array(vec![Value::number(1.), Value::number(0.)])]),
        )
        .unwrap();
        let ValueKind::Tensor(r) = &back.kind else {
            panic!("expected tensor")
        };
        assert_eq!(r.shape, [0, 3]);

        // Malformed specs are Type errors: a non-number position, a pair
        // holding a non-number bound, and a pair that is not two elements long.
        assert!(matches!(
            tensor_index(
                &crate::heap::Heap::default(),
                &t,
                &array(vec![Value::boolean(true), Value::number(0.)])
            ),
            Err(LanaError::Type)
        ));
        assert!(matches!(
            tensor_index(
                &crate::heap::Heap::default(),
                &t,
                &array(vec![
                    array(vec![Value::number(0.), Value::boolean(true)]),
                    Value::number(0.),
                ])
            ),
            Err(LanaError::Type)
        ));
        assert!(matches!(
            tensor_index(
                &crate::heap::Heap::default(),
                &t,
                &array(vec![array(vec![
                    Value::number(0.),
                    Value::number(0.),
                    Value::number(0.)
                ]),])
            ),
            Err(LanaError::Type)
        ));

        // A position on a rank-zero tensor has no axis to select.
        let scalar = tensor_new(&crate::heap::Heap::default(), 0, &[], false).unwrap();
        assert!(matches!(
            tensor_index(&crate::heap::Heap::default(), &scalar, &Value::number(0.)),
            Err(LanaError::InvalidParameters)
        ));

        // A complex element selection yields the rank-zero complex form.
        let mut c = tensor_new(&crate::heap::Heap::default(), 1, &[1], true).unwrap();
        set_f64(&mut c, &[3., 4.]);
        let picked = tensor_index(&crate::heap::Heap::default(), &c, &Value::number(0.)).unwrap();
        let ValueKind::Tensor(r) = &picked.kind else {
            panic!("expected tensor")
        };
        assert_eq!(r.ndim, 0);
        assert!(r.is_complex);
        assert_eq!(tensor_f64(r), [3., 4.]);
    }

    #[test]
    fn axis_reductions_cover_shapes_values_and_errors() {
        let mut t = tensor_new(&crate::heap::Heap::default(), 2, &[2, 3], false).unwrap();
        set_f64(&mut t, &[1., 2., 3., 4., 5., 6.]);
        for (op, axis, shape, data) in [
            (0, 0., vec![3], vec![5., 7., 9.]),
            (1, 0., vec![3], vec![2.5, 3.5, 4.5]),
            (2, -1., vec![2], vec![3., 6.]),
            (3, -1., vec![2], vec![1., 4.]),
        ] {
            let result =
                tensor_reduce_axis(&crate::heap::Heap::default(), &t, op, &Value::number(axis))
                    .unwrap();
            let ValueKind::Tensor(r) = result.kind else {
                panic!("expected tensor");
            };
            assert_eq!(r.shape, shape);
            assert_eq!(tensor_f64(&r), data);
        }
        for axis in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.5,
            -3.,
            2.,
            1e100,
        ] {
            assert!(matches!(
                tensor_reduce_axis(&crate::heap::Heap::default(), &t, 0, &Value::number(axis)),
                Err(LanaError::InvalidParameters)
            ));
        }
        assert!(matches!(
            tensor_reduce_axis(&crate::heap::Heap::default(), &t, 0, &Value::boolean(false)),
            Err(LanaError::Type)
        ));
        let empty = tensor_new(&crate::heap::Heap::default(), 2, &[0, 3], false).unwrap();
        let result =
            tensor_reduce_axis(&crate::heap::Heap::default(), &empty, 0, &Value::number(0.))
                .unwrap();
        let ValueKind::Tensor(r) = result.kind else {
            panic!("expected tensor");
        };
        assert_eq!(r.shape, [3]);
        assert_eq!(tensor_f64(&r), [0., 0., 0.]);
        for op in 1..4 {
            assert!(matches!(
                tensor_reduce_axis(
                    &crate::heap::Heap::default(),
                    &empty,
                    op,
                    &Value::number(0.)
                ),
                Err(LanaError::InvalidParameters)
            ));
            let result = tensor_reduce_axis(
                &crate::heap::Heap::default(),
                &empty,
                op,
                &Value::number(1.),
            )
            .unwrap();
            let ValueKind::Tensor(r) = result.kind else {
                panic!("expected tensor");
            };
            assert_eq!(r.shape, [0]);
            assert!(r.data.is_empty());
        }
        let scalar = tensor_new(&crate::heap::Heap::default(), 0, &[], false).unwrap();
        assert!(matches!(
            tensor_reduce_axis(
                &crate::heap::Heap::default(),
                &scalar,
                0,
                &Value::number(0.)
            ),
            Err(LanaError::InvalidParameters)
        ));
        let mut complex = tensor_new(&crate::heap::Heap::default(), 1, &[2], true).unwrap();
        set_f64(&mut complex, &[1., 2., 3., 4.]);
        for (op, data) in [(0, vec![4., 6.]), (1, vec![2., 3.])] {
            let result = tensor_reduce_axis(
                &crate::heap::Heap::default(),
                &complex,
                op,
                &Value::number(-1.),
            )
            .unwrap();
            let ValueKind::Tensor(r) = result.kind else {
                panic!("expected tensor");
            };
            assert_eq!(r.ndim, 0);
            assert!(r.is_complex);
            assert_eq!(tensor_f64(&r), data);
        }
        assert!(matches!(
            tensor_reduce_axis(
                &crate::heap::Heap::default(),
                &complex,
                2,
                &Value::number(0.)
            ),
            Err(LanaError::Type)
        ));
        tensor_set_imag(&mut complex, 0, f64::INFINITY);
        assert!(matches!(
            tensor_reduce_axis(
                &crate::heap::Heap::default(),
                &complex,
                0,
                &Value::number(0.)
            ),
            Err(LanaError::InvalidParameters)
        ));
    }

    #[test]
    fn compare_select_and_gather_match_cpu_contract() {
        let a = tensor(&[2], &[1., 3.]);
        let b = tensor(&[2], &[2., 3.]);
        let compared = tensor_compare_values(&crate::heap::Heap::default(), &a, &b, "lt").unwrap();
        let ValueKind::Tensor(mask) = compared.kind else {
            panic!("expected tensor");
        };
        assert_eq!(tensor_f64(&mask), [1., 0.]);
        let yes = tensor(&[2], &[10., 10.]);
        let no = tensor(&[2], &[20., 20.]);
        let selected =
            tensor_select_values(&crate::heap::Heap::default(), &mask, &yes, &no).unwrap();
        let ValueKind::Tensor(selected) = selected.kind else {
            panic!("expected tensor");
        };
        assert_eq!(tensor_f64(&selected), [10., 20.]);
        let source = tensor(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let indices = tensor(&[2], &[2., 0.]);
        let gathered = tensor_gather_values(
            &crate::heap::Heap::default(),
            &source,
            &indices,
            &Value::number(1.),
        )
        .unwrap();
        let ValueKind::Tensor(gathered) = gathered.kind else {
            panic!("expected tensor");
        };
        assert_eq!(gathered.shape, [2, 2]);
        assert_eq!(tensor_f64(&gathered), [3., 1., 6., 4.]);
    }

    #[test]
    fn cholesky_and_seeded_random_match_cpu_contract() {
        let matrix = tensor(&[2, 2], &[4., 1., 1., 3.]);
        let rhs = tensor(&[2], &[1., 2.]);
        let solved = tensor_cholesky_solve(&crate::heap::Heap::default(), &matrix, &rhs).unwrap();
        let ValueKind::Tensor(solved) = solved.kind else {
            panic!("expected tensor");
        };
        assert!((tensor_get_real(&solved, 0) - 1. / 11.).abs() < 1e-12);
        assert!((tensor_get_real(&solved, 1) - 7. / 11.).abs() < 1e-12);
        let shape = array(vec![Value::number(2.), Value::number(2.)]);
        let first = tensor_random(
            &crate::heap::Heap::default(),
            &shape,
            &Value::number(42.),
            false,
        )
        .unwrap();
        let second = tensor_random(
            &crate::heap::Heap::default(),
            &shape,
            &Value::number(42.),
            false,
        )
        .unwrap();
        let (ValueKind::Tensor(first), ValueKind::Tensor(second)) = (first.kind, second.kind)
        else {
            panic!("expected tensors");
        };
        assert_eq!(first.data, second.data);
        assert_eq!(tensor_get_real(&first, 0), 0.7415648787718233);
        let normal = tensor_random(
            &crate::heap::Heap::default(),
            &shape,
            &Value::number(42.),
            true,
        )
        .unwrap();
        let ValueKind::Tensor(normal) = normal.kind else {
            panic!("expected tensor");
        };
        assert_eq!(tensor_get_real(&normal, 0), 0.4147197504315306);
        assert!(matches!(
            tensor_cholesky_solve(
                &crate::heap::Heap::default(),
                &tensor(&[2, 2], &[1., 2., 2., 1.]),
                &rhs
            ),
            Err(LanaError::InvalidParameters)
        ));
        assert!(matches!(
            tensor_random(
                &crate::heap::Heap::default(),
                &shape,
                &Value::number(-1.),
                false
            ),
            Err(LanaError::InvalidParameters)
        ));
    }

    #[test]
    fn construction_rejects_invalid_dimensions_rank_and_cycles() {
        for n in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            0.5,
            18446744073709551616.0,
        ] {
            assert_eq!(tensor_dimension(n), Err(LanaError::InvalidParameters));
            assert_eq!(
                tensor_shape_from_array(
                    &crate::heap::Heap::default(),
                    &array(vec![Value::number(n)])
                ),
                Err(LanaError::InvalidParameters)
            );
        }
        assert!(tensor_new(&crate::heap::Heap::default(), 32, &[1; 32], false).is_ok());
        assert!(matches!(
            tensor_new(&crate::heap::Heap::default(), 33, &[1; 33], false),
            Err(LanaError::InvalidParameters)
        ));
        assert!(matches!(
            tensor_new(&crate::heap::Heap::default(), 1, &[], false),
            Err(LanaError::InvalidParameters)
        ));
        assert!(matches!(
            tensor_new(
                &crate::heap::Heap::default(),
                1,
                &[usize::MAX / 8 + 1],
                false
            ),
            Err(LanaError::Oom)
        ));
        assert!(matches!(
            tensor_new(
                &crate::heap::Heap::default(),
                1,
                &[usize::MAX / 8 + 1],
                true
            ),
            Err(LanaError::Oom)
        ));
        let cyclic = array(vec![]);
        let ValueKind::Array(a) = &cyclic.kind else {
            unreachable!()
        };
        a.lock().unwrap().items.push(cyclic.clone()).unwrap();
        assert!(!cyclic.is_unresolved());
        let result = tensor_infer_shape(&crate::heap::Heap::default(), &cyclic);
        a.lock().unwrap().items.clear();
        assert_eq!(result, Err(LanaError::InvalidParameters));
        let mut nested = Value::number(1.0);
        for _ in 0..32 {
            nested = array(vec![nested]);
        }
        assert_eq!(
            tensor_infer_shape(&crate::heap::Heap::default(), &nested)
                .unwrap()
                .len(),
            32
        );
        assert_eq!(
            tensor_infer_shape(&crate::heap::Heap::default(), &array(vec![nested])),
            Err(LanaError::InvalidParameters)
        );
    }

    #[test]
    fn complex_components_may_share_arrays() {
        let a = array(vec![array(vec![Value::number(1.0), Value::number(2.0)])]);
        let mut t = tensor_new(&crate::heap::Heap::default(), 1, &[2], true).unwrap();
        tensor_fill_complex(&a, &a, &mut t, &mut 0).unwrap();
        assert_eq!(tensor_get_real(&t, 0), 1.0);
        assert_eq!(tensor_get_imag(&t, 0), 1.0);
        assert_eq!(tensor_get_real(&t, 1), 2.0);
        assert_eq!(tensor_get_imag(&t, 1), 2.0);
    }

    #[test]
    fn reductions_reject_empty_domains_and_nonfinite_results() {
        let empty = tensor(&[0], &[]);
        assert!(matches!(
            tensor_reduce(&crate::heap::Heap::default(), &empty, 0)
                .unwrap()
                .kind,
            ValueKind::Number(0.0)
        ));
        for op in 1..4 {
            assert!(matches!(
                tensor_reduce(&crate::heap::Heap::default(), &empty, op),
                Err(LanaError::InvalidParameters)
            ));
        }
        let overflow = tensor(&[2], &[f64::MAX, f64::MAX]);
        assert!(matches!(
            tensor_reduce(&crate::heap::Heap::default(), &overflow, 0),
            Err(LanaError::InvalidParameters)
        ));
        let mut complex = tensor_new(&crate::heap::Heap::default(), 1, &[2], true).unwrap();
        set_f64(&mut complex, &[1.0, f64::INFINITY, 2.0, 0.0]);
        assert!(matches!(
            tensor_reduce(&crate::heap::Heap::default(), &complex, 0),
            Err(LanaError::InvalidParameters)
        ));
        set_f64(&mut complex, &[f64::MAX, 0.0, f64::MAX, 0.0]);
        assert!(matches!(
            tensor_reduce(&crate::heap::Heap::default(), &complex, 0),
            Err(LanaError::InvalidParameters)
        ));
    }

    /// Read a tensor's elements back as f64s: the real parts for a real tensor,
    /// or the interleaved [re, im] pairs for a complex tensor.
    fn tensor_f64(t: &Tensor) -> Vec<f64> {
        let count = tensor_element_count(t);
        if t.is_complex {
            let mut out = Vec::with_capacity(count * 2);
            for i in 0..count {
                out.push(tensor_get_real(t, i));
                out.push(tensor_get_imag(t, i));
            }
            out
        } else {
            (0..count).map(|i| tensor_get_real(t, i)).collect()
        }
    }

    /// Write f64s into a tensor: the real parts for a real tensor, or the
    /// interleaved [re, im] pairs for a complex tensor.
    fn set_f64(t: &mut Tensor, data: &[f64]) {
        if t.is_complex {
            for (i, pair) in data.chunks(2).enumerate() {
                tensor_set_real(t, i, pair[0]);
                tensor_set_imag(t, i, pair[1]);
            }
        } else {
            for (i, v) in data.iter().enumerate() {
                tensor_set_real(t, i, *v);
            }
        }
    }

    fn tensor(shape: &[usize], data: &[f64]) -> Tensor {
        let mut t = tensor_new(&crate::heap::Heap::default(), shape.len(), shape, false).unwrap();
        set_f64(&mut t, data);
        t
    }

    #[test]
    fn new_computes_row_major_strides() {
        let t = tensor_new(&crate::heap::Heap::default(), 2, &[2, 3], false).unwrap();
        assert_eq!(t.ndim, 2);
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.strides, vec![3, 1]);
        assert_eq!(t.data.len(), 48);
        assert!(!t.is_complex);
    }

    #[test]
    fn new_zero_dim_is_scalar() {
        let t = tensor_new(&crate::heap::Heap::default(), 0, &[], false).unwrap();
        assert_eq!(t.ndim, 0);
        assert_eq!(t.data.len(), 8);
    }

    #[test]
    fn elementwise_add_broadcasts() {
        let a = tensor(&[2, 1], &[1.0, 2.0]);
        let b = tensor(&[1, 3], &[10.0, 20.0, 30.0]);
        let r = tensor_elementwise(&crate::heap::Heap::default(), &a, &b, 0).unwrap();
        assert_eq!(r.shape, vec![2, 3]);
        assert_eq!(tensor_f64(&r), vec![11.0, 21.0, 31.0, 12.0, 22.0, 32.0]);
    }

    #[test]
    fn elementwise_div_by_zero_is_invalid() {
        let a = tensor(&[1], &[1.0]);
        let b = tensor(&[1], &[0.0]);
        assert!(matches!(
            tensor_elementwise(&crate::heap::Heap::default(), &a, &b, 3),
            Err(LanaError::InvalidParameters)
        ));
    }

    #[test]
    fn elementwise_mismatched_complex_is_type_error() {
        let a = tensor(&[1], &[1.0]);
        let mut b = tensor(&[1], &[1.0]);
        b.is_complex = true;
        b.dtype = TensorDtype::Complex;
        assert!(matches!(
            tensor_elementwise(&crate::heap::Heap::default(), &a, &b, 0),
            Err(LanaError::Type)
        ));
    }

    #[test]
    fn matmul_1d_dot_product() {
        let a = tensor(&[3], &[1.0, 2.0, 3.0]);
        let b = tensor(&[3], &[4.0, 5.0, 6.0]);
        let r = tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64).unwrap();
        assert_eq!(r.ndim, 0);
        assert_eq!(tensor_f64(&r), vec![32.0]);
    }

    #[test]
    fn matmul_2d() {
        let a = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = tensor(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let r = tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64).unwrap();
        assert_eq!(r.shape, vec![2, 2]);
        assert_eq!(tensor_f64(&r), vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matmul_incompatible_is_invalid() {
        let a = tensor(&[2, 3], &[1.0; 6]);
        let b = tensor(&[2, 2], &[1.0; 4]);
        assert!(matches!(
            tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64),
            Err(LanaError::InvalidParameters)
        ));
    }

    /// A view over `base` sharing its buffer: custom shape/strides/offset.
    fn view(base: &Tensor, shape: &[usize], strides: &[usize], offset: usize) -> Tensor {
        base.view(&crate::heap::Heap::default(), shape, strides, offset)
            .unwrap()
    }

    #[test]
    fn matmul_vector_matrix_promotions() {
        // 1d x 2d promotes the vector to a row: [1,2,3] . [[1,2],[3,4],[5,6]].
        let a = tensor(&[3], &[1.0, 2.0, 3.0]);
        let b = tensor(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r = tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64).unwrap();
        assert_eq!(r.shape, vec![2]);
        assert_eq!(tensor_f64(&r), vec![22.0, 28.0]);

        // 2d x 1d promotes the vector to a column: [[1,2,3],[4,5,6]] . [1,2,3].
        let m = tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r = tensor_matmul(&crate::heap::Heap::default(), &m, &a, TensorDtype::F64).unwrap();
        assert_eq!(r.shape, vec![2]);
        assert_eq!(tensor_f64(&r), vec![14.0, 32.0]);
    }

    #[test]
    fn matmul_batched_broadcast() {
        // a[2,2,2] . b[1,2,2] -> [2,2,2]; b's batch dim 1 broadcasts to 2.
        let a = tensor(&[2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let b = tensor(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]); // identity
        let r = tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64).unwrap();
        assert_eq!(r.shape, vec![2, 2, 2]);
        assert_eq!(tensor_f64(&r), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn matmul_complex_zgemm() {
        // (iI) . (iI) = -I, interleaved [re, im] per element.
        let mut a = tensor_new(&crate::heap::Heap::default(), 2, &[2, 2], true).unwrap();
        set_f64(&mut a, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let mut b = tensor_new(&crate::heap::Heap::default(), 2, &[2, 2], true).unwrap();
        set_f64(&mut b, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let r = tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::Complex).unwrap();
        assert!(r.is_complex);
        assert_eq!(
            tensor_f64(&r),
            vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]
        );
    }

    #[test]
    fn matmul_direct_strided_view() {
        // Columns 0:3 of a 2x4 base keep column stride 1 but row stride 4, so
        // lda = 4 > K = 3 and BLAS reads the true row stride.
        let base = tensor(&[2, 4], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let a = view(&base, &[2, 3], &[4, 1], 0);
        let b = tensor(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let r = tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64).unwrap();
        assert_eq!(r.shape, vec![2, 2]);
        assert_eq!(tensor_f64(&r), vec![4.0, 5.0, 12.0, 13.0]);
    }

    #[test]
    fn selected_positions_follow_forward_indexing() {
        let heap = crate::heap::Heap::default();
        let t = tensor(&[2, 3], &[0.0; 6]);
        let pos = |spec: Value| tensor_f64(&tensor_selected_positions(&heap, &t, &spec).unwrap());
        assert_eq!(pos(Value::number(1.0)), vec![3.0, 4.0, 5.0]);
        assert_eq!(pos(Value::number(-1.0)), vec![3.0, 4.0, 5.0]);
        let element = tensor_selected_positions(
            &heap,
            &t,
            &array(vec![Value::number(1.0), Value::number(2.0)]),
        )
        .unwrap();
        assert_eq!(element.ndim, 0);
        assert_eq!(tensor_f64(&element), vec![5.0]);
    }

    #[test]
    fn scalar_operand_side_is_respected() {
        let heap = crate::heap::Heap::default();
        let x = tensor(&[2], &[0.5, -0.25]);
        let f =
            |op, left| tensor_f64(&tensor_elementwise_scalar(&heap, &x, 2.0, op, left).unwrap());
        assert_eq!(f(1, false), vec![-1.5, -2.25]);
        assert_eq!(f(1, true), vec![1.5, 2.25]);
        assert_eq!(f(3, false), vec![0.25, -0.125]);
        assert_eq!(f(3, true), vec![4.0, -8.0]);
        assert_eq!(f(0, true), f(0, false));
        assert_eq!(f(2, true), f(2, false));
        assert_eq!(
            tensor_elementwise_scalar(&heap, &x, 2.0, 4, false).unwrap_err(),
            LanaError::Type
        );
        let zero = tensor(&[1], &[0.0]);
        assert_eq!(
            tensor_elementwise_scalar(&heap, &zero, 1.0, 3, true).unwrap_err(),
            LanaError::InvalidParameters
        );
        // Complex: 1 - (1 + 2i) = -2i; 5 / (1 + 2i) = 1 - 2i.
        let mut z = tensor_new(&heap, 1, &[1], true).unwrap();
        set_f64(&mut z, &[1.0, 2.0]);
        assert_eq!(
            tensor_f64(&tensor_elementwise_scalar(&heap, &z, 1.0, 1, true).unwrap()),
            vec![0.0, -2.0]
        );
        assert_eq!(
            tensor_f64(&tensor_elementwise_scalar(&heap, &z, 5.0, 3, true).unwrap()),
            vec![1.0, -2.0]
        );
    }

    #[test]
    fn matmul_packs_overlapping_rows() {
        // A transposed [2,1] column is a [1,2] row with strides [1,1]; a
        // transposed [1,2] row is a [2,1] column with strides [1,1]. Their
        // row strides are shorter than a row, which BLAS rejects by aborting
        // the process, so they must be packed or given ld = row length.
        let col = tensor(&[2, 1], &[0.5, -0.3]);
        let row = tensor(&[1, 2], &[1.0, 2.0]);
        let col_t = view(&col, &[1, 2], &[1, 1], 0);
        let row_t = view(&row, &[2, 1], &[1, 1], 0);
        let heap = crate::heap::Heap::default();
        let r = tensor_matmul(&heap, &col_t, &row_t, TensorDtype::F64).unwrap();
        assert_eq!(r.shape, vec![1, 1]);
        assert!((tensor_f64(&r)[0] - (-0.1)).abs() < 1e-15);
        let outer = tensor_matmul(&heap, &row_t, &col_t, TensorDtype::F64).unwrap();
        assert_eq!(outer.shape, vec![2, 2]);
        assert_eq!(tensor_f64(&outer), vec![0.5, -0.3, 1.0, -0.6]);
        let square = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let left = tensor_matmul(&heap, &col_t, &square, TensorDtype::F64).unwrap();
        let got = tensor_f64(&left);
        assert!(
            (got[0] - (-0.4)).abs() < 1e-15 && (got[1] - (-0.2)).abs() < 1e-15,
            "{got:?}"
        );
    }

    #[test]
    fn matmul_packed_noncontiguous_core() {
        // Columns 0:4:2 of a 2x4 base have column stride 2, so the operand is
        // gathered into scratch before the backend call.
        let base = tensor(&[2, 4], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let a = view(&base, &[2, 2], &[4, 2], 0);
        let b = tensor(&[2, 2], &[1.0, 1.0, 0.0, 1.0]);
        let r = tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64).unwrap();
        assert_eq!(r.shape, vec![2, 2]);
        assert_eq!(tensor_f64(&r), vec![1.0, 4.0, 5.0, 12.0]);
    }

    #[test]
    fn matmul_empty_contraction() {
        // [2,0] . [0,3] -> [2,3] of zeros (the sum over an empty contraction).
        let a = tensor(&[2, 0], &[]);
        let b = tensor(&[0, 3], &[]);
        let r = tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64).unwrap();
        assert_eq!(r.shape, vec![2, 3]);
        assert_eq!(tensor_f64(&r), vec![0.0; 6]);
    }

    #[test]
    fn matmul_mismatched_complex_is_type_error() {
        let mut a = tensor_new(&crate::heap::Heap::default(), 2, &[2, 2], true).unwrap();
        set_f64(&mut a, &[0.0; 8]);
        let b = tensor(&[2, 2], &[1.0; 4]);
        assert!(matches!(
            tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64),
            Err(LanaError::Type)
        ));
    }

    #[test]
    fn matmul_rank_zero_is_invalid() {
        let a = tensor(&[], &[1.0]);
        let b = tensor(&[2, 2], &[1.0; 4]);
        assert!(matches!(
            tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64),
            Err(LanaError::InvalidParameters)
        ));
    }

    #[test]
    fn matmul_incompatible_batch_is_invalid() {
        let a = tensor(&[3, 2, 2], &[1.0; 12]);
        let b = tensor(&[2, 2, 2], &[1.0; 8]);
        assert!(matches!(
            tensor_matmul(&crate::heap::Heap::default(), &a, &b, TensorDtype::F64),
            Err(LanaError::InvalidParameters)
        ));
    }

    #[test]
    fn reduce_sum_mean_max_min() {
        let t = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let sum = tensor_reduce(&crate::heap::Heap::default(), &t, 0).unwrap();
        let mean = tensor_reduce(&crate::heap::Heap::default(), &t, 1).unwrap();
        let max = tensor_reduce(&crate::heap::Heap::default(), &t, 2).unwrap();
        let min = tensor_reduce(&crate::heap::Heap::default(), &t, 3).unwrap();
        assert!(matches!(sum.kind, ValueKind::Number(n) if n == 10.0));
        assert!(matches!(mean.kind, ValueKind::Number(n) if n == 2.5));
        assert!(matches!(max.kind, ValueKind::Number(n) if n == 4.0));
        assert!(matches!(min.kind, ValueKind::Number(n) if n == 1.0));
    }

    #[test]
    fn reduce_complex_max_is_type_error() {
        let mut t = tensor(&[2], &[1.0, 2.0]);
        t.is_complex = true;
        assert!(matches!(
            tensor_reduce(&crate::heap::Heap::default(), &t, 2),
            Err(LanaError::Type)
        ));
    }

    #[test]
    fn infer_shape_nested() {
        let v = array(vec![
            array(vec![Value::number(1.0), Value::number(2.0)]),
            array(vec![Value::number(3.0), Value::number(4.0)]),
        ]);
        assert_eq!(
            &*tensor_infer_shape(&crate::heap::Heap::default(), &v).unwrap(),
            &[2, 2]
        );
    }

    #[test]
    fn infer_shape_ragged_is_invalid() {
        let v = array(vec![
            array(vec![Value::number(1.0), Value::number(2.0)]),
            array(vec![Value::number(3.0)]),
        ]);
        assert_eq!(
            tensor_infer_shape(&crate::heap::Heap::default(), &v),
            Err(LanaError::InvalidParameters)
        );
    }

    #[test]
    fn shape_from_array_rejects_non_number() {
        let v = array(vec![Value::string(Arc::from("x"))]);
        assert_eq!(
            tensor_shape_from_array(&crate::heap::Heap::default(), &v),
            Err(LanaError::Type)
        );
    }

    #[test]
    fn shape_from_array_rejects_fractional() {
        let v = array(vec![Value::number(2.5)]);
        assert_eq!(
            tensor_shape_from_array(&crate::heap::Heap::default(), &v),
            Err(LanaError::InvalidParameters)
        );
    }

    #[test]
    fn read_file_keeps_stored_bits() {
        let heap = crate::heap::Heap::new(1024 * 1024);
        // NaN with a payload, -0, an f32 subnormal and infinity, after a 3-byte header.
        let words = [0x7fc0_1234u32, 0x8000_0000, 0x0000_0001, 0x7f80_0000];
        let mut bytes = vec![1u8, 2, 3];
        bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        let path = std::env::temp_dir().join(format!("lana-read-file-{}.bin", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let shape = Value::array(Arc::new(std::sync::Mutex::new(
            crate::value::Array::from_items(&heap, vec![Value::number(4.0)]).unwrap(),
        )));
        let read = |dtype| {
            tensor_read_file(
                &heap,
                path.to_str().unwrap(),
                dtype,
                &shape,
                &Value::number(3.0),
            )
        };
        let t = read(TensorDtype::F32).unwrap();
        for (i, word) in words.iter().enumerate() {
            assert_eq!(
                &t.data[i * 4..i * 4 + 4],
                &word.to_ne_bytes(),
                "f32 word {i}"
            );
        }
        let h = read(TensorDtype::F16).unwrap();
        assert_eq!(
            &h.data[..8],
            &bytes[3..11]
                .chunks(2)
                .flat_map(|c| u16::from_le_bytes([c[0], c[1]]).to_ne_bytes())
                .collect::<Vec<_>>()[..]
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn f16_rounding_rounds_once_in_the_subnormal_range() {
        // 4.50000012 steps of 2^-24: rounding to 11 bits first, then to the grid, gave 4.
        assert_eq!(f64_to_f16_bits(f32::from_bits(0x3490_0001) as f64), 0x0005);
        // Exact ties go to even, keeping the sign of zero.
        assert_eq!(f64_to_f16_bits(-(2f64.powi(-25))), 0x8000);
        assert_eq!(f64_to_f16_bits(2f64.powi(-25) * 3.0), 0x0002);
        assert_eq!(f64_to_f16_bits(2f64.powi(-24) * 1023.5), 0x0400); // rounds up to the smallest normal
        assert_eq!(f64_to_f16_bits(2f64.powi(-26)), 0x0000);
        assert_eq!(f64_to_f16_bits(65519.0), 0x7BFF);
        assert_eq!(f64_to_f16_bits(65520.0), 0x7C00);
    }

    fn unpack_uncertain(v: &Value) -> (Arc<Tensor>, Arc<Tensor>) {
        let (pred, var, unc) = tensor_uncertainty_unpack(v).unwrap();
        assert!(unc);
        (pred, var.unwrap())
    }

    #[test]
    fn uncertainty_elementwise_add_sub() {
        let a = tensor(&[2], &[1.0, 2.0]);
        let va = tensor(&[2], &[0.5, 0.25]);
        let b = tensor(&[2], &[3.0, 4.0]);
        let vb = tensor(&[2], &[0.125, 0.0625]);

        let (pred, var) = unpack_uncertain(
            &tensor_elementwise_uncertain(&crate::heap::Heap::default(), &a, &va, &b, &vb, 0)
                .unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [4.0, 6.0]);
        assert_eq!(tensor_f64(&var), [0.625, 0.3125]);

        let (pred, var) = unpack_uncertain(
            &tensor_elementwise_uncertain(&crate::heap::Heap::default(), &a, &va, &b, &vb, 1)
                .unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [-2.0, -2.0]);
        assert_eq!(tensor_f64(&var), [0.625, 0.3125]);
    }

    #[test]
    fn uncertainty_elementwise_mul_div() {
        let a = tensor(&[2], &[1.0, 2.0]);
        let va = tensor(&[2], &[0.5, 0.25]);
        let b = tensor(&[2], &[3.0, 4.0]);
        let vb = tensor(&[2], &[0.125, 0.0625]);

        let (pred, var) = unpack_uncertain(
            &tensor_elementwise_uncertain(&crate::heap::Heap::default(), &a, &va, &b, &vb, 2)
                .unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [3.0, 8.0]);
        assert_eq!(tensor_f64(&var), [4.625, 4.25]);

        let d = tensor(&[2], &[1.0, 1.0]);
        let vd = tensor(&[2], &[1.0, 1.0]);
        let e = tensor(&[2], &[2.0, 2.0]);
        let ve = tensor(&[2], &[1.0, 1.0]);
        let (pred, var) = unpack_uncertain(
            &tensor_elementwise_uncertain(&crate::heap::Heap::default(), &d, &vd, &e, &ve, 3)
                .unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [0.5, 0.5]);
        assert_eq!(tensor_f64(&var), [0.3125, 0.3125]);
    }

    #[test]
    fn uncertainty_matmul_dot() {
        let a = tensor(&[2], &[1.0, 2.0]);
        let va = tensor(&[2], &[0.5, 0.25]);
        let b = tensor(&[2], &[3.0, 4.0]);
        let vb = tensor(&[2], &[0.125, 0.0625]);
        let (pred, var) = unpack_uncertain(
            &tensor_matmul_uncertain(&crate::heap::Heap::default(), &a, &va, &b, &vb).unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [11.0]);
        assert_eq!(tensor_f64(&var), [8.875]);
    }

    #[test]
    fn uncertainty_reduce_sum_mean() {
        let s = tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let vs = tensor(&[4], &[0.5, 0.25, 0.125, 0.0625]);

        let (pred, var) = unpack_uncertain(
            &tensor_reduce_uncertain(&crate::heap::Heap::default(), &s, &vs, 0, None).unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [10.0]);
        assert_eq!(tensor_f64(&var), [0.9375]);

        let (pred, var) = unpack_uncertain(
            &tensor_reduce_uncertain(&crate::heap::Heap::default(), &s, &vs, 1, None).unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [2.5]);
        assert_eq!(tensor_f64(&var), [0.05859375]);

        // Axis reduction over a 2x2 tensor.
        let m = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let vm = tensor(&[2, 2], &[0.5, 0.25, 0.125, 0.0625]);
        let axis = Value::number(0.0);
        let (pred, var) = unpack_uncertain(
            &tensor_reduce_uncertain(&crate::heap::Heap::default(), &m, &vm, 0, Some(&axis))
                .unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [4.0, 6.0]);
        assert_eq!(tensor_f64(&var), [0.625, 0.3125]);

        let (pred, var) = unpack_uncertain(
            &tensor_reduce_uncertain(&crate::heap::Heap::default(), &m, &vm, 1, Some(&axis))
                .unwrap(),
        );
        assert_eq!(tensor_f64(&pred), [2.0, 3.0]);
        assert_eq!(tensor_f64(&var), [0.15625, 0.078125]);
    }

    #[test]
    fn uncertainty_rejects_complex_and_nonfinite() {
        let a = tensor(&[2], &[1.0, 2.0]);
        let va = tensor(&[2], &[0.5, 0.25]);
        let b = tensor(&[2], &[3.0, 4.0]);
        let vb = tensor(&[2], &[0.125, 0.0625]);

        let mut ca = tensor(&[2], &[1.0, 2.0]);
        ca.is_complex = true;
        assert!(matches!(
            tensor_elementwise_uncertain(&crate::heap::Heap::default(), &ca, &va, &b, &vb, 0),
            Err(LanaError::Type)
        ));

        let vinf = tensor(&[2], &[0.5, f64::INFINITY]);
        assert!(matches!(
            tensor_elementwise_uncertain(&crate::heap::Heap::default(), &a, &vinf, &b, &vb, 0),
            Err(LanaError::InvalidParameters)
        ));
    }

    #[test]
    fn uncertainty_unpack_rejects_malformed_maps() {
        let a = tensor(&[2], &[1.0, 2.0]);
        let va = tensor(&[2], &[0.5, 0.25]);

        // Wrong entry count.
        let mut map1 = Map::new(&crate::heap::Heap::default(), 1).unwrap();
        map1.set(
            Arc::from("prediction"),
            Value::tensor(Arc::new(
                a.try_clone(&crate::heap::Heap::default()).unwrap(),
            )),
            false,
        )
        .unwrap();
        assert!(matches!(
            tensor_uncertainty_unpack(&Value::map(Arc::new(Mutex::new(map1)))),
            Err(LanaError::Type)
        ));

        // Wrong key.
        let mut map2 = Map::new(&crate::heap::Heap::default(), 2).unwrap();
        map2.set(
            Arc::from("prediction"),
            Value::tensor(Arc::new(
                a.try_clone(&crate::heap::Heap::default()).unwrap(),
            )),
            false,
        )
        .unwrap();
        map2.set(
            Arc::from("variance"),
            Value::tensor(Arc::new(
                va.try_clone(&crate::heap::Heap::default()).unwrap(),
            )),
            false,
        )
        .unwrap();
        assert!(matches!(
            tensor_uncertainty_unpack(&Value::map(Arc::new(Mutex::new(map2)))),
            Err(LanaError::Type)
        ));

        // Non-tensor value.
        let mut map3 = Map::new(&crate::heap::Heap::default(), 2).unwrap();
        map3.set(
            Arc::from("prediction"),
            Value::tensor(Arc::new(
                a.try_clone(&crate::heap::Heap::default()).unwrap(),
            )),
            false,
        )
        .unwrap();
        map3.set(Arc::from("uncertainty"), Value::number(1.0), false)
            .unwrap();
        assert!(matches!(
            tensor_uncertainty_unpack(&Value::map(Arc::new(Mutex::new(map3)))),
            Err(LanaError::Type)
        ));

        // A bare tensor is certain.
        let (pred, var, unc) = tensor_uncertainty_unpack(&Value::tensor(Arc::new(
            a.try_clone(&crate::heap::Heap::default()).unwrap(),
        )))
        .unwrap();
        assert!(!unc);
        assert!(var.is_none());
        assert_eq!(tensor_f64(&pred), [1.0, 2.0]);
    }

    #[test]
    fn dtype_rounding_and_string_roundtrip() {
        // f16 round-to-nearest-even: 0.1 -> 0.0999755859375.
        assert_eq!(round_f16(0.1), 0.0999755859375);
        // bf16 round-to-nearest-even: 3.2 -> 3.203125.
        assert_eq!(round_bf16(3.2), 3.203125);
        // f16 overflow to inf (max finite f16 is 65504).
        assert_eq!(round_f16(65520.0), f64::INFINITY);
        // f16 halfway rounds to even: 0.5 is exact; 1.0 + 2^-11 rounds to 1.0.
        assert_eq!(round_f16(0.5), 0.5);
        assert_eq!(round_f16(1.0 + 2f64.powi(-11)), 1.0);
        // Non-finite and zero pass through unchanged.
        assert!(round_f16(f64::NAN).is_nan());
        assert_eq!(round_f16(0.0), 0.0);
        assert_eq!(round_bf16(0.0), 0.0);

        // TensorDtype string round-trip.
        for (dtype, name) in [
            (TensorDtype::F64, "f64"),
            (TensorDtype::F32, "f32"),
            (TensorDtype::F16, "f16"),
            (TensorDtype::Bf16, "bf16"),
            (TensorDtype::Complex, "complex"),
        ] {
            assert_eq!(dtype.as_str(), name);
            assert_eq!(TensorDtype::from_str(name), Some(dtype));
        }
        assert_eq!(TensorDtype::from_str("int8"), None);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod resident_tests {
    use super::*;

    /// D046: a device result as its first reader sees it, with the deferred error of the work it
    /// depends on.
    fn settled<T: Settle>(result: Result<T, LanaError>) -> Result<T, LanaError> {
        let value = result?;
        value.ready()?;
        Ok(value)
    }

    trait Settle {
        fn ready(&self) -> Result<(), LanaError>;
    }
    impl Settle for Tensor {
        fn ready(&self) -> Result<(), LanaError> {
            self.device_buffer.as_ref().map_or(Ok(()), |b| b.ready())
        }
    }
    impl Settle for Value {
        fn ready(&self) -> Result<(), LanaError> {
            match &self.kind {
                ValueKind::Tensor(t) => t.ready(),
                _ => Ok(()),
            }
        }
    }
    impl Settle for Arc<Tensor> {
        fn ready(&self) -> Result<(), LanaError> {
            (**self).ready()
        }
    }
    impl Settle for (Tensor, Tensor) {
        fn ready(&self) -> Result<(), LanaError> {
            self.0.ready()?;
            self.1.ready()
        }
    }

    /// A fresh `gpu` capability for tensors these tests place on Metal by hand (D040).
    fn test_grant() -> Arc<crate::value::CapabilityToken> {
        Arc::new(crate::value::CapabilityToken {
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
    #[test]
    fn resident_chain_lifetime_and_budget() {
        assert!(metal::metal_available(), "requires a real Metal GPU");
        let heap = crate::heap::Heap::new(1024 * 1024);
        let baseline = heap.live_bytes();
        {
            let make = |shape: &[usize], values: &[f64]| {
                let mut t = tensor_new_dtype(&heap, shape.len(), shape, TensorDtype::F32).unwrap();
                for (i, v) in values.iter().enumerate() {
                    tensor_set_real(&mut t, i, *v);
                }
                t.device = TensorDevice::Metal;
                t.device_grants = vec![test_grant()];
                promote_device(&heap, &mut t).unwrap();
                t
            };
            metal::probe::UPLOAD_BYTES.with(|v| v.set(0));
            metal::probe::ALLOCATIONS.with(|v| v.set(0));
            let a = make(&[2, 3], &[1., -2., 3., -1., 2., -3.]);
            let b = make(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
            let c = make(&[2, 1], &[2., 3.]);
            metal::probe::READS.with(|v| v.set(0));
            metal::probe::DISPATCHES.with(|v| v.set(0));
            let first = tensor_matmul(&heap, &a, &b, TensorDtype::F32).unwrap();
            assert!(matches!(
                &*first.data,
                crate::value::TensorStorage::Device(_)
            ));
            let alias = first.try_clone(&heap).unwrap();
            drop(first);
            let activated = tensor_unary_math(&heap, &alias, 3).unwrap();
            let ValueKind::Tensor(activated) = activated.kind else {
                panic!("tensor expected")
            };
            let result = tensor_matmul(&heap, &activated, &c, TensorDtype::F32).unwrap();
            assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
            assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 3);
            assert_eq!(metal::probe::UPLOAD_BYTES.with(|v| v.get()), 56);
            // D046: three inputs, three outputs and one shared status buffer, nothing submitted yet.
            assert_eq!(metal::probe::ALLOCATIONS.with(|v| v.get()), 7);
            metal::flush();
            let before = heap.live_bytes();
            metal::probe::FAIL.with(|v| v.set(true));
            assert!(matches!(
                tensor_matmul(&heap, &a, &b, TensorDtype::F32),
                Err(LanaError::UnsupportedOperation)
            ));
            // D046: the queued dispatch holds its charges until its batch completes.
            metal::flush();
            assert_eq!(heap.live_bytes(), before);
            assert_eq!(tensor_get_real(&result, 0), 11.);
            assert_eq!(tensor_get_real(&result, 1), 0.);
            let tiny = crate::heap::Heap::new(1);
            assert!(matches!(
                tensor_matmul(&tiny, &a, &b, TensorDtype::F32),
                Err(LanaError::Oom)
            ));
            assert_eq!(tiny.live_bytes(), 0);
            assert!(tensor_matmul(&heap, &a, &c, TensorDtype::F32).is_err());
        }
        assert_eq!(heap.live_bytes(), baseline);
    }
    #[test]
    fn resident_shapes_repetition_and_errors() {
        assert!(metal::metal_available());
        let heap = crate::heap::Heap::new(4 * 1024 * 1024);
        for _ in 0..3 {
            for (m, k, n) in [(1, 1, 1), (17, 23, 19), (0, 3, 2), (2, 0, 3), (2, 3, 0)] {
                {
                    let mut a = tensor_new_dtype(&heap, 2, &[m, k], TensorDtype::F32).unwrap();
                    let mut b = tensor_new_dtype(&heap, 2, &[k, n], TensorDtype::F32).unwrap();
                    for i in 0..m * k {
                        tensor_set_real(&mut a, i, (i as f64 % 7. - 3.) / 8.);
                    }
                    for i in 0..k * n {
                        tensor_set_real(&mut b, i, (i as f64 % 5. - 2.) / 8.);
                    }
                    let reference = tensor_matmul(&heap, &a, &b, TensorDtype::F32).unwrap();
                    a.device = TensorDevice::Metal;
                    a.device_grants = vec![test_grant()];
                    b.device = TensorDevice::Metal;
                    b.device_grants = vec![test_grant()];
                    promote_device(&heap, &mut a).unwrap();
                    promote_device(&heap, &mut b).unwrap();
                    let result = tensor_matmul(&heap, &a, &b, TensorDtype::F32).unwrap();
                    for i in 0..m * n {
                        assert!(
                            (tensor_get_real(&result, i) - tensor_get_real(&reference, i)).abs()
                                < 1e-5
                        );
                    }
                    let activated = tensor_unary_math(&heap, &result, 3).unwrap();
                    let ValueKind::Tensor(activated) = activated.kind else {
                        panic!()
                    };
                    for i in 0..m * n {
                        assert!(
                            (tensor_get_real(&activated, i)
                                - tensor_get_real(&reference, i).max(0.))
                            .abs()
                                < 1e-5
                        );
                    }
                    b.device = TensorDevice::Cpu;
                    assert!(matches!(
                        tensor_matmul(&heap, &a, &b, TensorDtype::F32),
                        Err(LanaError::InvalidParameters)
                    ));
                }
                assert_eq!(heap.live_bytes(), 0);
            }
        }
    }
    #[test]
    fn resident_elementwise_matches_cpu_bits() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let mut seed = 0x9e37_79b9_u32;
        let mut make = |shape: &[usize], divisor: bool| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, TensorDtype::F32).unwrap();
            for i in 0..shape.iter().product::<usize>() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                // Raw bit patterns cover subnormals, huge values, NaN and infinities.
                let mut v = f32::from_bits(seed);
                if divisor && v == 0.0 {
                    v = 1.0;
                }
                tensor_set_real(&mut cpu, i, v as f64);
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let same = |x: f64, y: f64| (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits();
        // Apple GPUs flush f32 subnormal operands and results to signed zero.
        let ftz = |v: f32| {
            if v.is_subnormal() {
                0.0f32.copysign(v)
            } else {
                v
            }
        };
        let f32_op = |op: u32, x: f32, z: f32| match op {
            0 => x + z,
            1 => x - z,
            2 => x * z,
            _ => x / z,
        };
        // Element offsets of `t` broadcast against `out`, in output order.
        let broadcast_index = |t: &Tensor, out: &Tensor| {
            let mut strides = vec![0; out.ndim];
            tensor_broadcast_strides(t, out.ndim, &out.shape, &mut strides);
            (0..tensor_element_count(out))
                .map(|lin| {
                    let mut rem = lin;
                    let mut index = t.offset;
                    for d in (0..out.ndim).rev() {
                        index += rem % out.shape[d] * strides[d];
                        rem /= out.shape[d];
                    }
                    index
                })
                .collect::<Vec<_>>()
        };
        let shapes: [(&[usize], &[usize]); 6] = [
            (&[3, 5], &[3, 5]),
            (&[4, 2048], &[2048]),
            (&[4, 2048], &[4, 1]),
            (&[2, 1, 3], &[4, 1]),
            (&[], &[3]),
            (&[0, 3], &[3]),
        ];
        for (a_shape, b_shape) in shapes {
            let (a_cpu, a_gpu) = make(a_shape, false);
            let (b_cpu, b_gpu) = make(b_shape, true);
            for op in 0..4 {
                let expected = tensor_elementwise(&heap, &a_cpu, &b_cpu, op).unwrap();
                metal::probe::READS.with(|v| v.set(0));
                let dispatches = metal::probe::DISPATCHES.with(|v| v.get());
                let actual = tensor_elementwise(&heap, &a_gpu, &b_gpu, op).unwrap();
                assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
                let count = tensor_element_count(&expected);
                assert_eq!(
                    metal::probe::DISPATCHES.with(|v| v.get()),
                    dispatches + usize::from(count > 0)
                );
                assert!(matches!(
                    &*actual.data,
                    crate::value::TensorStorage::Device(_)
                ));
                assert_eq!(actual.shape, expected.shape);
                let (a_b, b_b) = (
                    broadcast_index(&a_cpu, &expected),
                    broadcast_index(&b_cpu, &expected),
                );
                for i in 0..count {
                    let (x, z) = (
                        tensor_get_real(&a_cpu, a_b[i]) as f32,
                        tensor_get_real(&b_cpu, b_b[i]) as f32,
                    );
                    // The host path is the correctly rounded f32 operation.
                    assert!(same(tensor_get_real(&expected, i), f32_op(op, x, z) as f64));
                    let model = ftz(f32_op(op, ftz(x), ftz(z)));
                    let y = tensor_get_real(&actual, i);
                    assert!(
                        same(model as f64, y),
                        "op {op} {a_shape:?}x{b_shape:?} [{i}]: {x} {z} -> {model} vs {y}"
                    );
                }
            }
        }
        // A transposed view indexes its base buffer through strides.
        let (a_cpu, a_gpu) = make(&[3, 4], false);
        let (b_cpu, b_gpu) = make(&[4, 3], true);
        let ValueKind::Tensor(a_t) = tensor_transpose(&heap, &a_gpu).unwrap().kind else {
            panic!()
        };
        let ValueKind::Tensor(c_t) = tensor_transpose(&heap, &a_cpu).unwrap().kind else {
            panic!()
        };
        let expected = tensor_elementwise(&heap, &c_t, &b_cpu, 2).unwrap();
        let actual = tensor_elementwise(&heap, &a_t, &b_gpu, 2).unwrap();
        let view = broadcast_index(&c_t, &expected);
        for (i, &index) in view.iter().enumerate() {
            let (x, z) = (
                tensor_get_real(&c_t, index) as f32,
                tensor_get_real(&b_cpu, i) as f32,
            );
            assert!(same(tensor_get_real(&expected, i), f32_op(2, x, z) as f64));
            let model = ftz(f32_op(2, ftz(x), ftz(z))) as f64;
            assert!(same(model, tensor_get_real(&actual, i)));
        }
        // Tensor-scalar on both sides, including scalars that are not f32-exact.
        let (t_cpu, t_gpu) = make(&[4, 2048], true);
        for s in [1e-6, -3.5, 0.1, 1e30, f64::MIN_POSITIVE] {
            for op in 0..4 {
                for left in [false, true] {
                    if op == 3 && !left && s as f32 == 0.0 {
                        continue;
                    }
                    let expected = tensor_elementwise_scalar(&heap, &t_cpu, s, op, left).unwrap();
                    metal::probe::READS.with(|v| v.set(0));
                    let actual = tensor_elementwise_scalar(&heap, &t_gpu, s, op, left).unwrap();
                    assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
                    assert!(matches!(
                        &*actual.data,
                        crate::value::TensorStorage::Device(_)
                    ));
                    for i in 0..tensor_element_count(&expected) {
                        let v = tensor_get_real(&t_cpu, i) as f32;
                        let (x, z) = if left { (s as f32, v) } else { (v, s as f32) };
                        assert!(same(tensor_get_real(&expected, i), f32_op(op, x, z) as f64));
                        let model = ftz(f32_op(op, ftz(x), ftz(z))) as f64;
                        assert!(
                            same(model, tensor_get_real(&actual, i)),
                            "s {s} op {op} left {left} [{i}]"
                        );
                    }
                }
            }
        }
        for zero in [0.0, -0.0] {
            assert_eq!(
                settled(tensor_elementwise_scalar(&heap, &t_gpu, zero, 3, false)).unwrap_err(),
                LanaError::InvalidParameters
            );
        }
        // Errors: a zero or negative-zero divisor and a broadcast mismatch.
        let before = heap.live_bytes();
        for zero in [0.0, -0.0] {
            let mut z = tensor_new_dtype(&heap, 1, &[3], TensorDtype::F32).unwrap();
            tensor_set_real(&mut z, 0, 1.0);
            tensor_set_real(&mut z, 1, zero);
            tensor_set_real(&mut z, 2, 1.0);
            z.device = TensorDevice::Metal;
            z.device_grants = vec![test_grant()];
            promote_device(&heap, &mut z).unwrap();
            let (_, x) = make(&[2, 3], false);
            let before = heap.live_bytes();
            assert_eq!(
                settled(tensor_elementwise(&heap, &x, &z, 3)).unwrap_err(),
                LanaError::InvalidParameters
            );
            assert_eq!(heap.live_bytes(), before);
        }
        let dispatches = metal::probe::DISPATCHES.with(|v| v.get());
        let (_, x) = make(&[2, 3], false);
        let (_, y) = make(&[4], false);
        assert_eq!(
            tensor_elementwise(&heap, &x, &y, 0).unwrap_err(),
            LanaError::InvalidParameters
        );
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), dispatches);
        drop((x, y));
        assert_eq!(heap.live_bytes(), before);
    }
    #[test]
    fn metal_device_output_without_buffer_feeds_resident_ops() {
        let heap = crate::heap::Heap::new(1024 * 1024);
        let make = |value: f64| {
            let mut t = tensor_new_dtype(&heap, 2, &[1, 1], TensorDtype::F32).unwrap();
            tensor_set_real(&mut t, 0, value);
            t.device = TensorDevice::Metal;
            t.device_grants = vec![test_grant()];
            promote_device(&heap, &mut t).unwrap();
            t
        };
        let (matrix, rhs) = (make(4.), make(-8.));
        let ValueKind::Tensor(solved) = tensor_cholesky_solve(&heap, &matrix, &rhs).unwrap().kind
        else {
            panic!("tensor expected")
        };
        assert_eq!(solved.device, TensorDevice::Metal);
        let product = tensor_matmul(&heap, &solved, &matrix, TensorDtype::F32).unwrap();
        assert_eq!(tensor_get_real(&product, 0), -8.);
        let ValueKind::Tensor(relu) = tensor_unary_math(&heap, &solved, 3).unwrap().kind else {
            panic!("tensor expected")
        };
        assert_eq!(tensor_get_real(&relu, 0), 0.);
    }
    #[test]
    fn resident_step_matches_host() {
        let heap = crate::heap::Heap::new(1024 * 1024);
        for value in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            0.0,
            -3.,
            2.,
            1e-40,
        ] {
            let mut input = tensor_new_dtype(&heap, 2, &[1, 1], TensorDtype::F32).unwrap();
            tensor_set_real(&mut input, 0, value);
            let reference = tensor_unary_math(&heap, &input, 4);
            input.device = TensorDevice::Metal;
            input.device_grants = vec![test_grant()];
            promote_device(&heap, &mut input).unwrap();
            let actual = settled(tensor_unary_math(&heap, &input, 4));
            match (reference, actual) {
                (Ok(a), Ok(b)) => {
                    let (ValueKind::Tensor(a), ValueKind::Tensor(b)) = (a.kind, b.kind) else {
                        panic!()
                    };
                    assert_eq!(tensor_get_real(&a, 0), tensor_get_real(&b, 0), "{value}");
                }
                (Err(a), Err(b)) => assert_eq!(a, b),
                _ => panic!("CPU/GPU mismatch for {value}"),
            }
        }
    }
    #[test]
    fn resident_relu_special_values_and_view() {
        let heap = crate::heap::Heap::new(1024 * 1024);
        for value in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            0.0,
            -3.,
            2.,
        ] {
            let mut input = tensor_new_dtype(&heap, 2, &[1, 1], TensorDtype::F32).unwrap();
            tensor_set_real(&mut input, 0, value);
            let reference = tensor_unary_math(&heap, &input, 3);
            input.device = TensorDevice::Metal;
            input.device_grants = vec![test_grant()];
            promote_device(&heap, &mut input).unwrap();
            let actual = settled(tensor_unary_math(&heap, &input, 3));
            match (reference, actual) {
                (Ok(a), Ok(b)) => {
                    let (ValueKind::Tensor(a), ValueKind::Tensor(b)) = (a.kind, b.kind) else {
                        panic!()
                    };
                    assert_eq!(tensor_get_real(&a, 0), tensor_get_real(&b, 0));
                    let view = b.view(&heap, &[1], &[1], 0).unwrap();
                    drop(b);
                    assert_eq!(tensor_get_real(&view, 0), tensor_get_real(&a, 0));
                }
                (Err(a), Err(b)) => assert_eq!(a, b),
                _ => panic!("CPU/GPU mismatch for {value}"),
            }
        }
        assert_eq!(heap.live_bytes(), 0);
    }
    #[test]
    fn resident_exp_sqrt_ulp_bound_and_special_values() {
        // Frozen from Apple M4 Pro, fast math off: exp measured 1.52 ulp, sqrt correctly rounded.
        const BOUND: [(u32, f64); 2] = [(0, 2.0), (2, 0.5)];
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let ftz = |v: f32| {
            if v.is_subnormal() {
                0.0f32.copysign(v)
            } else {
                v
            }
        };
        let exact = |op: u32, x: f32| {
            if op == 0 {
                (x as f64).exp()
            } else {
                (x as f64).sqrt()
            }
        };
        let upload = |values: &[f32]| {
            let mut cpu = tensor_new_dtype(&heap, 1, &[values.len()], TensorDtype::F32).unwrap();
            for (i, v) in values.iter().enumerate() {
                tensor_set_real(&mut cpu, i, *v as f64);
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let run = |t: &Tensor, op: u32| {
            settled(tensor_unary_math(&heap, t, op).map(|v| match v.kind {
                ValueKind::Tensor(t) => t,
                _ => panic!("tensor expected"),
            }))
        };
        // A jittered stride over every f32 bit pattern reaches each binade.
        // A uniform grid adds density where exp gives normal f32 results.
        let sweep = (0u32..1 << 20)
            .map(|k| f32::from_bits(k << 12 | (k.wrapping_mul(2_654_435_761) >> 20)))
            .chain((0..1 << 20).map(|k| -87.0 + k as f32 * (175.7 / (1 << 20) as f32)))
            .collect::<Vec<_>>();
        for (op, bound) in BOUND {
            let accepted = sweep
                .iter()
                .copied()
                .filter(|&x| exact(op, x).is_finite())
                .collect::<Vec<_>>();
            let (cpu, gpu) = upload(&accepted);
            let expected = run(&cpu, op).unwrap();
            metal::probe::READS.with(|v| v.set(0));
            let dispatches = metal::probe::DISPATCHES.with(|v| v.get());
            let actual = run(&gpu, op).unwrap();
            assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
            assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), dispatches + 1);
            assert!(matches!(
                &*actual.data,
                crate::value::TensorStorage::Device(_)
            ));
            let mut worst = (0.0f64, 0.0f32);
            for (i, &x) in accepted.iter().enumerate() {
                let reference = exact(op, x);
                // The host is the correctly rounded f32 result of the f64 value.
                assert_eq!(tensor_get_real(&expected, i), reference as f32 as f64);
                let y = tensor_get_real(&actual, i);
                let flushed = exact(op, ftz(x));
                if flushed.abs() < f32::MIN_POSITIVE as f64 * 2.0 {
                    // Subnormal results flush; the boundary binade may round either way.
                    assert!(
                        y.abs() <= f32::MIN_POSITIVE as f64 * 2.0,
                        "op {op} {x} -> {y}"
                    );
                    continue;
                }
                if flushed >= f32::MAX as f64 {
                    assert!(
                        y == f64::INFINITY || y == f32::MAX as f64,
                        "op {op} {x} -> {y}"
                    );
                    continue;
                }
                let ulp = 2f64.powi(flushed.abs().log2().floor() as i32 - 23);
                let error = (y - flushed).abs() / ulp;
                if error > worst.0 {
                    worst = (error, x);
                }
            }
            println!("op {op}: worst {} ulp at {:e}", worst.0, worst.1);
            assert!(
                worst.0 <= bound,
                "op {op}: {} ulp at {:e}",
                worst.0,
                worst.1
            );
        }
        // One-element tensors: identical errors, and values under the subnormal rule.
        let threshold = f32::from_bits(0x4431_7217);
        let special = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            -f32::MIN_POSITIVE,
            -1.0,
            4.0,
            89.0,
            -200.0,
            threshold,
            f32::from_bits(threshold.to_bits() + 1),
        ];
        let before = heap.live_bytes();
        for op in [0, 2] {
            for x in special {
                let (cpu, gpu) = upload(&[x]);
                let live = heap.live_bytes();
                match (run(&cpu, op), run(&gpu, op)) {
                    (Ok(a), Ok(b)) => {
                        assert_eq!(tensor_get_real(&a, 0), exact(op, x) as f32 as f64);
                        let model = ftz(exact(op, ftz(x)) as f32) as f64;
                        let y = tensor_get_real(&b, 0);
                        let bound = BOUND.iter().find(|b| b.0 == op).unwrap().1;
                        let close = || {
                            let ulp = 2f64.powi(model.abs().log2().floor() as i32 - 23);
                            (y - exact(op, ftz(x))).abs() <= bound * ulp
                        };
                        assert!(
                            model.to_bits() == y.to_bits() || (model.is_normal() && close()),
                            "op {op} {x:e}: {model} vs {y}"
                        );
                    }
                    (Err(a), Err(b)) => {
                        assert_eq!(
                            (a, b),
                            (LanaError::InvalidParameters, LanaError::InvalidParameters)
                        );
                        assert_eq!(heap.live_bytes(), live);
                    }
                    (a, b) => panic!("op {op} {x:e}: CPU {:?} GPU {:?}", a.is_ok(), b.is_ok()),
                }
            }
        }
        assert_eq!(heap.live_bytes(), before);
    }
    #[test]
    fn resident_last_axis_reductions_within_bound() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let mut seed = 0x2545_f491_u32;
        let mut random = |n: usize| {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    // Clearing exponent bit 30 keeps |v| < 2 with every sign, tiny value and subnormal.
                    f32::from_bits(seed & !0x4000_0000)
                })
                .collect::<Vec<_>>()
        };
        let upload = |shape: &[usize], values: &[f32]| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, TensorDtype::F32).unwrap();
            for (i, v) in values.iter().enumerate() {
                tensor_set_real(&mut cpu, i, *v as f64);
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let reduce = |t: &Tensor, op: u32, axis: f64| {
            settled(
                tensor_reduce_axis(&heap, t, op, &Value::number(axis)).map(|v| match v.kind {
                    ValueKind::Tensor(t) => t,
                    _ => panic!("tensor expected"),
                }),
            )
        };
        let ftz = |v: f32| {
            if v.is_subnormal() {
                0.0f32.copysign(v)
            } else {
                v
            }
        };
        let big = 3e38f32;
        let cases: Vec<(Vec<usize>, Vec<f32>)> = vec![
            (vec![4, 2048], random(4 * 2048)),
            (vec![5, 1000], random(5000)),
            (vec![2, 3, 7], random(42)),
            (vec![7], random(7)),
            (vec![3, 1], random(3)),
            (vec![1, 70_000], random(70_000)),
            (vec![0, 5], vec![]),
            // Scaling keeps partial sums finite; the last row's true sum overflows f32.
            (
                vec![3, 3],
                vec![big, big, -big, 2e-38, 1e-38, 5e-39, f32::MAX, f32::MAX, 0.0],
            ),
        ];
        let mut worst = 0.0f64;
        for (shape, values) in &cases {
            let (cpu, gpu) = upload(shape, values);
            let k = shape[shape.len() - 1];
            for op in 0..4 {
                let expected = reduce(&cpu, op, -1.0).unwrap();
                metal::probe::READS.with(|v| v.set(0));
                let dispatches = metal::probe::DISPATCHES.with(|v| v.get());
                let actual = reduce(&gpu, op, -1.0).unwrap();
                assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
                let rows = tensor_element_count(&expected);
                assert_eq!(
                    metal::probe::DISPATCHES.with(|v| v.get()),
                    dispatches + usize::from(rows > 0)
                );
                assert!(matches!(
                    &*actual.data,
                    crate::value::TensorStorage::Device(_)
                ));
                assert_eq!(actual.shape, expected.shape);
                for row in 0..rows {
                    let fiber = &values[row * k..row * k + k];
                    let y = tensor_get_real(&actual, row);
                    let host = tensor_get_real(&expected, row);
                    if op >= 2 {
                        // Metal compares flushed values but returns an input element unchanged, so
                        // subnormal ties may pick a different element; zero signs may differ too.
                        let pick = |a: f32, b: f32| {
                            if (op == 2 && b > a) || (op == 3 && b < a) {
                                b
                            } else {
                                a
                            }
                        };
                        assert_eq!(host, fiber.iter().copied().reduce(pick).unwrap() as f64);
                        let model = fiber.iter().copied().map(ftz).reduce(pick).unwrap();
                        assert!(
                            fiber.iter().any(|&v| v as f64 == y) && ftz(y as f32) == model,
                            "op {op} {shape:?} row {row}: {model:e} vs {y:e}"
                        );
                        continue;
                    }
                    let divisor = if op == 0 { 1.0 } else { k as f64 };
                    // The host rounds its f64 sum once.
                    let sum = fiber.iter().map(|&v| v as f64).sum::<f64>();
                    assert_eq!(host, (sum / divisor) as f32 as f64);
                    // Metal sees subnormal inputs as zero.
                    let reference = fiber.iter().map(|&v| ftz(v) as f64).sum::<f64>() / divisor;
                    let magnitude = fiber.iter().map(|&v| (ftz(v) as f64).abs()).sum::<f64>();
                    if host.is_infinite() {
                        assert_eq!(y, host, "op {op} {shape:?} row {row}");
                        continue;
                    }
                    let bound = (k + 1) as f64 * 2f64.powi(-24) * magnitude / divisor
                        + 2f64.powi(-24) * reference.abs()
                        + f32::MIN_POSITIVE as f64;
                    worst = worst.max((y - reference).abs() / bound);
                    assert!(
                        (y - reference).abs() <= bound,
                        "op {op} {shape:?} row {row}: {y} vs {reference}, bound {bound}"
                    );
                }
            }
        }
        println!("sum/mean: worst error {worst:.2e} of the bound");
        // Empty axis: sum is zero, the rest fail on both devices before any dispatch.
        let (cpu, gpu) = upload(&[3, 0], &[]);
        let dispatches = metal::probe::DISPATCHES.with(|v| v.get());
        let zeros = reduce(&gpu, 0, 1.0).unwrap();
        assert_eq!(
            (0..3)
                .map(|i| tensor_get_real(&zeros, i).to_bits())
                .collect::<Vec<_>>(),
            [0; 3]
        );
        for op in 1..4 {
            assert_eq!(
                reduce(&cpu, op, 1.0).unwrap_err(),
                LanaError::InvalidParameters
            );
            assert_eq!(
                reduce(&gpu, op, 1.0).unwrap_err(),
                LanaError::InvalidParameters
            );
        }
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), dispatches + 1);
        // Any non-finite input fails on both devices, and the heap is restored.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = random(2 * 300);
            values[300 + 257] = bad;
            let (cpu, gpu) = upload(&[2, 300], &values);
            let live = heap.live_bytes();
            for op in 0..4 {
                assert_eq!(
                    reduce(&cpu, op, -1.0).unwrap_err(),
                    LanaError::InvalidParameters
                );
                assert_eq!(
                    reduce(&gpu, op, -1.0).unwrap_err(),
                    LanaError::InvalidParameters
                );
                assert_eq!(heap.live_bytes(), live);
            }
        }
        // A non-last axis keeps the host path and its exact result.
        let values = random(12);
        let (cpu, gpu) = upload(&[3, 4], &values);
        let expected = reduce(&cpu, 0, 0.0).unwrap();
        let actual = reduce(&gpu, 0, 0.0).unwrap();
        for i in 0..4 {
            assert_eq!(
                tensor_get_real(&expected, i).to_bits(),
                tensor_get_real(&actual, i).to_bits()
            );
        }
    }
    #[test]
    fn resident_softmax_last_axis_within_bound() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let mut seed = 0x6c07_8965_u32;
        let mut random = |n: usize, scale: f32| {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed as f32 / u32::MAX as f32 - 0.5) * scale
                })
                .collect::<Vec<_>>()
        };
        let upload = |shape: &[usize], values: &[f32]| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, TensorDtype::F32).unwrap();
            for (i, v) in values.iter().enumerate() {
                tensor_set_real(&mut cpu, i, *v as f64);
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let softmax = |t: &Tensor, axis: f64, logsumexp: bool| {
            settled(
                tensor_softmax_like(&heap, t, Some(&Value::number(axis)), logsumexp).map(
                    |v| match v.kind {
                        ValueKind::Tensor(t) => t,
                        _ => panic!("tensor expected"),
                    },
                ),
            )
        };
        let ftz = |v: f32| {
            if v.is_subnormal() {
                0.0f32.copysign(v)
            } else {
                v
            }
        };
        let u = 2f64.powi(-24);
        let inf = f32::INFINITY;
        let cases: Vec<(Vec<usize>, Vec<f32>)> = vec![
            (vec![4, 2048], random(4 * 2048, 120.0)),
            (vec![5, 1000], random(5000, 8.0)),
            (vec![2, 3, 7], random(42, 30.0)),
            (vec![7], random(7, 2.0)),
            (vec![3, 1], vec![-5.0, 0.0, 1e30]),
            (vec![1, 70_000], random(70_000, 40.0)),
            (vec![0, 5], vec![]),
            // A wide range, -inf entries, ties, and subnormal inputs.
            (
                vec![4, 5],
                [
                    [100.0, -100.0, 50.0, 88.0, -1e4],
                    [-inf, 0.0, 1.0, -inf, 1.0],
                    [3.0, 3.0, 3.0, 3.0, 3.0],
                    [1e-40, -1e-40, 0.0, 2e-38, -0.0],
                ]
                .concat(),
            ),
        ];
        let mut worst = 0.0f64;
        for (shape, values) in &cases {
            let (cpu, gpu) = upload(shape, values);
            let k = shape[shape.len() - 1];
            let expected = softmax(&cpu, -1.0, false).unwrap();
            metal::probe::READS.with(|v| v.set(0));
            let dispatches = metal::probe::DISPATCHES.with(|v| v.get());
            let actual = softmax(&gpu, -1.0, false).unwrap();
            assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
            assert_eq!(
                metal::probe::DISPATCHES.with(|v| v.get()),
                dispatches + usize::from(!values.is_empty())
            );
            assert!(matches!(
                &*actual.data,
                crate::value::TensorStorage::Device(_)
            ));
            assert_eq!(actual.shape, expected.shape);
            for (row, fiber) in values.chunks(k.max(1)).enumerate() {
                // The host works in f64 and rounds each output once.
                let m = fiber
                    .iter()
                    .fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
                let total: f64 = fiber.iter().map(|&v| (v as f64 - m).exp()).sum();
                // Metal: flushed inputs, x - m rounded in f32 (relative exp error |d| u), exp within 2 ulp (4u).
                let x = fiber.iter().map(|&v| ftz(v) as f64).collect::<Vec<_>>();
                let mf = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let tf: f64 = x.iter().map(|&v| (v - mf).exp()).sum();
                let error = |d: f64| {
                    if d.is_finite() {
                        (d.abs() + 4.0) * u
                    } else {
                        0.0
                    }
                };
                let spread = x
                    .iter()
                    .map(|&v| (v - mf).exp() / tf * error(v - mf))
                    .sum::<f64>()
                    + (k + 1) as f64 * u;
                for (j, &v) in fiber.iter().enumerate() {
                    let i = row * k + j;
                    let host = tensor_get_real(&expected, i);
                    assert_eq!(host, ((v as f64 - m).exp() / total) as f32 as f64);
                    let p = (x[j] - mf).exp() / tf;
                    let y = tensor_get_real(&actual, i);
                    // A result near the smallest normal may round below it and flush.
                    let tiny = 2.0 * f32::MIN_POSITIVE as f64;
                    let bound = p * (error(x[j] - mf) + spread + 2.0 * u) + tiny;
                    if p >= tiny {
                        worst = worst.max((y - p).abs() / bound);
                    }
                    assert!(
                        (y - p).abs() <= bound,
                        "{shape:?} [{i}] x {v}: {y:e} vs {p:e}, bound {bound:e}"
                    );
                }
            }
        }
        println!("softmax: worst error {worst:.2e} of the bound on normal results");
        // One-element rows are exactly 1.
        let (_, gpu) = upload(&[3, 1], &[-5.0, 0.0, 1e30]);
        let ones = softmax(&gpu, -1.0, false).unwrap();
        assert!((0..3).all(|i| tensor_get_real(&ones, i) == 1.0));
        // NaN, +inf and an all -inf row fail on both devices; the heap is restored.
        let live = heap.live_bytes();
        for bad in [f32::NAN, inf, -inf] {
            let mut values = random(600, 4.0);
            if bad == -inf {
                values[300..].fill(-inf);
            } else {
                values[300 + 257] = bad;
            }
            let (cpu, gpu) = upload(&[2, 300], &values);
            let live = heap.live_bytes();
            assert_eq!(
                softmax(&cpu, -1.0, false).unwrap_err(),
                LanaError::InvalidParameters
            );
            assert_eq!(
                softmax(&gpu, -1.0, false).unwrap_err(),
                LanaError::InvalidParameters
            );
            assert_eq!(heap.live_bytes(), live);
        }
        assert_eq!(heap.live_bytes(), live);
        // An empty axis fails on both devices before any dispatch.
        let (cpu, gpu) = upload(&[3, 0], &[]);
        let dispatches = metal::probe::DISPATCHES.with(|v| v.get());
        assert_eq!(
            softmax(&cpu, -1.0, false).unwrap_err(),
            LanaError::InvalidParameters
        );
        assert_eq!(
            softmax(&gpu, -1.0, false).unwrap_err(),
            LanaError::InvalidParameters
        );
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), dispatches);
        // A non-last axis and logsumexp keep the exact host path.
        let values = random(12, 6.0);
        let (cpu, gpu) = upload(&[3, 4], &values);
        for (axis, logsumexp) in [(0.0, false), (-1.0, true)] {
            let expected = softmax(&cpu, axis, logsumexp).unwrap();
            let actual = softmax(&gpu, axis, logsumexp).unwrap();
            for i in 0..tensor_element_count(&expected) {
                assert_eq!(
                    tensor_get_real(&expected, i).to_bits(),
                    tensor_get_real(&actual, i).to_bits()
                );
            }
        }
    }
    #[test]
    fn resident_gptq_matmul_stays_resident_and_matches_host() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let make = |shape: &[usize], dtype: TensorDtype, values: &dyn Fn(usize) -> f64| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..tensor_element_count(&cpu) {
                tensor_set_real(&mut cpu, i, values(i));
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let (tokens, n, m) = (2, 256, 3);
        // Small integers and powers of two keep every product and sum exact in f32.
        let (x_cpu, x_gpu) = make(&[tokens, n], TensorDtype::F32, &|i| (i % 5) as f64 - 2.0);
        let (q_cpu, q_gpu) = make(&[n / 8, m], TensorDtype::U32, &|i| {
            (i as u64 * 2_654_435_761 % (1 << 32)) as f64
        });
        let (s_cpu, s_gpu) = make(&[n / 128, m], TensorDtype::F16, &|i| [0.5, 1.0, 2.0][i % 3]);
        metal::probe::READS.with(|v| v.set(0));
        metal::probe::DISPATCHES.with(|v| v.set(0));
        let gpu = tensor_gptq_matmul(&heap, &x_gpu, &q_gpu, &s_gpu, None).unwrap();
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 1);
        assert!(matches!(&*gpu.data, crate::value::TensorStorage::Device(_)));
        let cpu = tensor_gptq_matmul(&heap, &x_cpu, &q_cpu, &s_cpu, None).unwrap();
        assert_eq!(gpu.shape, [tokens, m]);
        for i in 0..tokens * m {
            assert_eq!(
                tensor_get_real(&gpu, i),
                tensor_get_real(&cpu, i),
                "output {i}"
            );
        }
    }

    #[test]
    fn gptq_expert_list_equals_stacked_form() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let make =
            |shape: &[usize], dtype: TensorDtype, values: &dyn Fn(usize) -> f64, metal: bool| {
                let mut t = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
                for i in 0..tensor_element_count(&t) {
                    tensor_set_real(&mut t, i, values(i));
                }
                if metal {
                    t.device = TensorDevice::Metal;
                    t.device_grants = vec![test_grant()];
                    promote_device(&heap, &mut t).unwrap();
                }
                t
            };
        let word = |i: usize| (i as u64 * 2_654_435_761 % (1 << 32)) as f64;
        // Inexact inputs and scales, so equal results mean the same arithmetic, not exact sums.
        let input = |i: usize| ((i * 37) % 101) as f64 * 0.013 - 0.6;
        let scale = |i: usize| 0.001 + ((i * 13) % 29) as f64 * 0.0007;
        // m = 8 takes resident_gptq4 and m = 5 resident_gptq; x [T, n] and the per-slot [T, k, n].
        for (m, per_slot) in [(8, false), (5, false), (8, true)] {
            let (tokens, n, experts, k) = (3, 256, 4, 2);
            let (qn, sn) = (n / 8 * m, n / 128 * m);
            for metal in [false, true] {
                let x_shape = if per_slot {
                    vec![tokens, k, n]
                } else {
                    vec![tokens, n]
                };
                let x = make(&x_shape, TensorDtype::F32, &input, metal);
                let q = make(&[experts, n / 8, m], TensorDtype::U32, &word, metal);
                let sc = make(&[experts, n / 128, m], TensorDtype::F16, &scale, metal);
                let qs: Vec<Tensor> = (0..experts)
                    .map(|e| make(&[n / 8, m], TensorDtype::U32, &|i| word(e * qn + i), metal))
                    .collect();
                let ss: Vec<Tensor> = (0..experts)
                    .map(|e| {
                        make(
                            &[n / 128, m],
                            TensorDtype::F16,
                            &|i| scale(e * sn + i),
                            metal,
                        )
                    })
                    .collect();
                let picks = [3.0, 0.0, 3.0, 3.0, -0.0, 1.0];
                let slots = make(&[tokens, k], TensorDtype::F32, &|i| picks[i], metal);
                let stacked =
                    settled(tensor_gptq_matmul(&heap, &x, &q, &sc, Some(&slots))).unwrap();
                let (qr, sr): (Vec<&Tensor>, Vec<&Tensor>) =
                    (qs.iter().collect(), ss.iter().collect());
                metal::probe::READS.with(|v| v.set(0));
                metal::probe::DISPATCHES.with(|v| v.set(0));
                let listed = tensor_gptq_matmul_experts(&heap, &x, &qr, &sr, &slots).unwrap();
                if metal {
                    // One kernel, no host reads: the list form stays on the device.
                    assert!(matches!(
                        &*listed.data,
                        crate::value::TensorStorage::Device(_)
                    ));
                    assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 1);
                    assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
                }
                let listed = settled(Ok(listed)).unwrap();
                assert_eq!(listed.shape, stacked.shape);
                assert_eq!(listed.device, stacked.device);
                for i in 0..tokens * k * m {
                    assert_eq!(
                        (tensor_get_real(&listed, i) as f32).to_bits(),
                        (tensor_get_real(&stacked, i) as f32).to_bits(),
                        "m {m} per_slot {per_slot} metal {metal} output {i}"
                    );
                }
                // D047: queued work keeps listed experts the program has already dropped.
                if metal {
                    let queued = {
                        // Fresh uploads, so this block holds the only references.
                        let qs: Vec<Tensor> = (0..experts)
                            .map(|e| {
                                make(&[n / 8, m], TensorDtype::U32, &|i| word(e * qn + i), true)
                            })
                            .collect();
                        let ss: Vec<Tensor> = (0..experts)
                            .map(|e| {
                                make(
                                    &[n / 128, m],
                                    TensorDtype::F16,
                                    &|i| scale(e * sn + i),
                                    true,
                                )
                            })
                            .collect();
                        let (qr, sr): (Vec<&Tensor>, Vec<&Tensor>) =
                            (qs.iter().collect(), ss.iter().collect());
                        tensor_gptq_matmul_experts(&heap, &x, &qr, &sr, &slots).unwrap()
                    };
                    // Fill fresh device memory of the same sizes before the work runs, so a
                    // freed expert buffer would likely be reused and overwritten.
                    let junk: Vec<Tensor> = (0..64)
                        .flat_map(|_| {
                            [
                                make(&[n / 8, m], TensorDtype::U32, &|_| 0.0, true),
                                make(&[n / 128, m], TensorDtype::F16, &|_| 0.0, true),
                            ]
                        })
                        .collect();
                    let queued = settled(Ok(queued)).unwrap();
                    drop(junk);
                    for i in 0..tokens * k * m {
                        assert_eq!(
                            (tensor_get_real(&queued, i) as f32).to_bits(),
                            (tensor_get_real(&stacked, i) as f32).to_bits(),
                            "dropped experts, m {m} per_slot {per_slot} output {i}"
                        );
                    }
                }
                // Errors match the stacked form's rules on both devices.
                let bad = make(
                    &[tokens, k],
                    TensorDtype::F32,
                    &|i| [0.0, 4.0, 0.5, 0.0, 0.0, 0.0][i],
                    metal,
                );
                assert_eq!(
                    settled(tensor_gptq_matmul_experts(&heap, &x, &qr, &sr, &bad)).err(),
                    Some(LanaError::Key)
                );
                assert_eq!(
                    settled(tensor_gptq_matmul_experts(&heap, &x, &qr, &sr[..3], &slots)).err(),
                    Some(LanaError::InvalidParameters)
                );
                let odd = make(&[n / 8, m + 1], TensorDtype::U32, &word, metal);
                let mixed = [qr[0], qr[1], &odd, qr[3]];
                assert_eq!(
                    settled(tensor_gptq_matmul_experts(&heap, &x, &mixed, &sr, &slots)).err(),
                    Some(LanaError::InvalidParameters)
                );
                let wrong = [sr[0], sr[1], sr[2], &x];
                assert_eq!(
                    settled(tensor_gptq_matmul_experts(&heap, &x, &qr, &wrong, &slots)).err(),
                    Some(LanaError::Type)
                );
            }
        }
    }

    #[test]
    fn resident_affine_matches_host_and_reference() {
        // D052: MLX layout, w = scale * q + bias. Small integers and powers of two keep every
        // product and sum exact in f32, so Metal must equal the host bit for bit.
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let make = |shape: &[usize], dtype: TensorDtype, values: &dyn Fn(usize) -> f64| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..tensor_element_count(&cpu) {
                tensor_set_real(&mut cpu, i, values(i));
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let (tokens, n, m, experts, k) = (3, 256, 11, 4, 2);
        let word = |i: usize| (i as u64 * 2_654_435_761 % (1 << 32)) as f64;
        let scale = |i: usize| [0.5, 1.0, 2.0, -0.25][i % 4];
        let bias = |i: usize| [-1.0, 0.0, 4.0][i % 3];
        let (x_cpu, x_gpu) = make(&[tokens, n], TensorDtype::F32, &|i| (i % 5) as f64 - 2.0);
        let (w_cpu, w_gpu) = make(&[experts, m, n / 8], TensorDtype::U32, &word);
        let (s_cpu, s_gpu) = make(&[experts, m, n / 64], TensorDtype::Bf16, &scale);
        let (b_cpu, b_gpu) = make(&[experts, m, n / 64], TensorDtype::Bf16, &bias);
        // The reference reads expert e's raw values directly.
        let reference = |e: usize, t: usize, x_row: &dyn Fn(usize) -> f64, o: usize| {
            (0..n)
                .map(|i| {
                    let q = (word((e * m + o) * (n / 8) + i / 8) as u64 >> (4 * (i % 8))) & 15;
                    let g = (e * m + o) * (n / 64) + i / 64;
                    let _ = t;
                    x_row(i) * (scale(g) * q as f64 + bias(g))
                })
                .sum::<f64>()
        };
        // Dense form: expert 0 as its own [m, n/8] tensor.
        let (w0_cpu, w0_gpu) = make(&[m, n / 8], TensorDtype::U32, &word);
        let (s0_cpu, s0_gpu) = make(&[m, n / 64], TensorDtype::Bf16, &scale);
        let (b0_cpu, b0_gpu) = make(&[m, n / 64], TensorDtype::Bf16, &bias);
        metal::probe::READS.with(|v| v.set(0));
        metal::probe::DISPATCHES.with(|v| v.set(0));
        let gpu = tensor_affine_matmul(&heap, &x_gpu, &w0_gpu, &s0_gpu, &b0_gpu, None).unwrap();
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 1);
        assert!(matches!(&*gpu.data, crate::value::TensorStorage::Device(_)));
        let cpu = tensor_affine_matmul(&heap, &x_cpu, &w0_cpu, &s0_cpu, &b0_cpu, None).unwrap();
        assert_eq!(gpu.shape, [tokens, m]);
        for t in 0..tokens {
            for o in 0..m {
                let want = reference(0, t, &|i| ((t * n + i) % 5) as f64 - 2.0, o);
                assert_eq!(tensor_get_real(&cpu, t * m + o), want, "host {t},{o}");
                assert_eq!(tensor_get_real(&gpu, t * m + o), want, "metal {t},{o}");
            }
        }
        // Row independence: one row alone equals that row of the three-row call.
        let (x1_cpu, x1_gpu) = make(&[1, n], TensorDtype::F32, &|i| ((n + i) % 5) as f64 - 2.0);
        let one = tensor_affine_matmul(&heap, &x1_gpu, &w0_gpu, &s0_gpu, &b0_gpu, None).unwrap();
        for o in 0..m {
            assert_eq!(
                tensor_get_real(&one, o),
                tensor_get_real(&gpu, m + o),
                "row {o}"
            );
        }
        let _ = x1_cpu;
        // Stacked slots, the per-expert array form, and per-slot inputs.
        let slots = |values: &[f64]| make(&[tokens, k], TensorDtype::F32, &|i| values[i]);
        let (slot_cpu, slot_gpu) = slots(&[3.0, 0.0, 3.0, 3.0, -0.0, 1.0]);
        let gpu =
            tensor_affine_matmul(&heap, &x_gpu, &w_gpu, &s_gpu, &b_gpu, Some(&slot_gpu)).unwrap();
        let cpu =
            tensor_affine_matmul(&heap, &x_cpu, &w_cpu, &s_cpu, &b_cpu, Some(&slot_cpu)).unwrap();
        let chosen = [3, 0, 3, 3, 0, 1];
        for row in 0..tokens * k {
            let t = row / k;
            for o in 0..m {
                let want = reference(chosen[row], t, &|i| ((t * n + i) % 5) as f64 - 2.0, o);
                assert_eq!(
                    tensor_get_real(&cpu, row * m + o),
                    want,
                    "host slot {row},{o}"
                );
                assert_eq!(
                    tensor_get_real(&gpu, row * m + o),
                    want,
                    "metal slot {row},{o}"
                );
            }
        }
        let per_expert = |e: usize, words: bool| {
            let base = e * m;
            if words {
                make(&[m, n / 8], TensorDtype::U32, &|i| word(base * (n / 8) + i))
            } else {
                make(&[m, n / 64], TensorDtype::Bf16, &|i| {
                    scale(base * (n / 64) + i)
                })
            }
        };
        let ws: Vec<_> = (0..experts).map(|e| per_expert(e, true)).collect();
        let ss: Vec<_> = (0..experts).map(|e| per_expert(e, false)).collect();
        let bs: Vec<_> = (0..experts)
            .map(|e| {
                make(&[m, n / 64], TensorDtype::Bf16, &|i| {
                    bias(e * m * (n / 64) + i)
                })
            })
            .collect();
        for metal in [false, true] {
            fn pick(v: &[(Tensor, Tensor)], metal: bool) -> Vec<&Tensor> {
                v.iter().map(|(c, g)| if metal { g } else { c }).collect()
            }
            let (x, slot, stacked) = if metal {
                (&x_gpu, &slot_gpu, &gpu)
            } else {
                (&x_cpu, &slot_cpu, &cpu)
            };
            let listed = tensor_affine_matmul_experts(
                &heap,
                x,
                &pick(&ws, metal),
                &pick(&ss, metal),
                &pick(&bs, metal),
                slot,
            )
            .unwrap();
            for i in 0..tokens * k * m {
                assert_eq!(
                    tensor_get_real(&listed, i),
                    tensor_get_real(stacked, i),
                    "list {metal} {i}"
                );
            }
        }
        let (x3_cpu, x3_gpu) = make(&[tokens, k, n], TensorDtype::F32, &|i| (i % 7) as f64 - 3.0);
        let gpu =
            tensor_affine_matmul(&heap, &x3_gpu, &w_gpu, &s_gpu, &b_gpu, Some(&slot_gpu)).unwrap();
        let cpu =
            tensor_affine_matmul(&heap, &x3_cpu, &w_cpu, &s_cpu, &b_cpu, Some(&slot_cpu)).unwrap();
        for row in 0..tokens * k {
            for o in 0..m {
                let want = reference(chosen[row], 0, &|i| ((row * n + i) % 7) as f64 - 3.0, o);
                assert_eq!(
                    tensor_get_real(&cpu, row * m + o),
                    want,
                    "host per-slot {row},{o}"
                );
                assert_eq!(
                    tensor_get_real(&gpu, row * m + o),
                    want,
                    "metal per-slot {row},{o}"
                );
            }
        }
        // Bad slots fail the same way on both devices.
        for bad in [
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        ] {
            let (slot_cpu, slot_gpu) = slots(&bad);
            let expected =
                tensor_affine_matmul(&heap, &x_cpu, &w_cpu, &s_cpu, &b_cpu, Some(&slot_cpu));
            let actual = settled(tensor_affine_matmul(
                &heap,
                &x_gpu,
                &w_gpu,
                &s_gpu,
                &b_gpu,
                Some(&slot_gpu),
            ));
            assert!(expected.is_err(), "{bad:?}");
            assert_eq!(actual.err(), expected.err(), "{bad:?}");
        }
        // Contract errors: f16 scales are GPTQ's, biases must match scales, n must split into 64s.
        let (f16_cpu, _) = make(&[m, n / 64], TensorDtype::F16, &scale);
        assert_eq!(
            tensor_affine_matmul(&heap, &x_cpu, &w0_cpu, &f16_cpu, &b0_cpu, None).err(),
            Some(LanaError::Type)
        );
        let (short_cpu, _) = make(&[m, n / 128], TensorDtype::Bf16, &bias);
        assert_eq!(
            tensor_affine_matmul(&heap, &x_cpu, &w0_cpu, &s0_cpu, &short_cpu, None).err(),
            Some(LanaError::InvalidParameters)
        );
        assert_eq!(
            tensor_affine_matmul(&heap, &x_cpu, &w0_cpu, &short_cpu, &short_cpu, None).err(),
            Some(LanaError::InvalidParameters)
        );
    }

    #[test]
    fn resident_gptq_expert_slots_match_host() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let make = |shape: &[usize], dtype: TensorDtype, values: &dyn Fn(usize) -> f64| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..tensor_element_count(&cpu) {
                tensor_set_real(&mut cpu, i, values(i));
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let (tokens, n, m, experts, k) = (3, 256, 5, 4, 2);
        // Exact inputs, as in the dense test, so the GPU must equal the host bit for bit.
        let (x_cpu, x_gpu) = make(&[tokens, n], TensorDtype::F32, &|i| (i % 7) as f64 - 3.0);
        let (q_cpu, q_gpu) = make(&[experts, n / 8, m], TensorDtype::U32, &|i| {
            (i as u64 * 2_654_435_761 % (1 << 32)) as f64
        });
        let (s_cpu, s_gpu) = make(&[experts, n / 128, m], TensorDtype::F16, &|i| {
            [0.25, 1.0, 4.0][i % 3]
        });
        let slots = |values: &[f32]| {
            let bytes = values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>();
            let mut cpu = tensor_new_dtype(&heap, 2, &[tokens, k], TensorDtype::F32).unwrap();
            Arc::get_mut(&mut cpu.data).unwrap().copy_from_slice(&bytes);
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        // Repeated, unused (expert 2) and negative-zero slots.
        let (slot_cpu, slot_gpu) = slots(&[3.0, 0.0, 3.0, 3.0, -0.0, 1.0]);
        metal::probe::READS.with(|v| v.set(0));
        metal::probe::DISPATCHES.with(|v| v.set(0));
        let gpu = tensor_gptq_matmul(&heap, &x_gpu, &q_gpu, &s_gpu, Some(&slot_gpu)).unwrap();
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 1);
        assert!(matches!(&*gpu.data, crate::value::TensorStorage::Device(_)));
        let cpu = tensor_gptq_matmul(&heap, &x_cpu, &q_cpu, &s_cpu, Some(&slot_cpu)).unwrap();
        assert_eq!(gpu.shape, [tokens, k, m]);
        for i in 0..tokens * k * m {
            assert_eq!(
                tensor_get_real(&gpu, i),
                tensor_get_real(&cpu, i),
                "output {i}"
            );
        }
        let subnormal = f32::from_bits(1);
        for bad in [
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0],
            [f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0],
            [f32::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0],
            [subnormal, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 9.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5, 9.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 16_777_217.0],
        ] {
            let (slot_cpu, slot_gpu) = slots(&bad);
            let expected = tensor_gptq_matmul(&heap, &x_cpu, &q_cpu, &s_cpu, Some(&slot_cpu));
            let actual = settled(tensor_gptq_matmul(
                &heap,
                &x_gpu,
                &q_gpu,
                &s_gpu,
                Some(&slot_gpu),
            ));
            assert!(expected.is_err(), "{bad:?}");
            assert_eq!(actual.err(), expected.err(), "{bad:?}");
        }
        // D043 per-slot input [tokens, k, n]: bit-identical, and the same slot errors.
        let (x3_cpu, x3_gpu) = make(&[tokens, k, n], TensorDtype::F32, &|i| (i % 5) as f64 - 2.0);
        let gpu = tensor_gptq_matmul(&heap, &x3_gpu, &q_gpu, &s_gpu, Some(&slot_gpu)).unwrap();
        let cpu = tensor_gptq_matmul(&heap, &x3_cpu, &q_cpu, &s_cpu, Some(&slot_cpu)).unwrap();
        assert!(matches!(&*gpu.data, crate::value::TensorStorage::Device(_)));
        for i in 0..tokens * k * m {
            assert_eq!(
                tensor_get_real(&gpu, i),
                tensor_get_real(&cpu, i),
                "per-slot output {i}"
            );
        }
        for (bad, error) in [
            ([0.0, 0.0, 9.0, 0.5, 0.0, 0.0], LanaError::Key),
            ([0.0, 0.0, 0.5, 9.0, 0.0, 0.0], LanaError::InvalidParameters),
        ] {
            let (slot_cpu, slot_gpu) = slots(&bad);
            for (x, s) in [(&x3_cpu, &slot_cpu), (&x3_gpu, &slot_gpu)] {
                let (q, sc) = if x.device == TensorDevice::Metal {
                    (&q_gpu, &s_gpu)
                } else {
                    (&q_cpu, &s_cpu)
                };
                assert_eq!(
                    settled(tensor_gptq_matmul(&heap, x, q, sc, Some(s))).err(),
                    Some(error),
                    "{bad:?}"
                );
            }
        }
    }

    #[test]
    fn resident_f16_weight_matmul_stays_resident_and_matches_host() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let make = |shape: &[usize], dtype: TensorDtype, values: &dyn Fn(usize) -> f64| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..tensor_element_count(&cpu) {
                tensor_set_real(&mut cpu, i, values(i));
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let transpose = |t: &Tensor| match tensor_transpose(&heap, t).unwrap().kind {
            ValueKind::Tensor(t) => t,
            _ => panic!("tensor expected"),
        };
        // 300 outputs span two partial thread groups; small integers and halves keep sums exact.
        let (tokens, k, n) = (2, 96, 300);
        let (x_cpu, x_gpu) = make(&[tokens, k], TensorDtype::F32, &|i| (i % 9) as f64 - 4.0);
        let (w_cpu, w_gpu) = make(&[n, k], TensorDtype::F16, &|i| {
            ((i * 7) % 13) as f64 * 0.5 - 3.0
        });
        let (wt_cpu, wt_gpu) = (transpose(&w_cpu), transpose(&w_gpu));
        metal::probe::READS.with(|v| v.set(0));
        metal::probe::DISPATCHES.with(|v| v.set(0));
        metal::probe::UPLOAD_BYTES.with(|v| v.set(0));
        let gpu = tensor_matmul(&heap, &x_gpu, &wt_gpu, TensorDtype::F32).unwrap();
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 1);
        assert_eq!(metal::probe::UPLOAD_BYTES.with(|v| v.get()), 0);
        assert!(matches!(&*gpu.data, crate::value::TensorStorage::Device(_)));
        let cpu = tensor_matmul(&heap, &x_cpu, &wt_cpu, TensorDtype::F32).unwrap();
        assert_eq!(gpu.shape, [tokens, n]);
        for i in 0..tokens * n {
            assert_eq!(
                tensor_get_real(&gpu, i),
                tensor_get_real(&cpu, i),
                "output {i}"
            );
        }
        let (short, short_gpu) = make(&[tokens, k - 1], TensorDtype::F32, &|_| 1.0);
        assert_eq!(
            tensor_matmul(&heap, &short_gpu, &wt_gpu, TensorDtype::F32).err(),
            tensor_matmul(&heap, &short, &wt_cpu, TensorDtype::F32).err()
        );
    }

    #[test]
    fn resident_f32_to_f16_cast_matches_host_bits() {
        let heap = crate::heap::Heap::new(256 * 1024 * 1024);
        // Every f16 value, the f32 midpoints between neighbours and one f32 ulp either side
        // (the ties-to-even cases), specials, and pseudo-random f32 bit patterns.
        let mut inputs: Vec<f32> = Vec::new();
        for h in 0u16..=0xFFFF {
            let value = f16_bits_to_f64(h) as f32;
            if value.is_finite() {
                inputs.push(value);
                let next = f16_bits_to_f64(h.wrapping_add(1)) as f32;
                if next.is_finite() && (h & 0x7FFF) != 0x7BFF {
                    let mid = ((value as f64 + next as f64) / 2.0) as f32;
                    inputs.extend([
                        mid,
                        f32::from_bits(mid.to_bits() + 1),
                        f32::from_bits(mid.to_bits() - 1),
                    ]);
                }
            }
        }
        inputs.extend([
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            65519.0,
            65520.0,
            -65520.0,
            1e-40,
            -1e-40,
            f32::MAX,
        ]);
        let mut seed = 0x9E37_79B9_u32;
        for _ in 0..1_000_000 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            inputs.push(f32::from_bits(seed));
        }
        let bytes = inputs
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>();
        let mut cpu = tensor_new_dtype(&heap, 1, &[inputs.len()], TensorDtype::F32).unwrap();
        Arc::get_mut(&mut cpu.data).unwrap().copy_from_slice(&bytes);
        let mut gpu = cpu.try_clone(&heap).unwrap();
        gpu.device = TensorDevice::Metal;
        gpu.device_grants = vec![test_grant()];
        promote_device(&heap, &mut gpu).unwrap();
        metal::probe::DISPATCHES.with(|v| v.set(0));
        let resident = tensor_cast(&heap, &gpu, TensorDtype::F16).unwrap();
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 1);
        assert_eq!(resident.dtype, TensorDtype::F16);
        let host = tensor_cast(&heap, &cpu, TensorDtype::F16).unwrap();
        let half = |t: &Tensor, i: usize| u16::from_ne_bytes([t.data[2 * i], t.data[2 * i + 1]]);
        let mut mismatches = 0;
        for (i, value) in inputs.iter().enumerate() {
            let (g, h) = (half(&resident, i), half(&host, i));
            // The host rewrites NaN payloads; Metal flushes f32 subnormal inputs (both give signed zero here).
            let both_nan = (g & 0x7C00) == 0x7C00
                && (g & 0x3FF) != 0
                && (h & 0x7C00) == 0x7C00
                && (h & 0x3FF) != 0;
            if g != h && !both_nan {
                mismatches += 1;
                assert!(
                    mismatches < 5,
                    "input {value:e} ({:#010x}): gpu {g:#06x} host {h:#06x}",
                    value.to_bits()
                );
            }
        }
        assert_eq!(mismatches, 0);
    }

    #[test]
    fn resident_concat_matches_host() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let make = |shape: &[usize], dtype: TensorDtype, salt: usize| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..tensor_element_count(&cpu) {
                tensor_set_real(&mut cpu, i, ((i * 7 + salt) % 23) as f64 - 11.0);
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let same = |x: &Tensor, y: &Tensor| {
            assert_eq!(x.shape, y.shape);
            for i in 0..tensor_element_count(x) {
                assert_eq!(
                    tensor_get_real(x, logical_index(x, i)),
                    tensor_get_real(y, logical_index(y, i)),
                    "element {i}"
                );
            }
        };
        for dtype in [TensorDtype::F32, TensorDtype::F16] {
            for (a_shape, b_shape, axis) in [
                (vec![3, 4, 5], vec![2, 4, 5], 0.0),
                (vec![3, 4, 5], vec![3, 1, 5], 1.0),
                (vec![3, 4, 5], vec![3, 4, 7], -1.0),
                (vec![0, 4], vec![2, 4], 0.0),
                (vec![1, 300], vec![1, 0], 1.0),
            ] {
                let (a_cpu, a_gpu) = make(&a_shape, dtype, 1);
                let (b_cpu, b_gpu) = make(&b_shape, dtype, 5);
                let axis = Value::number(axis);
                metal::probe::READS.with(|v| v.set(0));
                let gpu = tensor_concat(&heap, &a_gpu, &b_gpu, &axis).unwrap();
                assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
                assert_eq!(gpu.dtype, dtype);
                same(&gpu, &tensor_concat(&heap, &a_cpu, &b_cpu, &axis).unwrap());
            }
        }
        // A transposed view takes the host path and still joins logical elements.
        let (a_cpu, a_gpu) = make(&[4, 3], TensorDtype::F32, 2);
        let (b_cpu, b_gpu) = make(&[3, 2], TensorDtype::F32, 3);
        let at_gpu = match tensor_transpose(&heap, &a_gpu).unwrap().kind {
            ValueKind::Tensor(t) => t,
            _ => panic!("tensor"),
        };
        let at_cpu = match tensor_transpose(&heap, &a_cpu).unwrap().kind {
            ValueKind::Tensor(t) => t,
            _ => panic!("tensor"),
        };
        let axis = Value::number(1.0);
        let gpu = tensor_concat(&heap, &at_gpu, &b_gpu, &axis).unwrap();
        assert_eq!(gpu.device, TensorDevice::Metal);
        same(&gpu, &tensor_concat(&heap, &at_cpu, &b_cpu, &axis).unwrap());
        // Errors match the host.
        let (c_cpu, c_gpu) = make(&[3, 2], TensorDtype::F16, 0);
        for (axis, other_cpu, other_gpu) in [
            (2.0, &b_cpu, &b_gpu),
            (-3.0, &b_cpu, &b_gpu),
            (0.5, &b_cpu, &b_gpu),
            (0.0, &a_cpu, &a_gpu),
            (1.0, &c_cpu, &c_gpu),
        ] {
            let axis = Value::number(axis);
            let expected = tensor_concat(&heap, &b_cpu, other_cpu, &axis).err();
            assert!(expected.is_some(), "{axis:?}");
            assert_eq!(
                tensor_concat(&heap, &b_gpu, other_gpu, &axis).err(),
                expected
            );
        }
        assert_eq!(
            tensor_concat(&heap, &b_cpu, &b_gpu, &Value::number(0.)).err(),
            Some(LanaError::InvalidParameters)
        );
    }

    #[test]
    fn resident_rope_uploads_only_its_table() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let upload = |shape: &[usize], values: &dyn Fn(usize) -> f64| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, TensorDtype::F32).unwrap();
            for i in 0..tensor_element_count(&cpu) {
                tensor_set_real(&mut cpu, i, values(i));
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let (x_cpu, x_gpu) = upload(&[3, 4, 8], &|i| (i % 11) as f64 - 5.0);
        let (p_cpu, p_gpu) = upload(&[3], &|i| [0.0, 5.0, 40959.0][i]);
        let base = Value::number(1e6);
        for counter in [
            &metal::probe::DISPATCHES,
            &metal::probe::READS,
            &metal::probe::UPLOAD_BYTES,
        ] {
            counter.with(|v| v.set(0));
        }
        let gpu = tensor_rope(&heap, &x_gpu, &p_gpu, &base).unwrap();
        // Building the table reads the 3 positions back (D045: uploads keep no CPU copy);
        // only the (cos, sin) table is uploaded: 3 tokens x 4 pairs x 8 bytes.
        assert_eq!(metal::probe::READS.with(|v| v.get()), 3);
        assert_eq!(metal::probe::UPLOAD_BYTES.with(|v| v.get()), 96);
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 1);
        assert!(matches!(&*gpu.data, crate::value::TensorStorage::Device(_)));
        let cpu = tensor_rope(&heap, &x_cpu, &p_cpu, &base).unwrap();
        for i in 0..tensor_element_count(&cpu) {
            let (g, c) = (tensor_get_real(&gpu, i), tensor_get_real(&cpu, i));
            assert!(
                (g - c).abs() <= 1e-5 * (1.0 + c.abs()),
                "element {i}: {g} vs {c}"
            );
        }
    }

    #[test]
    fn device_allocations_stop_at_the_recommended_working_set() {
        // D045. Run with --nocapture to see this device's limits.
        let [working_set, largest, in_use] = metal::limits().unwrap();
        println!(
            "metal limits: working set {working_set}, largest buffer {largest}, in use {in_use}"
        );
        assert!(working_set > 0 && largest > 0);
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let fill = |n: usize| {
            let mut t = tensor_new_dtype(&heap, 1, &[n], TensorDtype::F32).unwrap();
            for i in 0..n {
                tensor_set_real(&mut t, i, (i % 5) as f64);
            }
            t.device = TensorDevice::Metal;
            t.device_grants = vec![test_grant()];
            t
        };
        let mut small = fill(1024);
        promote_device(&heap, &mut small).unwrap();
        let mut big = fill(1 << 20);
        let baseline = heap.live_bytes();
        // Leave 1 MiB of room: a 4 MiB upload and a 4 MiB kernel output are both refused.
        metal::probe::ROOM.with(|v| v.set(Some(1 << 20)));
        assert_eq!(promote_device(&heap, &mut big), Err(LanaError::Oom));
        assert!(matches!(&*big.data, crate::value::TensorStorage::Host(_)));
        // A small kernel output still fits.
        assert!(tensor_elementwise_scalar(&heap, &small, 2.0, 2, false).is_ok());
        metal::probe::ROOM.with(|v| v.set(None));
        let mut column = fill(1 << 20);
        promote_device(&heap, &mut column).unwrap();
        metal::probe::ROOM.with(|v| v.set(Some(1 << 20)));
        assert_eq!(
            tensor_elementwise_scalar(&heap, &column, 2.0, 2, false).err(),
            Some(LanaError::Oom)
        );
        metal::probe::ROOM.with(|v| v.set(None));
        drop(column);
        metal::flush();
        assert_eq!(heap.live_bytes(), baseline);
        // Without the override, the same upload succeeds.
        promote_device(&heap, &mut big).unwrap();
    }

    #[test]
    fn upload_keeps_no_cpu_copy() {
        // D045: after promote_device, the device buffer is the only copy of the values.
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let mut t = tensor_new_dtype(&heap, 1, &[1 << 20], TensorDtype::F32).unwrap();
        for i in 0..1 << 20 {
            tensor_set_real(&mut t, i, (i % 9) as f64);
        }
        let before = heap.live_bytes();
        t.device = TensorDevice::Metal;
        t.device_grants = vec![test_grant()];
        promote_device(&heap, &mut t).unwrap();
        // The 4 MiB host buffer's charge was released as the 4 MiB device charge was taken.
        assert_eq!(heap.live_bytes(), before);
        assert!(matches!(&*t.data, crate::value::TensorStorage::Device(_)));
        assert_eq!(tensor_get_real(&t, 12), 3.0);
        // A source that shares the storage keeps it, and its charge, until it is dropped.
        let mut shared = tensor_new_dtype(&heap, 1, &[1 << 20], TensorDtype::F32).unwrap();
        tensor_set_real(&mut shared, 5, 7.0);
        let mut upload = shared.try_clone(&heap).unwrap();
        upload.device = TensorDevice::Metal;
        upload.device_grants = vec![test_grant()];
        let with_source = heap.live_bytes();
        promote_device(&heap, &mut upload).unwrap();
        assert!(heap.live_bytes() >= with_source + (4 << 20));
        assert!(matches!(
            &*shared.data,
            crate::value::TensorStorage::Host(_)
        ));
        assert_eq!(tensor_get_real(&upload, 5), 7.0);
        drop(shared);
        assert!(heap.live_bytes() < with_source);
    }

    #[test]
    fn resident_reductions_over_any_axis_match_host() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let upload = |shape: &[usize], value: &dyn Fn(usize) -> f64| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, TensorDtype::F32).unwrap();
            for i in 0..tensor_element_count(&cpu) {
                tensor_set_real(&mut cpu, i, value(i));
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let result = |v: Value| match v.kind {
            ValueKind::Tensor(t) => t,
            _ => panic!("tensor expected"),
        };
        // [T, 8, n] is the MoE combine; 300 > 256 makes a group stride over its rows.
        for shape in [[3usize, 5, 7], [2, 8, 300], [1, 300, 2]] {
            let (cpu, gpu) = upload(&shape, &|i| ((i * 37) % 101) as f64 / 8.0 - 6.0);
            for axis in 0..3 {
                for op in 0..4 {
                    let axis_value = Value::number(axis as f64 - if op == 1 { 3.0 } else { 0.0 });
                    metal::probe::DISPATCHES.with(|v| v.set(0));
                    metal::probe::READS.with(|v| v.set(0));
                    let g = result(tensor_reduce_axis(&heap, &gpu, op, &axis_value).unwrap());
                    assert_eq!(
                        metal::probe::DISPATCHES.with(|v| v.get()),
                        1,
                        "{shape:?} {axis} {op}"
                    );
                    assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
                    assert!(matches!(&*g.data, crate::value::TensorStorage::Device(_)));
                    let c = result(tensor_reduce_axis(&heap, &cpu, op, &axis_value).unwrap());
                    assert_eq!(g.shape, c.shape);
                    let k = shape[axis] as f64;
                    for i in 0..tensor_element_count(&c) {
                        let (gv, cv) = (tensor_get_real(&g, i), tensor_get_real(&c, i));
                        if op >= 2 {
                            assert_eq!(gv, cv, "{shape:?} axis {axis} op {op} element {i}");
                        } else {
                            // |terms| <= 6.5 each: the frozen sum bound, scaled by 1/k for the mean.
                            let bound =
                                (k + 1.0) * 2f64.powi(-24) * 6.5 * if op == 1 { 1.0 } else { k };
                            assert!(
                                (gv - cv).abs() <= bound,
                                "{shape:?} axis {axis} op {op}: {gv} vs {cv}"
                            );
                        }
                    }
                }
            }
        }
        // Whole-tensor max and min run on Metal and read back one value; equal to the host.
        let (cpu, gpu) = upload(&[3, 300], &|i| ((i * 53) % 997) as f64 / 7.0 - 70.0);
        for op in [2, 3] {
            metal::probe::DISPATCHES.with(|v| v.set(0));
            metal::probe::READS.with(|v| v.set(0));
            let g = tensor_reduce(&heap, &gpu, op).unwrap().as_number();
            assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 1);
            assert_eq!(metal::probe::READS.with(|v| v.get()), 1);
            assert_eq!(g, tensor_reduce(&heap, &cpu, op).unwrap().as_number());
        }
        // A non-finite value in a middle-axis column fails on Metal as on the host.
        let (cpu, gpu) = upload(&[2, 3, 4], &|i| if i == 17 { f64::INFINITY } else { 1.0 });
        for t in [&cpu, &gpu] {
            for op in 0..4 {
                assert_eq!(
                    settled(tensor_reduce_axis(&heap, t, op, &Value::number(1.0))).err(),
                    Some(LanaError::InvalidParameters),
                    "op {op} on {:?}",
                    t.device
                );
                assert_eq!(
                    tensor_reduce(&heap, t, op).err(),
                    Some(LanaError::InvalidParameters),
                    "whole-tensor op {op} on {:?}",
                    t.device
                );
            }
        }
    }

    #[test]
    fn resident_topk_matches_host_bits_including_subnormals() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        // Subnormals, signed zeros, infinities and ties: Metal must not flush or reorder any.
        let row = [
            1e-40,
            -0.0,
            2e-40,
            0.0,
            -1e-40,
            1e-40,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -3.5,
            1e-40,
            2e-40,
            -0.0,
        ];
        let shape = [3, row.len()];
        let mut cpu = tensor_new_dtype(&heap, 2, &shape, TensorDtype::F32).unwrap();
        for i in 0..3 * row.len() {
            // Each row is a different permutation, so some rows put -0 before +0.
            tensor_set_real(&mut cpu, i, row[(i * 5 + i / row.len()) % row.len()]);
        }
        let mut gpu = cpu.try_clone(&heap).unwrap();
        gpu.device = TensorDevice::Metal;
        gpu.device_grants = vec![test_grant()];
        promote_device(&heap, &mut gpu).unwrap();
        let k = Value::number(row.len() as f64);
        metal::probe::DISPATCHES.with(|v| v.set(0));
        metal::probe::READS.with(|v| v.set(0));
        let (gv, gi) = tensor_topk(&heap, &gpu, &k).unwrap();
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 2);
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        assert!(matches!(&*gv.data, crate::value::TensorStorage::Device(_)));
        let (cv, ci) = tensor_topk(&heap, &cpu, &k).unwrap();
        for i in 0..3 * row.len() {
            assert_eq!(
                tensor_get_real(&gv, i).to_bits(),
                tensor_get_real(&cv, i).to_bits(),
                "value {i}"
            );
            assert_eq!(
                tensor_get_real(&gi, i),
                tensor_get_real(&ci, i),
                "index {i}"
            );
        }
        // A NaN anywhere fails on Metal as on the host.
        let mut nan = tensor_new_dtype(&heap, 2, &shape, TensorDtype::F32).unwrap();
        tensor_set_real(&mut nan, 20, f64::NAN);
        let mut nan_gpu = nan.try_clone(&heap).unwrap();
        nan_gpu.device = TensorDevice::Metal;
        nan_gpu.device_grants = vec![test_grant()];
        promote_device(&heap, &mut nan_gpu).unwrap();
        for t in [&nan, &nan_gpu] {
            assert_eq!(
                settled(tensor_topk(&heap, t, &Value::number(1.0))).err(),
                Some(LanaError::InvalidParameters)
            );
        }
    }

    #[test]
    fn attention_incremental_equals_whole_sequence_bit_for_bit() {
        // D042: a query's result depends only on keys up to its position, so one-token decoding
        // over a growing cache reproduces the whole-sequence rows exactly, on each device.
        // The second case is Qwen's layout over five 256-key slices on Metal only: its whole
        // sequence walks the slices in one group per row (partials over 16 MiB), while each
        // one-token step splits them across groups and combines them in a second kernel.
        let heap = crate::heap::Heap::new(256 * 1024 * 1024);
        // The third, Metal only, has twelve query heads per KV head (D051: a full and a
        // zero-padded tile of eight) and f32 keys, and its whole sequence also walks the slices.
        let f16 = TensorDtype::F16;
        for (steps, heads, kv_heads, d, kv_type, picks, devices) in [
            (
                300,
                2,
                1,
                16,
                f16,
                &[0, 1, 255, 256, 299][..],
                &[false, true][..],
            ),
            (
                1100,
                32,
                4,
                128,
                f16,
                &[0, 255, 256, 700, 1099][..],
                &[true][..],
            ),
            (
                2000,
                12,
                1,
                64,
                TensorDtype::F32,
                &[0, 7, 256, 1999][..],
                &[true][..],
            ),
        ] {
            let value =
                |i: usize, salt: usize| ((i * 7919 + salt * 104_729) % 1000) as f64 / 250.0 - 2.0;
            let make = |shape: &[usize], dtype: TensorDtype, salt: usize, gpu: bool| {
                let mut t = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
                for i in 0..tensor_element_count(&t) {
                    tensor_set_real(&mut t, i, value(i, salt));
                }
                if gpu {
                    t.device = TensorDevice::Metal;
                    t.device_grants = vec![test_grant()];
                    promote_device(&heap, &mut t).unwrap();
                }
                t
            };
            let positions = |values: &[usize], gpu: bool| {
                let mut t = make(&[values.len()], TensorDtype::F32, 0, false);
                for (i, &p) in values.iter().enumerate() {
                    tensor_set_real(&mut t, i, p as f64);
                }
                if gpu {
                    t.device = TensorDevice::Metal;
                    t.device_grants = vec![test_grant()];
                    promote_device(&heap, &mut t).unwrap();
                }
                t
            };
            for &gpu in devices {
                let q = make(&[steps, heads, d], TensorDtype::F32, 1, gpu);
                let k = make(&[steps, kv_heads, d], kv_type, 2, gpu);
                let v = make(&[steps, kv_heads, d], kv_type, 3, gpu);
                let all: Vec<usize> = (0..steps).collect();
                metal::probe::READS.with(|r| r.set(0));
                metal::probe::DISPATCHES.with(|r| r.set(0));
                let whole = tensor_attention(&heap, &q, &k, &v, &positions(&all, gpu)).unwrap();
                if gpu {
                    assert_eq!(metal::probe::DISPATCHES.with(|r| r.get()), 1);
                    // Validation reads each position once (D045: uploads keep no CPU copy).
                    assert_eq!(metal::probe::READS.with(|r| r.get()), steps);
                    assert!(matches!(
                        &*whole.data,
                        crate::value::TensorStorage::Device(_)
                    ));
                }
                for &step in picks {
                    // The same rows, as fresh contiguous tensors: one query, and the first step + 1 keys.
                    let row = |source: &Tensor,
                               rows: std::ops::Range<usize>,
                               width: usize,
                               dtype: TensorDtype| {
                        let mut t =
                            tensor_new_dtype(&heap, 3, &[rows.len(), width, d], dtype).unwrap();
                        let start = rows.start * width * d;
                        for i in 0..tensor_element_count(&t) {
                            tensor_set_real(&mut t, i, tensor_get_real(source, start + i));
                        }
                        if gpu {
                            t.device = TensorDevice::Metal;
                            t.device_grants = vec![test_grant()];
                            promote_device(&heap, &mut t).unwrap();
                        }
                        t
                    };
                    let one = tensor_attention(
                        &heap,
                        &row(&q, step..step + 1, heads, TensorDtype::F32),
                        &row(&k, 0..step + 1, kv_heads, kv_type),
                        &row(&v, 0..step + 1, kv_heads, kv_type),
                        &positions(&[step], gpu),
                    )
                    .unwrap();
                    for i in 0..heads * d {
                        let (a, b) = (
                            tensor_get_real(&one, i),
                            tensor_get_real(&whole, step * heads * d + i),
                        );
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "gpu {gpu} keys {steps} step {step} element {i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn attention_blocks_equal_the_joined_form_bit_for_bit() {
        // D049: blocks give the joined form's bits on each device: aligned blocks are read in place
        // through the slice table, others are joined first. One query splits its slices across
        // groups; 300 queries walk them in one group per row (partials over 16 MiB).
        let heap = crate::heap::Heap::new(512 * 1024 * 1024);
        let (keys, heads, kv_heads, d) = (1100, 32, 4, 128);
        let value =
            |i: usize, salt: usize| ((i * 7919 + salt * 104_729) % 1000) as f64 / 250.0 - 2.0;
        let place = |mut t: Tensor, gpu: bool| {
            if gpu {
                t.device = TensorDevice::Metal;
                t.device_grants = vec![test_grant()];
                promote_device(&heap, &mut t).unwrap();
            }
            t
        };
        let make = |shape: &[usize], dtype: TensorDtype, salt: usize, start: usize, gpu: bool| {
            let mut t = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..tensor_element_count(&t) {
                tensor_set_real(&mut t, i, value(start + i, salt));
            }
            place(t, gpu)
        };
        let row = kv_heads * d;
        for gpu in [false, true] {
            let k = make(&[keys, kv_heads, d], TensorDtype::F16, 2, 0, gpu);
            let v = make(&[keys, kv_heads, d], TensorDtype::F16, 3, 0, gpu);
            for sizes in [&[256, 512, 332][..], &[100, 1000][..], &[1024, 76][..]] {
                let block = |salt: usize, at: usize, n: usize| {
                    make(&[n, kv_heads, d], TensorDtype::F16, salt, at * row, gpu)
                };
                let mut at = 0;
                let (mut kb, mut vb) = (Vec::new(), Vec::new());
                for &n in sizes {
                    kb.push(block(2, at, n));
                    vb.push(block(3, at, n));
                    at += n;
                }
                let kr: Vec<&Tensor> = kb.iter().collect();
                let vr: Vec<&Tensor> = vb.iter().collect();
                for tokens in [1, 300] {
                    if !gpu && tokens > 1 {
                        continue; // the f64 host path is slow; one query covers it
                    }
                    let q = make(&[tokens, heads, d], TensorDtype::F32, 1, 0, gpu);
                    let mut p = tensor_new_dtype(&heap, 1, &[tokens], TensorDtype::F32).unwrap();
                    for t in 0..tokens {
                        tensor_set_real(&mut p, t, (keys - tokens + t) as f64);
                    }
                    let p = place(p, gpu);
                    let joined = tensor_attention(&heap, &q, &k, &v, &p).unwrap();
                    let blocks = tensor_attention_blocks(&heap, &q, &kr, &vr, &p).unwrap();
                    for i in 0..tokens * heads * d {
                        assert_eq!(
                            tensor_get_real(&blocks, i).to_bits(),
                            tensor_get_real(&joined, i).to_bits(),
                            "gpu {gpu} blocks {sizes:?} tokens {tokens} element {i}"
                        );
                    }
                }
            }
            // The error contract: mixed dtypes, a v block of another shape, other heads, empty.
            let q = make(&[1, heads, d], TensorDtype::F32, 1, 0, gpu);
            let p = place(
                tensor_new_dtype(&heap, 1, &[1], TensorDtype::F32).unwrap(),
                gpu,
            );
            let a = make(&[256, kv_heads, d], TensorDtype::F16, 2, 0, gpu);
            let b = make(&[4, kv_heads, d], TensorDtype::F16, 2, 0, gpu);
            let f = make(&[4, kv_heads, d], TensorDtype::F32, 2, 0, gpu);
            let h = make(&[4, 2, d], TensorDtype::F16, 2, 0, gpu);
            let cases: [(&[&Tensor], &[&Tensor], LanaError); 4] = [
                (&[&a, &f], &[&a, &f], LanaError::Type),
                (&[&a, &b], &[&a, &a], LanaError::InvalidParameters),
                (&[&a, &h], &[&a, &h], LanaError::InvalidParameters),
                (&[], &[], LanaError::InvalidParameters),
            ];
            for (ks, vs, error) in cases {
                assert_eq!(
                    tensor_attention_blocks(&heap, &q, ks, vs, &p).err(),
                    Some(error)
                );
            }
        }
    }

    #[test]
    fn concat_grown_cache_frees_old_versions() {
        // D042: each append makes a new cache; dropping the old one returns its memory, so live
        // memory tracks the current cache, and everything returns to baseline at the end.
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let baseline = heap.live_bytes();
        {
            let device = |mut t: Tensor| {
                t.device = TensorDevice::Metal;
                t.device_grants = vec![test_grant()];
                promote_device(&heap, &mut t).unwrap();
                t
            };
            let row = device(tensor_new_dtype(&heap, 3, &[1, 4, 128], TensorDtype::F16).unwrap());
            let mut cache =
                device(tensor_new_dtype(&heap, 3, &[0, 4, 128], TensorDtype::F16).unwrap());
            let fixed = heap.live_bytes() - baseline;
            let row_bytes = 4 * 128 * 2;
            for step in 1..=64 {
                cache = tensor_concat(&heap, &cache, &row, &Value::number(0.)).unwrap();
                assert!(matches!(
                    &*cache.data,
                    crate::value::TensorStorage::Device(_)
                ));
                assert_eq!(cache.shape[0], step);
                // D046: queued appends hold the old caches until their batch completes; decoding
                // reads once per token, which this flush stands in for.
                metal::flush();
                // The current cache twice over (host shadow and device buffer) plus small per-tensor overhead.
                let live = heap.live_bytes() - baseline - fixed;
                assert!(
                    live <= 2 * step * row_bytes + 1024,
                    "step {step}: {live} bytes live"
                );
            }
        }
        metal::flush();
        assert_eq!(heap.live_bytes(), baseline);
    }

    #[test]
    fn revoked_gpu_capability_stops_device_work() {
        // D040: a revoked `gpu` capability stops every later device operation; reads stay allowed.
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let make =
            |shape: &[usize], dtype: TensorDtype, grant: &Arc<crate::value::CapabilityToken>| {
                let mut t = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
                for i in 0..tensor_element_count(&t) {
                    tensor_set_real(&mut t, i, (i % 3) as f64);
                }
                t.device = TensorDevice::Metal;
                t.device_grants = vec![grant.clone()];
                promote_device(&heap, &mut t).unwrap();
                t
            };
        let revoke = |grant: &Arc<crate::value::CapabilityToken>| {
            grant
                .revoked
                .store(true, std::sync::atomic::Ordering::Release)
        };
        let (a, b) = (test_grant(), test_grant());
        let x = make(&[2, 128], TensorDtype::F32, &a);
        let w = make(&[128, 2], TensorDtype::F32, &b);
        // Both live: the product works and retains both capabilities.
        let y = tensor_matmul(&heap, &x, &w, TensorDtype::F32).unwrap();
        assert_eq!(y.device_grants.len(), 2);
        let ids = make(&[1], TensorDtype::F32, &a);
        let heads = make(&[1, 2, 4], TensorDtype::F32, &a);
        let half = make(&[4, 128], TensorDtype::F16, &a);
        let q = make(&[16, 2], TensorDtype::U32, &a);
        let s = make(&[1, 2], TensorDtype::F16, &a);
        // Revoking only b stops work on y but not on x.
        revoke(&b);
        assert_eq!(
            tensor_unary_math(&heap, &y, 0).err(),
            Some(LanaError::Capability)
        );
        assert!(tensor_unary_math(&heap, &x, 0).is_ok());
        let baseline = heap.live_bytes();
        revoke(&a);
        let capability = Some(LanaError::Capability);
        let tensor_ok = |r: Result<Tensor, LanaError>| r.err();
        let value_ok = |r: Result<Value, LanaError>| r.err();
        let checks = [
            ("exp", value_ok(tensor_unary_math(&heap, &x, 0))),
            (
                "log, host fallback",
                value_ok(tensor_unary_math(&heap, &x, 1)),
            ),
            (
                "sum",
                value_ok(tensor_reduce_axis(&heap, &x, 0, &Value::number(-1.))),
            ),
            (
                "softmax",
                value_ok(tensor_softmax_like(&heap, &x, None, false)),
            ),
            (
                "argmax along an axis",
                value_ok(tensor_argmax(&heap, &x, Some(&Value::number(-1.)))),
            ),
            ("add", tensor_ok(tensor_elementwise(&heap, &x, &x, 0))),
            (
                "add scalar",
                tensor_ok(tensor_elementwise_scalar(&heap, &x, 1.0, 0, false)),
            ),
            (
                "compare",
                value_ok(tensor_compare_values(&heap, &x, &x, "lt")),
            ),
            (
                "matmul",
                tensor_ok(tensor_matmul(&heap, &x, &w, TensorDtype::F32)),
            ),
            (
                "cast to f16, host",
                tensor_ok(tensor_cast(&heap, &x, TensorDtype::F16)),
            ),
            (
                "cast from f16",
                tensor_ok(tensor_cast(&heap, &half, TensorDtype::F32)),
            ),
            (
                "gather",
                value_ok(tensor_gather_values(&heap, &half, &ids, &Value::number(0.))),
            ),
            (
                "gptq",
                tensor_ok(tensor_gptq_matmul(&heap, &x, &q, &s, None)),
            ),
            (
                "rope",
                tensor_ok(tensor_rope(&heap, &heads, &ids, &Value::number(10000.))),
            ),
            (
                "concat",
                tensor_ok(tensor_concat(&heap, &x, &x, &Value::number(0.))),
            ),
            (
                "attention",
                tensor_ok(tensor_attention(&heap, &heads, &heads, &heads, &ids)),
            ),
            ("transpose", value_ok(tensor_transpose(&heap, &x))),
            (
                "row view",
                value_ok(tensor_index(&heap, &x, &Value::number(0.))),
            ),
        ];
        for (name, error) in checks {
            assert_eq!(error, capability, "{name}");
        }
        // No partial result was kept. Reads into host values stay allowed, like `to_cpu`:
        // single elements, and whole-tensor reductions that return a number.
        assert_eq!(heap.live_bytes(), baseline);
        assert_eq!(tensor_get_real(&x, 1), 1.0);
        assert!(tensor_argmax(&heap, &x, None).is_ok());
        assert!(tensor_reduce(&heap, &x, 0).is_ok());
        // max and min run on Metal while live (D044) and fall back to the host once revoked.
        assert_eq!(tensor_reduce(&heap, &x, 2).unwrap().as_number(), 2.0);
        assert_eq!(tensor_reduce(&heap, &x, 3).unwrap().as_number(), 0.0);
        let element = Value::array(Arc::new(std::sync::Mutex::new(
            crate::value::Array::from_buffer(
                crate::heap::Buffer::from_slice(&heap, &[Value::number(0.), Value::number(1.)])
                    .unwrap(),
            )
            .unwrap(),
        )));
        assert_eq!(tensor_index(&heap, &x, &element).unwrap().as_number(), 1.0);
    }

    #[test]
    fn resident_gptq_non_finite_scales_match_host() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let make = |shape: &[usize], dtype: TensorDtype, values: &dyn Fn(usize) -> f64| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..tensor_element_count(&cpu) {
                tensor_set_real(&mut cpu, i, values(i));
            }
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let (tokens, n) = (2, 128);
        // SPEC D039: non-finite scales produce IEEE results, as in matmul; f16 max and subnormal scales stay finite.
        let scale = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            65504.0,
            2f64.powi(-24),
            1.0,
        ];
        let m = scale.len();
        let (x_cpu, x_gpu) = make(&[tokens, n], TensorDtype::F32, &|i| (i % 5) as f64 - 2.0);
        let (q_cpu, q_gpu) = make(&[n / 8, m], TensorDtype::U32, &|i| {
            (i as u64 * 2_654_435_761 % (1 << 32)) as f64
        });
        let (s_cpu, s_gpu) = make(&[1, m], TensorDtype::F16, &|i| scale[i]);
        let gpu = tensor_gptq_matmul(&heap, &x_gpu, &q_gpu, &s_gpu, None).unwrap();
        let cpu = tensor_gptq_matmul(&heap, &x_cpu, &q_cpu, &s_cpu, None).unwrap();
        for i in 0..tokens * m {
            let (g, c) = (tensor_get_real(&gpu, i), tensor_get_real(&cpu, i));
            if c.is_nan() {
                assert!(g.is_nan(), "output {i}: {g} vs NaN");
            } else {
                assert!(
                    c == g || (c - g).abs() <= 1e-6 * c.abs(),
                    "output {i}: {g} vs {c}"
                );
            }
        }
        // The first three columns are non-finite, the rest finite.
        assert!((0..3).all(|o| !tensor_get_real(&cpu, o).is_finite()));
        assert!((3..m).all(|o| tensor_get_real(&cpu, o).is_finite()));
    }

    #[test]
    fn resident_gather_and_f16_cast_are_exact() {
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        // Raw little-endian element bytes, so NaN payloads and subnormals survive.
        let upload = |shape: &[usize], dtype: TensorDtype, bytes: &[u8]| {
            let mut cpu = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            Arc::get_mut(&mut cpu.data).unwrap().copy_from_slice(bytes);
            let mut gpu = cpu.try_clone(&heap).unwrap();
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            (cpu, gpu)
        };
        let ids = |values: &[f32]| {
            let bytes = values
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>();
            upload(&[values.len()], TensorDtype::F32, &bytes)
        };
        let mut seed = 0x1234_5678_u32;
        let mut random = |n: usize| {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as u8
                })
                .collect::<Vec<_>>()
        };
        let gather = |t: &Tensor, i: &Tensor| {
            settled(
                tensor_gather_values(&heap, t, i, &Value::number(0.0)).map(|v| match v.kind {
                    ValueKind::Tensor(t) => t,
                    _ => panic!("tensor expected"),
                }),
            )
        };
        let resident = |t: &Tensor| matches!(&*t.data, crate::value::TensorStorage::Device(_));
        // Bit for bit, except that the host rewrites NaN payloads on its f64 round trip.
        let same = |x: &Tensor, y: &Tensor| {
            assert_eq!(x.shape, y.shape);
            for i in 0..tensor_element_count(x) {
                let (a, b) = (tensor_get_real(x, i), tensor_get_real(y, i));
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "[{i}] {a} {b}"
                );
            }
        };
        // Every F16 bit pattern converts exactly, subnormals included.
        let all = (0..=u16::MAX)
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>();
        let (cpu, gpu) = upload(&[1 << 16], TensorDtype::F16, &all);
        let expected = tensor_cast(&heap, &cpu, TensorDtype::F32).unwrap();
        metal::probe::READS.with(|v| v.set(0));
        let actual = tensor_cast(&heap, &gpu, TensorDtype::F32).unwrap();
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        assert!(resident(&actual) && actual.dtype == TensorDtype::F32);
        same(&expected, &actual);
        // Rows of F16 and F32 tables, odd widths, a 1-D table and rank-2 ids, bit for bit.
        let tables: [(&[usize], TensorDtype, usize); 4] = [
            (&[1000, 96], TensorDtype::F16, 2),
            (&[50, 7], TensorDtype::F32, 4),
            (&[10], TensorDtype::F16, 2),
            (&[3, 2, 5], TensorDtype::F16, 2),
        ];
        for (shape, dtype, size) in tables {
            let rows = shape[0] as f32;
            let (cpu, gpu) = upload(
                shape,
                dtype,
                &random(shape.iter().product::<usize>() * size),
            );
            for picks in [
                vec![
                    0.0,
                    rows - 1.0,
                    -1.0,
                    -rows,
                    (rows / 2.0).floor(),
                    1.0,
                    -0.0,
                ],
                vec![],
            ] {
                let (i_cpu, i_gpu) = ids(&picks);
                let expected = gather(&cpu, &i_cpu).unwrap();
                metal::probe::READS.with(|v| v.set(0));
                let actual = gather(&gpu, &i_gpu).unwrap();
                assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
                assert!(resident(&actual) && actual.dtype == dtype);
                same(&expected, &actual);
            }
        }
        let (cpu, gpu) = upload(&[6, 4], TensorDtype::F16, &random(48));
        let picks = [5.0, 0.0, -6.0, 1.0, 2.0, 3.0];
        let bytes = picks
            .iter()
            .flat_map(|v: &f32| v.to_ne_bytes())
            .collect::<Vec<_>>();
        let (i_cpu, i_gpu) = upload(&[2, 3], TensorDtype::F32, &bytes);
        let expected = gather(&cpu, &i_cpu).unwrap();
        let actual = gather(&gpu, &i_gpu).unwrap();
        assert_eq!(actual.shape, [2, 3, 4]);
        same(&expected, &actual);
        // The embedding chain: F16 rows, then f32, with no host reads.
        metal::probe::READS.with(|v| v.set(0));
        let rows = tensor_cast(&heap, &actual, TensorDtype::F32).unwrap();
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        let reference = tensor_cast(&heap, &expected, TensorDtype::F32).unwrap();
        assert!(resident(&rows));
        same(&reference, &rows);
        // Errors: the first bad id in order decides the kind, as on the host.
        let n = 1000;
        let fill = |bad: &[(usize, f32)]| {
            let mut v = vec![1.0f32; n];
            for &(at, value) in bad {
                v[at] = value;
            }
            v
        };
        let cases = [
            (fill(&[(0, 6.0)]), LanaError::Key),
            (fill(&[(999, -7.0)]), LanaError::Key),
            (fill(&[(500, 1.5)]), LanaError::InvalidParameters),
            (fill(&[(3, f32::NAN)]), LanaError::InvalidParameters),
            (fill(&[(3, f32::INFINITY)]), LanaError::InvalidParameters),
            (
                fill(&[(3, f32::from_bits(1))]),
                LanaError::InvalidParameters,
            ),
            (fill(&[(300, 6.0), (700, 1.5)]), LanaError::Key),
            (
                fill(&[(300, 1.5), (700, 6.0)]),
                LanaError::InvalidParameters,
            ),
            (
                fill(&[(700, 1.5), (301, 9.0), (300, 2.5)]),
                LanaError::InvalidParameters,
            ),
        ];
        for (values, error) in cases {
            let (i_cpu, i_gpu) = ids(&values);
            let live = heap.live_bytes();
            assert_eq!(gather(&cpu, &i_cpu).unwrap_err(), error);
            assert_eq!(gather(&gpu, &i_gpu).unwrap_err(), error);
            assert_eq!(heap.live_bytes(), live);
        }
        // With an empty output the host never inspects ids; an empty table fails with Key.
        for (shape, size, expected) in [
            (&[6usize, 0][..], 0, None),
            (&[0, 4][..], 0, Some(LanaError::Key)),
        ] {
            let (cpu, gpu) = upload(shape, TensorDtype::F16, &random(size));
            let (i_cpu, i_gpu) = ids(&[0.0, 99.0]);
            assert_eq!(gather(&cpu, &i_cpu).err(), expected);
            assert_eq!(gather(&gpu, &i_gpu).err(), expected);
        }
    }
    #[test]
    fn resident_rmsnorm_silu_composition_stays_resident() {
        // Mirrors tests/test_metal_rmsnorm_silu.py, which checks the values against numpy f64.
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let mut seed = 0x0bad_5eed_u32;
        let mut upload = |shape: &[usize], dtype: TensorDtype, scale: f64| {
            let mut t = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..shape.iter().product::<usize>() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                tensor_set_real(&mut t, i, (seed as f64 / u32::MAX as f64 - 0.5) * scale);
            }
            t.device = TensorDevice::Metal;
            t.device_grants = vec![test_grant()];
            promote_device(&heap, &mut t).unwrap();
            t
        };
        let x = upload(&[3, 2048], TensorDtype::F32, 6.0);
        let w = upload(&[2048], TensorDtype::F16, 2.0);
        let gate = upload(&[3, 768], TensorDtype::F32, 40.0);
        let up = upload(&[3, 768], TensorDtype::F32, 2.0);
        let tensor = |v: Value| match v.kind {
            ValueKind::Tensor(t) => t,
            _ => panic!("tensor expected"),
        };
        let shape = Value::array(Arc::new(std::sync::Mutex::new(
            crate::value::Array::from_items(&heap, vec![Value::number(3.0), Value::number(1.0)])
                .unwrap(),
        )));
        for counter in [
            &metal::probe::DISPATCHES,
            &metal::probe::READS,
            &metal::probe::UPLOAD_BYTES,
        ] {
            counter.with(|v| v.set(0));
        }
        // rms = sqrt(reshape(mean(x * x, -1), [3, 1]) + 0.000001); normed = x / rms * cast(w, "f32")
        let square = tensor_elementwise(&heap, &x, &x, 2).unwrap();
        let mean = tensor(tensor_reduce_axis(&heap, &square, 1, &Value::number(-1.0)).unwrap());
        let column = tensor(tensor_reshape(&heap, &mean, &shape).unwrap());
        let shifted = tensor_elementwise_scalar(&heap, &column, 0.000001, 0, false).unwrap();
        let rms = tensor(tensor_unary_math(&heap, &shifted, 2).unwrap());
        let scaled = tensor_elementwise(&heap, &x, &rms, 3).unwrap();
        let weight = tensor_cast(&heap, &w, TensorDtype::F32).unwrap();
        let normed = tensor_elementwise(&heap, &scaled, &weight, 2).unwrap();
        // mlp = gate / (1 + exp(0 - gate)) * up
        let negated = tensor_elementwise_scalar(&heap, &gate, 0.0, 1, true).unwrap();
        let exponent = tensor(tensor_unary_math(&heap, &negated, 0).unwrap());
        let denominator = tensor_elementwise_scalar(&heap, &exponent, 1.0, 0, true).unwrap();
        let silu = tensor_elementwise(&heap, &gate, &denominator, 3).unwrap();
        let mlp = tensor_elementwise(&heap, &silu, &up, 2).unwrap();
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        // Twelve kernels; reshape shares its buffer; three 4-byte scalar uploads.
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 12);
        assert_eq!(metal::probe::UPLOAD_BYTES.with(|v| v.get()), 12);
        assert!(Arc::ptr_eq(&mean.data, &column.data));
        for t in [&normed, &mlp] {
            assert!(matches!(&*t.data, crate::value::TensorStorage::Device(_)));
        }
        assert_eq!(
            (normed.shape.as_slice(), mlp.shape.as_slice()),
            (&[3, 2048][..], &[3, 768][..])
        );
    }
    #[test]
    fn resident_qk_norm_at_head_shape_stays_resident() {
        // Per-head RMSNorm for q [3, 32, 128] and k [3, 4, 128]; tests/test_metal_rmsnorm_silu.py checks values.
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        let upload = |shape: &[usize], dtype: TensorDtype| {
            let mut t = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..shape.iter().product::<usize>() {
                tensor_set_real(&mut t, i, ((i * 37) % 101) as f64 / 25.0 - 2.0);
            }
            t.device = TensorDevice::Metal;
            t.device_grants = vec![test_grant()];
            promote_device(&heap, &mut t).unwrap();
            t
        };
        let tensor = |v: Value| match v.kind {
            ValueKind::Tensor(t) => t,
            _ => panic!("tensor expected"),
        };
        let shape = |dims: &[f64]| {
            Value::array(Arc::new(std::sync::Mutex::new(
                crate::value::Array::from_items(
                    &heap,
                    dims.iter().map(|&d| Value::number(d)).collect(),
                )
                .unwrap(),
            )))
        };
        let inputs = [
            (upload(&[3, 32 * 128], TensorDtype::F32), 32.0),
            (upload(&[3, 4 * 128], TensorDtype::F32), 4.0),
        ];
        let weight = upload(&[128], TensorDtype::F16);
        for counter in [&metal::probe::DISPATCHES, &metal::probe::READS] {
            counter.with(|v| v.set(0));
        }
        for (projected, heads) in &inputs {
            // h = reshape(x, [3, heads, 128]); h / sqrt(reshape(mean(h * h, -1), [3, heads, 1]) + eps) * cast(w)
            let h =
                tensor(tensor_reshape(&heap, projected, &shape(&[3.0, *heads, 128.0])).unwrap());
            let square = tensor_elementwise(&heap, &h, &h, 2).unwrap();
            let mean = tensor(tensor_reduce_axis(&heap, &square, 1, &Value::number(-1.0)).unwrap());
            let column = tensor(tensor_reshape(&heap, &mean, &shape(&[3.0, *heads, 1.0])).unwrap());
            let shifted = tensor_elementwise_scalar(&heap, &column, 0.000001, 0, false).unwrap();
            let rms = tensor(tensor_unary_math(&heap, &shifted, 2).unwrap());
            let scaled = tensor_elementwise(&heap, &h, &rms, 3).unwrap();
            let normed = tensor_elementwise(
                &heap,
                &scaled,
                &tensor_cast(&heap, &weight, TensorDtype::F32).unwrap(),
                2,
            )
            .unwrap();
            assert_eq!(normed.shape, [3, *heads as usize, 128]);
            assert!(matches!(
                &*normed.data,
                crate::value::TensorStorage::Device(_)
            ));
        }
        assert_eq!(metal::probe::READS.with(|v| v.get()), 0);
        // Seven kernels per tensor: square, mean, + eps, sqrt, divide, cast, multiply.
        assert_eq!(metal::probe::DISPATCHES.with(|v| v.get()), 14);
    }

    #[test]
    fn resident_driver_allocation_failure_is_recoverable() {
        assert!(metal::metal_available());
        let heap = crate::heap::Heap::new(1024 * 1024);
        {
            let mut input = tensor_new_dtype(&heap, 2, &[1, 1], TensorDtype::F32).unwrap();
            tensor_set_real(&mut input, 0, 2.);
            input.device = TensorDevice::Metal;
            input.device_grants = vec![test_grant()];
            let baseline = heap.live_bytes();
            metal::probe::FAIL_ALLOCATION.with(|v| v.set(1));
            assert_eq!(
                promote_device(&heap, &mut input),
                Err(LanaError::UnsupportedOperation)
            );
            assert!(input.device_buffer.is_none());
            assert!(input.device_charge.is_none());
            assert_eq!(heap.live_bytes(), baseline);
            promote_device(&heap, &mut input).unwrap();
            let baseline = heap.live_bytes();
            for fail_at in 1..=2 {
                for relu in [false, true] {
                    metal::probe::FAIL_ALLOCATION.with(|v| v.set(fail_at));
                    if relu {
                        assert!(matches!(
                            tensor_unary_math(&heap, &input, 3),
                            Err(LanaError::UnsupportedOperation)
                        ));
                    } else {
                        assert!(matches!(
                            tensor_matmul(&heap, &input, &input, TensorDtype::F32),
                            Err(LanaError::UnsupportedOperation)
                        ));
                    }
                    assert_eq!(metal::probe::FAIL_ALLOCATION.with(|v| v.get()), 0);
                    assert_eq!(heap.live_bytes(), baseline);
                }
            }
            let result = tensor_matmul(&heap, &input, &input, TensorDtype::F32).unwrap();
            assert_eq!(tensor_get_real(&result, 0), 4.);
        }
        assert_eq!(heap.live_bytes(), 0);
    }
    /// D046 setup: a `[1, 2]` f32 Metal tensor `[1, 2]` holding `grant`.
    fn queued_input(heap: &crate::heap::Heap, grant: Arc<crate::value::CapabilityToken>) -> Tensor {
        let mut t = tensor_new_dtype(heap, 2, &[1, 2], TensorDtype::F32).unwrap();
        tensor_set_real(&mut t, 0, 1.);
        tensor_set_real(&mut t, 1, 2.);
        t.device = TensorDevice::Metal;
        t.device_grants = vec![grant];
        promote_device(heap, &mut t).unwrap();
        t
    }
    #[test]
    fn queued_work_completes_after_revocation() {
        assert!(metal::metal_available());
        ::metal::objc::rc::autoreleasepool(|| {
            let heap = crate::heap::Heap::new(1024 * 1024);
            let grant = test_grant();
            let t = queued_input(&heap, grant.clone());
            metal::flush();
            let queued = tensor_elementwise_scalar(&heap, &t, 2.0, 2, false).unwrap();
            grant
                .revoked
                .store(true, std::sync::atomic::Ordering::Release);
            // Requested before the revocation: it runs, and its value stays readable.
            assert_eq!(tensor_get_real(&queued, 1), 4.);
            // Requested after it: refused.
            assert_eq!(
                tensor_elementwise_scalar(&heap, &t, 2.0, 2, false).unwrap_err(),
                LanaError::Capability
            );
            assert_eq!(metal::take_read_failure(), None);
        });
    }
    #[test]
    fn resident_topk_wide_rows_match_host() {
        // Rows wider than the 256-thread group, with ties spread across threads: values repeat
        // with period 97, so equal values sit at many positions.
        assert!(metal::metal_available());
        let heap = crate::heap::Heap::new(64 * 1024 * 1024);
        for (rows, width) in [(2usize, 70_000usize), (5, 1_000)] {
            let fill = |nan_at: Option<usize>| {
                let mut t = tensor_new_dtype(&heap, 2, &[rows, width], TensorDtype::F32).unwrap();
                for i in 0..rows * width {
                    let v = ((i * 7919) % 97) as f64 - 48.0;
                    let v = if Some(i) == nan_at { f64::NAN } else { v };
                    tensor_set_real(&mut t, i, if v == 0.0 { -0.0 } else { v });
                }
                t
            };
            let cpu = fill(None);
            let mut gpu = fill(None);
            gpu.device = TensorDevice::Metal;
            gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut gpu).unwrap();
            for k in [1usize, 8, 37] {
                let (cv, ci) = tensor_topk(&heap, &cpu, &Value::number(k as f64)).unwrap();
                let (gv, gi) = settled(tensor_topk(&heap, &gpu, &Value::number(k as f64))).unwrap();
                assert!(matches!(&*gi.data, crate::value::TensorStorage::Device(_)));
                for j in 0..rows * k {
                    assert_eq!(
                        tensor_get_real(&ci, j),
                        tensor_get_real(&gi, j),
                        "{width} k={k} at {j}"
                    );
                    assert_eq!(
                        tensor_get_real(&cv, j).to_bits(),
                        tensor_get_real(&gv, j).to_bits(),
                        "{width} k={k} at {j}"
                    );
                }
            }
            // A NaN far past the first 256 positions fails on Metal as on the host.
            let nan = fill(Some(width - 3));
            let mut nan_gpu = fill(Some(width - 3));
            nan_gpu.device = TensorDevice::Metal;
            nan_gpu.device_grants = vec![test_grant()];
            promote_device(&heap, &mut nan_gpu).unwrap();
            for t in [&nan, &nan_gpu] {
                assert_eq!(
                    settled(tensor_topk(&heap, t, &Value::number(3.0))).err(),
                    Some(LanaError::InvalidParameters)
                );
            }
        }
    }
    #[test]
    fn rms_norm_and_silu_mul_errors_match_and_stay_resident() {
        assert!(metal::metal_available());
        let heap = crate::heap::Heap::new(16 * 1024 * 1024);
        let make = |shape: &[usize], dtype: TensorDtype, metal: bool| {
            let mut t = tensor_new_dtype(&heap, shape.len(), shape, dtype).unwrap();
            for i in 0..tensor_element_count(&t) {
                tensor_set_real(&mut t, i, (i % 7) as f64 - 3.0);
            }
            if metal {
                t.device = TensorDevice::Metal;
                t.device_grants = vec![test_grant()];
                promote_device(&heap, &mut t).unwrap();
            }
            t
        };
        let eps = Value::number(1e-6);
        for metal in [false, true] {
            let x = make(&[3, 8], TensorDtype::F32, metal);
            let w16 = make(&[8], TensorDtype::F16, metal);
            let y = settled(tensor_rms_norm(&heap, &x, &w16, &eps)).unwrap();
            assert_eq!(y.shape, vec![3, 8]);
            let s = settled(tensor_silu_mul(&heap, &x, &x)).unwrap();
            if metal {
                for t in [&y, &s] {
                    assert!(matches!(&*t.data, crate::value::TensorStorage::Device(_)));
                }
            }
            let bad = |r: Result<Tensor, LanaError>| settled(r).unwrap_err();
            let x64 = make(&[3, 8], TensorDtype::F64, metal);
            assert_eq!(
                bad(tensor_rms_norm(&heap, &x64, &w16, &eps)),
                LanaError::Type
            );
            assert_eq!(bad(tensor_rms_norm(&heap, &x, &x64, &eps)), LanaError::Type);
            assert_eq!(
                bad(tensor_rms_norm(
                    &heap,
                    &x,
                    &w16,
                    &Value::string(Arc::from("1"))
                )),
                LanaError::Type
            );
            let w7 = make(&[7], TensorDtype::F16, metal);
            assert_eq!(
                bad(tensor_rms_norm(&heap, &x, &w7, &eps)),
                LanaError::InvalidParameters
            );
            for e in [-1.0, f64::NAN, f64::INFINITY] {
                assert_eq!(
                    bad(tensor_rms_norm(&heap, &x, &w16, &Value::number(e))),
                    LanaError::InvalidParameters
                );
            }
            let other = make(&[8], TensorDtype::F16, !metal);
            assert_eq!(
                bad(tensor_rms_norm(&heap, &x, &other, &eps)),
                LanaError::InvalidParameters
            );
            let x24 = make(&[24], TensorDtype::F32, metal);
            assert_eq!(
                bad(tensor_silu_mul(&heap, &x, &x24)),
                LanaError::InvalidParameters
            );
            assert_eq!(bad(tensor_silu_mul(&heap, &x, &x64)), LanaError::Type);
            let xo = make(&[3, 8], TensorDtype::F32, !metal);
            assert_eq!(
                bad(tensor_silu_mul(&heap, &x, &xo)),
                LanaError::InvalidParameters
            );
        }
        // Metal and the host agree within f32 rounding on the same inputs.
        let (xc, wc) = (
            make(&[2, 300], TensorDtype::F32, false),
            make(&[300], TensorDtype::F16, false),
        );
        let (xg, wg) = (
            make(&[2, 300], TensorDtype::F32, true),
            make(&[300], TensorDtype::F16, true),
        );
        let c = tensor_rms_norm(&heap, &xc, &wc, &eps).unwrap();
        let g = settled(tensor_rms_norm(&heap, &xg, &wg, &eps)).unwrap();
        for i in 0..600 {
            let (a, b) = (tensor_get_real(&c, i), tensor_get_real(&g, i));
            assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{i}: {a} vs {b}");
        }
    }
    #[test]
    fn full_batches_are_committed_without_waiting() {
        assert!(metal::metal_available());
        ::metal::objc::rc::autoreleasepool(|| {
            let heap = crate::heap::Heap::new(64 * 1024 * 1024);
            let t = queued_input(&heap, test_grant());
            metal::flush();
            metal::probe::COMPLETIONS.with(|v| v.set(0));
            // 64 status slots per batch: 257 dispatches fill four batches and open a fifth.
            // Full batches run on the device while later ones are encoded; nothing waits yet.
            let results: Vec<Tensor> = (0..257)
                .map(|_| tensor_elementwise_scalar(&heap, &t, 1.0, 0, false).unwrap())
                .collect();
            assert_eq!(metal::probe::COMPLETIONS.with(|v| v.get()), 0);
            // Reading the last result completes all five batches, oldest first.
            assert_eq!(tensor_get_real(&results[256], 1), 3.);
            assert_eq!(metal::probe::COMPLETIONS.with(|v| v.get()), 5);
            assert_eq!(tensor_get_real(&results[0], 0), 2.);
            assert_eq!(metal::probe::COMPLETIONS.with(|v| v.get()), 5);
            assert_eq!(metal::take_read_failure(), None);
        });
    }
    #[test]
    fn queued_failure_reaches_every_dependent_read() {
        assert!(metal::metal_available());
        ::metal::objc::rc::autoreleasepool(|| {
            let heap = crate::heap::Heap::new(1024 * 1024);
            let t = queued_input(&heap, test_grant());
            metal::flush();
            let ready = |t: &Tensor| t.device_buffer.as_ref().unwrap().ready();
            let before = tensor_elementwise_scalar(&heap, &t, 2.0, 2, false).unwrap();
            // A zero divisor fails on the device; the operation itself returns a result.
            let failed = tensor_elementwise_scalar(&heap, &t, 0.0, 3, false).unwrap();
            let after = tensor_elementwise_scalar(&heap, &t, 1.0, 0, false).unwrap();
            // Earlier work in the batch is unaffected.
            assert_eq!(ready(&before), Ok(()));
            assert_eq!(tensor_get_real(&before, 0), 2.);
            assert_eq!(ready(&failed), Err(LanaError::InvalidParameters));
            // Later work in the same batch is unreadable too.
            assert_eq!(ready(&after), Err(LanaError::InvalidParameters));
            // A later batch that reads the failed result inherits its failure.
            let dependent = tensor_elementwise_scalar(&heap, &failed, 1.0, 0, false).unwrap();
            assert_eq!(ready(&dependent), Err(LanaError::InvalidParameters));
            // Independent work in that later batch succeeds.
            let independent = tensor_elementwise_scalar(&heap, &t, 1.0, 0, false).unwrap();
            assert_eq!(ready(&independent), Ok(()));
            assert_eq!(tensor_get_real(&independent, 1), 3.);
            // A byte read of the failed result is reported after the reading instruction.
            let _ = tensor_get_real(&failed, 0);
            assert_eq!(
                metal::take_read_failure(),
                Some(LanaError::InvalidParameters)
            );
            assert_eq!(metal::settle(), None);
        });
    }
    #[test]
    fn resident_driver_creation_failure_is_recoverable() {
        assert!(metal::metal_available());
        ::metal::objc::rc::autoreleasepool(|| {
            let heap = crate::heap::Heap::new(1024 * 1024);
            {
                let mut input = tensor_new_dtype(&heap, 2, &[1, 1], TensorDtype::F32).unwrap();
                tensor_set_real(&mut input, 0, 2.);
                input.device = TensorDevice::Metal;
                input.device_grants = vec![test_grant()];
                promote_device(&heap, &mut input).unwrap();
                let owner = Arc::downgrade(input.device_buffer.as_ref().unwrap());
                let baseline = heap.live_bytes();
                // D046: the first dispatch on a thread creates its queue; a failed creation is
                // retried, so the thread recovers.
                let queue_check = std::thread::spawn(|| {
                    ::metal::objc::rc::autoreleasepool(|| {
                        let heap = crate::heap::Heap::new(1024 * 1024);
                        let mut input =
                            tensor_new_dtype(&heap, 2, &[1, 1], TensorDtype::F32).unwrap();
                        tensor_set_real(&mut input, 0, 2.);
                        input.device = TensorDevice::Metal;
                        input.device_grants = vec![test_grant()];
                        promote_device(&heap, &mut input).unwrap();
                        metal::probe::FAIL_CREATION.with(|v| v.set(1));
                        let failed = tensor_unary_math(&heap, &input, 3).map(|_| ());
                        assert_eq!(failed, Err(LanaError::UnsupportedOperation));
                        assert_eq!(metal::probe::COMPLETIONS.with(|v| v.get()), 0);
                        let ok = tensor_unary_math(&heap, &input, 3).unwrap();
                        let ValueKind::Tensor(ok) = ok.kind else {
                            panic!("tensor expected")
                        };
                        assert_eq!(tensor_get_real(&ok, 0), 2.);
                    })
                });
                queue_check.join().unwrap();
                // This thread's queue exists after one dispatch; each batch then creates
                // 1 command buffer, 2 encoder.
                drop(tensor_unary_math(&heap, &input, 3).unwrap());
                for fail_at in 1..=2 {
                    for op in 0..2 {
                        metal::flush();
                        let completions = metal::probe::COMPLETIONS.with(|v| v.get());
                        metal::probe::FAIL_CREATION.with(|v| v.set(fail_at));
                        let result = match op {
                            0 => tensor_matmul(&heap, &input, &input, TensorDtype::F32).map(|_| ()),
                            _ => tensor_unary_math(&heap, &input, 3).map(|_| ()),
                        };
                        assert_eq!(result, Err(LanaError::UnsupportedOperation));
                        assert_eq!(metal::probe::FAIL_CREATION.with(|v| v.get()), 0);
                        // Nothing was submitted.
                        assert_eq!(metal::probe::COMPLETIONS.with(|v| v.get()), completions);
                        assert_eq!(heap.live_bytes(), baseline);
                        assert_eq!(tensor_get_real(&input, 0), 2.);
                        // The tensor's storage and its device_buffer (D045).
                        assert_eq!(owner.strong_count(), 2);
                    }
                }
                let recovered = tensor_matmul(&heap, &input, &input, TensorDtype::F32).unwrap();
                assert_eq!(tensor_get_real(&recovered, 0), 4.);
                drop(recovered);
                drop(input);
                assert!(owner.upgrade().is_none());
            }
            assert_eq!(heap.live_bytes(), 0);
        });
    }
    #[test]
    fn resident_completion_failure_cleanup_and_recovery() {
        assert!(metal::metal_available());
        ::metal::objc::rc::autoreleasepool(|| {
            let heap = crate::heap::Heap::new(1024 * 1024);
            {
                let mut input = tensor_new_dtype(&heap, 2, &[1, 1], TensorDtype::F32).unwrap();
                tensor_set_real(&mut input, 0, 2.);
                input.device = TensorDevice::Metal;
                input.device_grants = vec![test_grant()];
                promote_device(&heap, &mut input).unwrap();
                let owner = Arc::downgrade(input.device_buffer.as_ref().unwrap());
                let baseline = heap.live_bytes();
                for _ in 0..3 {
                    for op in 0..2 {
                        let completions = metal::probe::COMPLETIONS.with(|v| v.get());
                        metal::probe::FAIL_COMPLETION.with(|v| v.set(true));
                        // D046: the failed command buffer is reported at the first read.
                        let result = match op {
                            0 => settled(tensor_matmul(&heap, &input, &input, TensorDtype::F32))
                                .map(|_| ()),
                            _ => settled(tensor_unary_math(&heap, &input, 3)).map(|_| ()),
                        };
                        assert_eq!(result, Err(LanaError::UnsupportedOperation));
                        assert_eq!(metal::probe::COMPLETIONS.with(|v| v.get()), completions + 1);
                        assert!(!metal::probe::FAIL_COMPLETION.with(|v| v.get()));
                        assert_eq!(heap.live_bytes(), baseline);
                        assert_eq!(tensor_get_real(&input, 0), 2.);
                        // The tensor's storage and its device_buffer (D045).
                        assert_eq!(owner.strong_count(), 2);
                    }
                }
                let recovered = tensor_matmul(&heap, &input, &input, TensorDtype::F32).unwrap();
                assert_eq!(tensor_get_real(&recovered, 0), 4.);
                drop(recovered);
                drop(input);
                assert!(owner.upgrade().is_none());
            }
            assert_eq!(heap.live_bytes(), 0);
        });
    }
}
