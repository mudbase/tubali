//! Quantized matrix-vector products.
//!
//! Weights stay in their ggml block format. Activations are quantized once per
//! matrix input into the matching format ([`ActKind`]), then every weight row is
//! dotted with every activation row by a type-specific kernel.

mod iq_tables;
pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod fgemm;
#[cfg(target_arch = "x86_64")]
pub mod kamx;
#[cfg(target_arch = "x86_64")]
pub mod kq;
#[cfg(target_arch = "aarch64")]
pub mod neon;
#[cfg(target_arch = "x86_64")]
pub mod q32;

use crate::aligned::AlignedBuf;
use crate::pool::{SyncPtr, ThreadPool};
use crate::{Error, GgmlType, Result};

/// The format activations must be in to meet a given weight type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActKind {
    /// Plain f32 (for F32, F16 and BF16 weights).
    F32,
    /// 40-byte blocks of 32: f32 scale, f16 scale*sum, the exact i16 sum, 32 signed bytes
    /// (for Q4_0..Q8_0, IQ4_NL and MXFP4).
    Q8,
    /// ggml's 292-byte block_q8_K (for the K-quants).
    Q8K,
}

pub fn act_kind(ty: GgmlType) -> Result<ActKind> {
    use GgmlType::*;
    Ok(match ty {
        F32 | F16 | BF16 => ActKind::F32,
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | IQ4_NL | MXFP4 => ActKind::Q8,
        Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ4_XS | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S | IQ1_M => {
            ActKind::Q8K
        }
        t => return Err(Error::Unsupported(format!("weights of type {t} (supported: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4)"))),
    })
}

pub fn is_supported(ty: GgmlType) -> bool {
    act_kind(ty).is_ok()
}

/// Bytes of one quantized activation row of `cols` values.
pub fn act_row_bytes(kind: ActKind, cols: usize) -> usize {
    match kind {
        ActKind::F32 => cols * 4,
        ActKind::Q8 => cols / 32 * 40,
        ActKind::Q8K => cols / 256 * 292,
    }
}

pub type DotFn = unsafe fn(n: usize, w: *const u8, a: *const u8) -> f32;

/// The fastest dot product for `ty` on this CPU.
pub fn dot_fn(ty: GgmlType) -> Result<DotFn> {
    use GgmlType::*;
    act_kind(ty)?;
    #[cfg(target_arch = "x86_64")]
    if crate::simd_x86() {
        let f: Option<DotFn> = match ty {
            F32 => Some(avx2::dot_f32),
            F16 => Some(avx2::dot_f16),
            BF16 => Some(avx2::dot_bf16),
            Q4_0 => Some(q32::dot_q4_0),
            Q5_0 => Some(q32::dot_q5_0),
            Q8_0 => Some(q32::dot_q8_0),
            Q4_K => Some(kq::dot_q4_k),
            Q5_K => Some(kq::dot_q5_k),
            Q6_K => Some(kq::dot_q6_k),
            IQ4_NL => Some(q32::dot_iq4_nl),
            MXFP4 => Some(q32::dot_mxfp4),
            IQ4_XS => Some(avx2::dot_iq4_xs),
            IQ2_XXS => Some(avx2::dot_iq2_xxs),
            IQ2_XS => Some(avx2::dot_iq2_xs),
            IQ2_S => Some(avx2::dot_iq2_s),
            IQ3_XXS => Some(avx2::dot_iq3_xxs),
            IQ3_S => Some(avx2::dot_iq3_s),
            _ => None,
        };
        if let Some(f) = f {
            return Ok(f);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let f: Option<DotFn> = match ty {
            F32 => Some(neon::dot_f32),
            F16 => Some(neon::dot_f16),
            BF16 => Some(neon::dot_bf16),
            Q4_0 => Some(neon::dot_q4_0),
            Q5_0 => Some(neon::dot_q5_0),
            Q8_0 => Some(neon::dot_q8_0),
            Q4_K => Some(neon::dot_q4_k),
            Q5_K => Some(neon::dot_q5_k),
            Q6_K => Some(neon::dot_q6_k),
            IQ4_NL => Some(neon::dot_iq4_nl),
            MXFP4 => Some(neon::dot_mxfp4),
            IQ4_XS => Some(neon::dot_iq4_xs),
            _ => None,
        };
        if let Some(f) = f {
            return Ok(f);
        }
    }
    scalar_dot_fn(ty)
}

/// The portable dot product for `ty` (used as the reference in tests).
pub fn scalar_dot_fn(ty: GgmlType) -> Result<DotFn> {
    use GgmlType::*;
    Ok(match ty {
        F32 => scalar::dot_f32,
        F16 => scalar::dot_f16,
        BF16 => scalar::dot_bf16,
        Q4_0 => scalar::dot_q4_0,
        Q4_1 => scalar::dot_q4_1,
        Q5_0 => scalar::dot_q5_0,
        Q5_1 => scalar::dot_q5_1,
        Q8_0 => scalar::dot_q8_0,
        Q2_K => scalar::dot_q2_k,
        Q3_K => scalar::dot_q3_k,
        Q4_K => scalar::dot_q4_k,
        Q5_K => scalar::dot_q5_k,
        Q6_K => scalar::dot_q6_k,
        IQ4_NL => scalar::dot_iq4_nl,
        MXFP4 => scalar::dot_mxfp4,
        IQ4_XS => scalar::dot_iq4_xs,
        IQ2_XXS => scalar::dot_iq2_xxs,
        IQ2_XS => scalar::dot_iq2_xs,
        IQ2_S => scalar::dot_iq2_s,
        IQ3_XXS => scalar::dot_iq3_xxs,
        IQ3_S => scalar::dot_iq3_s,
        IQ1_S => scalar::dot_iq1_s,
        IQ1_M => scalar::dot_iq1_m,
        t => return Err(Error::Unsupported(format!("weights of type {t}"))),
    })
}

/// Expand one row of `ty` data into f32.
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    use GgmlType::*;
    let n = dst.len();
    let need =
        ty.row_bytes(n).ok_or_else(|| Error::Format(format!("{n} values is not a whole number of {ty} blocks")))?;
    if src.len() < need {
        return Err(Error::Format("row data too short".into()));
    }
    let p = src.as_ptr();
    // SAFETY: lengths checked above.
    unsafe {
        match ty {
            F32 => {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = scalar::rdf32(p.add(i * 4));
                }
            }
            F16 => {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = crate::f16::f16_to_f32(scalar::rd16(p.add(i * 2)));
                }
            }
            BF16 => {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = crate::f16::bf16_to_f32(scalar::rd16(p.add(i * 2)));
                }
            }
            Q4_0 => scalar::dequant_q4_0(p, dst),
            Q4_1 => scalar::dequant_q4_1(p, dst),
            Q5_0 => scalar::dequant_q5_0(p, dst),
            Q5_1 => scalar::dequant_q5_1(p, dst),
            Q8_0 => scalar::dequant_q8_0(p, dst),
            Q2_K => scalar::dequant_q2_k(p, dst),
            Q3_K => scalar::dequant_q3_k(p, dst),
            Q4_K => scalar::dequant_q4_k(p, dst),
            Q5_K => scalar::dequant_q5_k(p, dst),
            Q6_K => scalar::dequant_q6_k(p, dst),
            IQ4_NL => scalar::dequant_iq4_nl(p, dst),
            MXFP4 => scalar::dequant_mxfp4(p, dst),
            IQ4_XS => scalar::dequant_iq4_xs(p, dst),
            IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S | IQ1_M => scalar::dequant_iq(ty, p, dst),
            t => return Err(Error::Unsupported(format!("dequantizing {t}"))),
        }
    }
    Ok(())
}

/// A batch of activation rows in the format one family of weight types expects.
pub struct Act {
    kind: ActKind,
    rows: usize,
    cols: usize,
    stride: usize,
    buf: AlignedBuf,
    /// Changes whenever the contents may have (so kernels can keep work derived from them).
    version: std::sync::atomic::AtomicU64,
}

static ACT_VERSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn new_version() -> u64 {
    ACT_VERSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl Default for Act {
    fn default() -> Self {
        Self::new()
    }
}

impl Act {
    pub fn new() -> Act {
        Act {
            kind: ActKind::F32,
            rows: 0,
            cols: 0,
            stride: 0,
            buf: AlignedBuf::new(64, 64),
            version: std::sync::atomic::AtomicU64::new(new_version()),
        }
    }
    pub fn kind(&self) -> ActKind {
        self.kind
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Bytes between consecutive rows.
    pub fn stride(&self) -> usize {
        self.stride
    }
    /// A number that changes whenever the rows may have changed.
    pub fn version(&self) -> u64 {
        self.version.load(std::sync::atomic::Ordering::Relaxed)
    }
    fn touch(&self) {
        self.version.store(new_version(), std::sync::atomic::Ordering::Relaxed);
    }
    fn reserve(&mut self, kind: ActKind, rows: usize, cols: usize) {
        self.touch();
        let stride = (act_row_bytes(kind, cols) + 63) / 64 * 64;
        let need = stride * rows;
        if self.buf.len() < need {
            self.buf = AlignedBuf::new(need.next_power_of_two(), 64);
        }
        self.kind = kind;
        self.rows = rows;
        self.cols = cols;
        self.stride = stride;
    }
    #[inline(always)]
    pub fn row_ptr(&self, r: usize) -> *const u8 {
        debug_assert!(r < self.rows);
        // SAFETY: r < rows and the buffer holds rows*stride bytes.
        unsafe { self.buf.as_ptr().add(r * self.stride) }
    }
    fn row_mut(&mut self, r: usize) -> &mut [u8] {
        self.touch();
        let s = self.stride;
        &mut self.buf.as_mut_slice()[r * s..(r + 1) * s]
    }

    /// Quantize `rows` rows of `cols` values stored contiguously in `x`.
    pub fn quantize(&mut self, kind: ActKind, x: &[f32], rows: usize, cols: usize) {
        assert!(x.len() >= rows * cols);
        self.quantize_with(kind, rows, cols, |r| &x[r * cols..(r + 1) * cols]);
    }

    /// [`Act::quantize`] with the rows shared among the pool's threads (same bytes).
    pub fn quantize_par(&mut self, pool: &ThreadPool, kind: ActKind, x: &[f32], rows: usize, cols: usize) {
        assert!(x.len() >= rows * cols);
        let parts = pool.active().min(rows);
        if parts <= 1 || rows * cols < 1 << 16 {
            return self.quantize(kind, x, rows, cols);
        }
        match kind {
            ActKind::Q8 => assert!(cols % 32 == 0, "Q8 activations need a multiple of 32 columns"),
            ActKind::Q8K => assert!(cols % 256 == 0, "Q8_K activations need a multiple of 256 columns"),
            ActKind::F32 => {}
        }
        self.reserve(kind, rows, cols);
        let n = act_row_bytes(kind, cols);
        let this = &*self;
        pool.run(parts, &|p| {
            for r in p * rows / parts..(p + 1) * rows / parts {
                let o = this.row_mut_ptr(r);
                // SAFETY: each task writes only its own rows, inside the buffer.
                let o = unsafe { std::slice::from_raw_parts_mut(o.add(0), n) };
                quantize_into(kind, &x[r * cols..(r + 1) * cols], o);
            }
        });
    }

    /// Quantize selected rows of a row-major matrix with `cols` columns.
    pub fn quantize_gather(&mut self, kind: ActKind, x: &[f32], cols: usize, which: &[usize]) {
        self.quantize_with(kind, which.len(), cols, |r| &x[which[r] * cols..(which[r] + 1) * cols]);
    }

    fn quantize_with<'a>(&mut self, kind: ActKind, rows: usize, cols: usize, src: impl Fn(usize) -> &'a [f32]) {
        match kind {
            ActKind::Q8 => assert!(cols % 32 == 0, "Q8 activations need a multiple of 32 columns"),
            ActKind::Q8K => assert!(cols % 256 == 0, "Q8_K activations need a multiple of 256 columns"),
            ActKind::F32 => {}
        }
        self.reserve(kind, rows, cols);
        for r in 0..rows {
            let x = src(r);
            let o = self.row_mut(r);
            match kind {
                ActKind::F32 => {
                    for (i, v) in x.iter().enumerate() {
                        o[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                ActKind::Q8 => quantize_q8(x, o),
                ActKind::Q8K => quantize_q8k(x, o),
            }
        }
    }

    /// Size the batch for `rows` rows without filling them; fill with [`Act::quantize_row`].
    pub fn prepare(&mut self, kind: ActKind, rows: usize, cols: usize) {
        self.reserve(kind, rows, cols);
    }

    /// Quantize one row in place (after [`Act::prepare`]).
    pub fn quantize_row(&mut self, r: usize, x: &[f32]) {
        assert!(r < self.rows && x.len() == self.cols);
        let kind = self.kind;
        let o = self.row_mut(r);
        match kind {
            ActKind::F32 => {
                for (i, v) in x.iter().enumerate() {
                    o[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            ActKind::Q8 => quantize_q8(x, o),
            ActKind::Q8K => quantize_q8k(x, o),
        }
    }

    /// Raw pointer to row `r` for writing from parallel tasks (each task owns its rows).
    pub fn row_mut_ptr(&self, r: usize) -> SyncPtr<u8> {
        self.touch();
        assert!(r < self.rows);
        // SAFETY: inside the buffer.
        SyncPtr::new(unsafe { self.buf.as_ptr().add(r * self.stride) as *mut u8 })
    }

    /// Copy selected rows of `other` (already quantized) into this batch.
    pub fn gather(&mut self, other: &Act, which: &[usize]) {
        self.reserve(other.kind, which.len(), other.cols);
        let n = act_row_bytes(other.kind, other.cols);
        for (r, &src) in which.iter().enumerate() {
            let s = other.stride;
            let from = &other.buf.as_slice()[src * s..src * s + n];
            self.row_mut(r)[..n].copy_from_slice(from);
        }
    }
}

/// Quantize `x` into `o` in the given format (used by parallel writers of [`Act`] rows).
pub fn quantize_into(kind: ActKind, x: &[f32], o: &mut [u8]) {
    match kind {
        ActKind::F32 => {
            for (i, v) in x.iter().enumerate() {
                o[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        ActKind::Q8 => quantize_q8(x, o),
        ActKind::Q8K => quantize_q8k(x, o),
    }
}

fn quantize_q8k(x: &[f32], o: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd_x86() {
        assert!(o.len() >= x.len() / 256 * 292);
        // SAFETY: feature checked, output size checked.
        unsafe { avx2::quantize_q8k_act(x, o) };
        return;
    }
    scalar::quantize_q8k_act(x, o)
}

fn quantize_q8(x: &[f32], o: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd_x86() {
        // SAFETY: feature checked.
        unsafe { avx2::quantize_q8_0_act(x, o) };
        return;
    }
    scalar::quantize_q8_0_act(x, o)
}

/// A weight matrix in ggml layout: `rows` rows of `cols` values, row-major.
#[derive(Clone, Copy)]
pub struct QMat<'a> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
    /// Laid out in packed groups of 16 rows ([`pack_rows`]) rather than row by row.
    pub packed: bool,
}

impl<'a> QMat<'a> {
    pub fn new(ty: GgmlType, rows: usize, cols: usize, data: &'a [u8]) -> Result<QMat<'a>> {
        let rb = ty
            .row_bytes(cols)
            .ok_or_else(|| Error::Format(format!("{cols} columns is not a whole number of {ty} blocks")))?;
        if data.len() < rb * rows {
            return Err(Error::Format(format!("matrix data is {} bytes, expected {}", data.len(), rb * rows)));
        }
        Ok(QMat { ty, rows, cols, data, packed: false })
    }
    #[inline(always)]
    pub fn row_bytes(&self) -> usize {
        self.cols / self.ty.block_size() * self.ty.type_size()
    }
}

/// Compute `out[t*ldo + r] = dot(w[r], act[t])` for weight rows `r0..r1` and activation
/// rows `a0..a1`, on the calling thread.
#[allow(clippy::too_many_arguments)]
pub fn gemm_rows(
    w: &QMat,
    act: &Act,
    a0: usize,
    a1: usize,
    out: SyncPtr<f32>,
    ldo: usize,
    r0: usize,
    r1: usize,
    dot: DotFn,
) {
    let rb = w.row_bytes();
    let base = w.data.as_ptr();
    if w.packed {
        // packed groups: rows come in whole groups (callers split at multiples of 16)
        assert!(r0 % 16 == 0 && (r1 % 16 == 0 || r1 == w.rows) && r1 <= w.rows && a1 <= act.rows);
        #[cfg(target_arch = "x86_64")]
        if a1 > a0 {
            let nb = w.cols / w.ty.block_size();
            let f: q32::GemmFn = if a1 >= a0 + AMX_MIN && crate::simd_x86_amx() {
                q32::gemm_p16_q8_0_amx
            } else {
                q32::gemm_p16_q8_0_vnni
            };
            // SAFETY: matrices are packed only where these kernels run (see `can_pack`); rows
            // and activations are in range; each task has its own outputs.
            unsafe { f(base, rb, nb, act.row_ptr(0), act.stride, a0, a1, out, ldo, r0, r1) };
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if !scalar_forced() && a1 > a0 {
        assert!(r1 <= w.rows && a1 <= act.rows);
        let nb = w.cols / w.ty.block_size();
        // Batches: unpack each weight block once for all activations (same results bit for bit).
        if a1 >= a0 + AMX_MIN {
            if let Some(f) = amx_fn(w.ty) {
                kamx::set_act_version(act.version());
                // SAFETY: amx_fn checked the CPU features (and the tile permission); as below.
                unsafe { f(base, rb, nb, act.row_ptr(0), act.stride, a0, a1, out, ldo, r0, r1) };
                return;
            }
        }
        if a1 >= a0 + TILED_MIN && (w.ty.block_size() > 1 || w.cols % 32 == 0) {
            if let Some(f) = tiled_fn(w.ty) {
                // SAFETY: tiled_fn checked the CPU features; rows and activations are in
                // range; callers give each task its own (row, activation) outputs.
                unsafe { f(base, rb, nb, act.row_ptr(0), act.stride, a0, a1, out, ldo, r0, r1) };
                return;
            }
        }
        // One or two activations: many rows at a time (same results bit for bit).
        if let Some(f) = gemv_fn(w.ty) {
            for t in a0..a1 {
                // SAFETY: as above; row t's outputs are out[t*ldo + r0..r1].
                unsafe { f(base, rb, nb, act.row_ptr(t), out.add(t * ldo), r0, r1) };
            }
            return;
        }
    }
    const TT: usize = 8;
    let mut t0 = a0;
    while t0 < a1 {
        let t1 = (t0 + TT).min(a1);
        // With few activations the rows stream from memory faster than the hardware
        // prefetcher fetches them (it stops at every 4 KiB page): ask for them ahead.
        let mut ahead = Prefetch::new(base, r0 * rb, r1 * rb);
        for r in r0..r1 {
            ahead.up_to((r + 1) * rb);
            // SAFETY: r < rows (checked by callers), data holds rows*rb bytes.
            let wr = unsafe { base.add(r * rb) };
            for t in t0..t1 {
                // SAFETY: each (t, r) pair is written by exactly one task.
                unsafe { *out.add(t * ldo + r) = dot(w.cols, wr, act.row_ptr(t)) };
            }
        }
        t0 = t1;
    }
}

/// Whether matrices of `ty` with `rows` rows can be packed for this CPU's kernels (they are
/// then used only through [`gemm`], [`gemm_many`], [`gemm_rows`] and [`packed_row`]).
pub fn can_pack(ty: GgmlType, rows: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        ty == GgmlType::Q8_0 && rows % 16 == 0 && rows > 0 && crate::simd_x86_vnni() && !scalar_forced()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ty, rows);
        false
    }
}

/// Pack a `rows` x `cols` matrix of `ty` in place (see [`can_pack`]).
pub fn pack_rows(ty: GgmlType, data: &mut [u8], rows: usize, cols: usize) -> Result<()> {
    if !can_pack(ty, rows) {
        return Err(Error::Unsupported(format!("packing {rows} rows of {ty}")));
    }
    let rb = ty.row_bytes(cols).ok_or_else(|| Error::Format("bad row size".into()))?;
    if data.len() < rows * rb {
        return Err(Error::Format("matrix data too short".into()));
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut tmp = vec![0u8; 16 * rb];
        for g in 0..rows / 16 {
            let grp = &mut data[g * 16 * rb..(g + 1) * 16 * rb];
            tmp.copy_from_slice(grp);
            q32::pack16_q8_0(&tmp, rb, grp);
        }
    }
    Ok(())
}

/// Row `r` of a matrix in the row-major ggml layout, whether it is packed or not.
pub fn packed_row(ty: GgmlType, data: &[u8], cols: usize, packed: bool, r: usize, dst: &mut [u8]) -> Result<()> {
    let rb = ty.row_bytes(cols).ok_or_else(|| Error::Format("bad row size".into()))?;
    let src = data.get(if packed { (r / 16) * 16 * rb..(r / 16 + 1) * 16 * rb } else { r * rb..(r + 1) * rb });
    let src = src.ok_or_else(|| Error::Format("row outside the matrix".into()))?;
    if dst.len() < rb {
        return Err(Error::Format("row buffer too short".into()));
    }
    if !packed {
        dst[..rb].copy_from_slice(src);
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if ty == GgmlType::Q8_0 {
        q32::unpack16_row_q8_0(src, rb, r % 16, dst);
        return Ok(());
    }
    Err(Error::Unsupported(format!("packed rows of {ty}")))
}

/// The AMX batch kernel for `ty`, if the CPU has AMX and `ty` has one.
#[cfg(target_arch = "x86_64")]
pub fn amx_fn(ty: GgmlType) -> Option<q32::GemmFn> {
    use GgmlType::*;
    if !crate::simd_x86_amx() {
        return None;
    }
    let f: q32::GemmFn = match ty {
        Q8_0 => q32::gemm_q8_0_amx,
        Q4_0 => q32::gemm_q4_0_amx,
        Q5_0 => q32::gemm_q5_0_amx,
        IQ4_NL => q32::gemm_iq4_nl_amx,
        MXFP4 => q32::gemm_mxfp4_amx,
        Q4_K => kamx::gemm_q4_k_amx,
        Q5_K => kamx::gemm_q5_k_amx,
        Q6_K => kamx::gemm_q6_k_amx,
        _ => return None,
    };
    Some(f)
}

/// Fewest activations for which the AMX kernels are used (below it, the B tiles cost more
/// to lay out than they save).
pub const AMX_MIN: usize = 16;

/// The fastest kernel for many weight rows times one activation row, if `ty` has one.
#[cfg(target_arch = "x86_64")]
pub fn gemv_fn(ty: GgmlType) -> Option<q32::GemvFn> {
    use GgmlType::*;
    if !crate::simd_x86() {
        return None;
    }
    let vnni = crate::simd_x86_vnni();
    let f: q32::GemvFn = match ty {
        Q8_0 if vnni => q32::gemv_q8_0_vnni,
        Q8_0 => q32::gemv_q8_0,
        Q4_0 if vnni => q32::gemv_q4_0_vnni,
        Q4_0 => q32::gemv_q4_0,
        Q5_0 if vnni => q32::gemv_q5_0_vnni,
        Q5_0 => q32::gemv_q5_0,
        IQ4_NL if vnni => q32::gemv_iq4_nl_vnni,
        IQ4_NL => q32::gemv_iq4_nl,
        MXFP4 if vnni => q32::gemv_mxfp4_vnni,
        MXFP4 => q32::gemv_mxfp4,
        _ => return None,
    };
    Some(f)
}

/// The fastest batch kernel for `ty` on this CPU, if there is one.
#[cfg(target_arch = "x86_64")]
pub fn tiled_fn(ty: GgmlType) -> Option<q32::GemmFn> {
    use GgmlType::*;
    if !crate::simd_x86() {
        return None;
    }
    let vnni = crate::simd_x86_vnni();
    let f: q32::GemmFn = match ty {
        F32 if crate::simd_x86_512() => fgemm::gemm_f32,
        F16 if crate::simd_x86_512() => fgemm::gemm_f16,
        BF16 if crate::simd_x86_512() => fgemm::gemm_bf16,
        Q4_K if vnni => kq::gemm_q4_k_vnni,
        Q4_K => kq::gemm_q4_k,
        Q5_K if vnni => kq::gemm_q5_k_vnni,
        Q5_K => kq::gemm_q5_k,
        Q6_K if vnni => kq::gemm_q6_k_vnni,
        Q6_K => kq::gemm_q6_k,
        Q8_0 if vnni => q32::gemm_q8_0_vnni,
        Q8_0 => q32::gemm_q8_0,
        Q4_0 if vnni => q32::gemm_q4_0_vnni,
        Q4_0 => q32::gemm_q4_0,
        Q5_0 if vnni => q32::gemm_q5_0_vnni,
        Q5_0 => q32::gemm_q5_0,
        IQ4_NL if vnni => q32::gemm_iq4_nl_vnni,
        IQ4_NL => q32::gemm_iq4_nl,
        MXFP4 if vnni => q32::gemm_mxfp4_vnni,
        MXFP4 => q32::gemm_mxfp4,
        _ => return None,
    };
    Some(f)
}

/// Bytes of weights requested ahead of the row being computed.
fn prefetch_distance() -> usize {
    static D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("TUBALI_PREFETCH_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(4096))
}

/// Software prefetch of a byte range read front to back, a fixed distance ahead.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(super) struct Prefetch {
    base: *const u8,
    next: usize,
    end: usize,
    dist: usize,
}

impl Prefetch {
    pub(super) fn new(base: *const u8, start: usize, end: usize) -> Prefetch {
        Prefetch { base, next: start & !63, end, dist: prefetch_distance() }
    }
    /// Make sure everything up to `pos + distance` has been asked for.
    #[inline(always)]
    pub(super) fn up_to(&mut self, pos: usize) {
        let want = (pos + self.dist).min(self.end);
        while self.next < want {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: prefetching never faults; the address is inside the weights anyway.
            unsafe {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                _mm_prefetch::<_MM_HINT_T0>(self.base.wrapping_add(self.next) as *const i8);
            }
            self.next += 64;
        }
    }
}

/// Fewest activations for which the tiled kernels are used.
pub const TILED_MIN: usize = 3;

/// TUBALI_NO_TILED=1 turns the tiled kernels off (for comparisons).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn scalar_forced() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("TUBALI_NO_TILED").is_some())
}

/// `out[t*ldo + r] = dot(w[r], act[t])` for every row and activation, using the pool.
pub fn gemm(pool: &ThreadPool, w: &QMat, act: &Act, out: &mut [f32], ldo: usize) -> Result<()> {
    gemm_many(pool, &[*w], act, &mut [out], &[ldo])
}

/// Several matrices that read the same activations (a layer's Q, K and V, or its gate and
/// up projections), in one parallel loop: `outs[k][t*ldos[k] + r] = dot(mats[k][r], act[t])`.
///
/// The rows of all the matrices are cut into units of whole 16-row groups, and each thread
/// takes a contiguous run of units (so the weights it reads form one stream that can be
/// fetched ahead), then helps the others with what is left of theirs.
pub fn gemm_many(pool: &ThreadPool, mats: &[QMat], act: &Act, outs: &mut [&mut [f32]], ldos: &[usize]) -> Result<()> {
    assert!(mats.len() == outs.len() && mats.len() == ldos.len());
    let mut dots = Vec::with_capacity(mats.len());
    let mut outps = Vec::with_capacity(mats.len());
    let mut work = 0usize;
    for ((w, out), &ldo) in mats.iter().zip(outs.iter_mut()).zip(ldos) {
        let kind = act_kind(w.ty)?;
        if kind != act.kind || act.cols != w.cols {
            return Err(Error::Format(format!(
                "activation ({:?}, {} cols) does not fit weights ({}, {} cols)",
                act.kind, act.cols, w.ty, w.cols
            )));
        }
        if act.rows > 0 {
            assert!(ldo >= w.rows && out.len() >= (act.rows - 1) * ldo + w.rows);
        }
        dots.push(dot_fn(w.ty)?);
        outps.push(SyncPtr::new(out.as_mut_ptr()));
        work += w.rows * w.cols * act.rows;
    }
    let n = act.rows;
    if n == 0 {
        return Ok(());
    }
    let threads = pool.active();
    if work < 1 << 15 || threads == 1 {
        for (k, w) in mats.iter().enumerate() {
            gemm_rows(w, act, 0, n, outps[k], ldos[k], 0, w.rows, dots[k]);
        }
        return Ok(());
    }
    // Units of `ug` groups of 16 rows (a matrix's leftover rows go with its last unit; a
    // matrix of fewer than 16 rows is one unit), about 8 per thread.
    let groups: usize = mats.iter().map(|w| (w.rows / 16).max(1)).sum();
    let ug = (groups / (threads * 8)).max(1);
    let mut units: Vec<(usize, usize, usize)> = Vec::new();
    for (k, w) in mats.iter().enumerate() {
        let g = (w.rows / 16).max(1);
        let mut a = 0;
        while a < g {
            let b = (a + ug).min(g);
            let r1 = if b == g { w.rows } else { b * 16 };
            units.push((k, a * 16, r1));
            a = b;
        }
    }
    let parts = threads.min(units.len());
    let seg = |p: usize| (p * units.len() / parts, (p + 1) * units.len() / parts);
    let cursors: Vec<std::sync::atomic::AtomicUsize> =
        (0..parts).map(|p| std::sync::atomic::AtomicUsize::new(seg(p).0)).collect();
    let run_seg = |q: usize| loop {
        let u = cursors[q].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if u >= seg(q).1 {
            break;
        }
        let (k, r0, r1) = units[u];
        gemm_rows(&mats[k], act, 0, n, outps[k], ldos[k], r0, r1, dots[k]);
    };
    pool.run(parts, &|p| {
        run_seg(p);
        for q in (p + 1..parts).chain(0..p) {
            run_seg(q);
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::{f32_to_bf16, f32_to_f16};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    fn random_row(ty: GgmlType, n: usize, rng: &mut Rng) -> Vec<u8> {
        use GgmlType::*;
        let nb = n / ty.block_size();
        let ts = ty.type_size();
        let mut v: Vec<u8> = (0..nb * ts).map(|_| rng.next() as u8).collect();
        let put = |v: &mut Vec<u8>, off: usize, x: f32| v[off..off + 2].copy_from_slice(&f32_to_f16(x).to_le_bytes());
        for b in 0..nb {
            let o = b * ts;
            let s1 = 0.01 + 0.05 * rng.f().abs();
            let s2 = 0.01 + 0.05 * rng.f().abs();
            match ty {
                F32 => v[o..o + 4].copy_from_slice(&rng.f().to_le_bytes()),
                F16 => v[o..o + 2].copy_from_slice(&f32_to_f16(rng.f()).to_le_bytes()),
                BF16 => v[o..o + 2].copy_from_slice(&f32_to_bf16(rng.f()).to_le_bytes()),
                Q4_0 | Q5_0 | Q8_0 => put(&mut v, o, s1),
                Q4_1 | Q5_1 => {
                    put(&mut v, o, s1);
                    put(&mut v, o + 2, -s2);
                }
                Q4_K | Q5_K => {
                    put(&mut v, o, s1 * 0.1);
                    put(&mut v, o + 2, s2 * 0.1);
                }
                Q2_K => {
                    put(&mut v, o + 80, s1);
                    put(&mut v, o + 82, s2);
                }
                Q3_K => put(&mut v, o + 108, s1 * 0.1),
                Q6_K => put(&mut v, o + 208, s1 * 0.01),
                IQ4_NL => put(&mut v, o, s1 * 0.1),
                IQ4_XS => put(&mut v, o, s1 * 0.01),
                // exponents around 2^-6
                MXFP4 => v[o] = 118 + (rng.next() % 6) as u8,
                IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S => put(&mut v, o, s1 * 0.01),
                IQ1_M => {
                    // the scale's 16 bits sit in the top nibbles of the four 16-bit scale words
                    let h = f32_to_f16(s1 * 0.01);
                    for k in 0..4 {
                        let at = o + 48 + 2 * k;
                        let w = u16::from_le_bytes([v[at], v[at + 1]]) & 0x0fff | (((h >> (4 * k)) & 0xf) << 12);
                        v[at..at + 2].copy_from_slice(&w.to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }
        }
        v
    }

    fn dequant_act(a: &Act, r: usize) -> Vec<f32> {
        let n = a.cols();
        let p = a.row_ptr(r);
        let mut out = vec![0f32; n];
        unsafe {
            match a.kind() {
                ActKind::F32 => {
                    for i in 0..n {
                        out[i] = scalar::rdf32(p.add(i * 4));
                    }
                }
                ActKind::Q8 => {
                    for b in 0..n / 32 {
                        let d = scalar::rdf32(p.add(b * 40));
                        for j in 0..32 {
                            out[b * 32 + j] = *(p.add(b * 40 + 8 + j) as *const i8) as f32 * d;
                        }
                    }
                }
                ActKind::Q8K => {
                    for b in 0..n / 256 {
                        let d = scalar::rdf32(p.add(b * 292));
                        for j in 0..256 {
                            out[b * 256 + j] = *(p.add(b * 292 + 4 + j) as *const i8) as f32 * d;
                        }
                    }
                }
            }
        }
        out
    }

    const TYPES: &[GgmlType] = &[
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_NL,
        GgmlType::IQ4_XS,
        GgmlType::MXFP4,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
    ];

    #[test]
    fn kernels_match_dequantized_reference() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for &ty in TYPES {
            for &n in &[256usize, 512, 2048] {
                for _ in 0..20 {
                    let w = random_row(ty, n, &mut rng);
                    let x: Vec<f32> = (0..n).map(|_| rng.f()).collect();
                    let mut act = Act::new();
                    act.quantize(act_kind(ty).unwrap(), &x, 1, n);
                    let mut wf = vec![0f32; n];
                    dequantize_row(ty, &w, &mut wf).unwrap();
                    let af = dequant_act(&act, 0);
                    let refv: f64 = wf.iter().zip(&af).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let norm: f64 = wf.iter().zip(&af).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum::<f64>() + 1e-9;
                    let s = unsafe { scalar_dot_fn(ty).unwrap()(n, w.as_ptr(), act.row_ptr(0)) } as f64;
                    let f = unsafe { dot_fn(ty).unwrap()(n, w.as_ptr(), act.row_ptr(0)) } as f64;
                    assert!((s - refv).abs() / norm < 1e-5, "{ty} scalar {s} vs ref {refv} (n={n})");
                    assert!((f - refv).abs() / norm < 1e-5, "{ty} fast {f} vs ref {refv} (n={n})");
                }
            }
        }
    }

    /// Packed Q8_0 matrices give the bits of the scalar kernel, one token or many, and
    /// their rows read back as stored.
    #[test]
    fn packed_rows_match_scalar_exactly() {
        let ty = GgmlType::Q8_0;
        if !can_pack(ty, 16) {
            return;
        }
        let mut rng = Rng(77);
        for &(rows, cols, toks) in
            &[(32usize, 512usize, 1usize), (48, 1024, 2), (16, 544, 40), (64, 96, 17), (32, 256, 5)]
        {
            let data: Vec<u8> = (0..rows).flat_map(|_| random_row(ty, cols, &mut rng)).collect();
            let mut packed = data.clone();
            pack_rows(ty, &mut packed, rows, cols).unwrap();
            let rb = ty.row_bytes(cols).unwrap();
            let mut row = vec![0u8; rb];
            for r in 0..rows {
                packed_row(ty, &packed, cols, true, r, &mut row).unwrap();
                assert_eq!(&row[..], &data[r * rb..(r + 1) * rb], "row {r} of {rows}x{cols}");
            }
            let x: Vec<f32> = (0..toks * cols).map(|_| rng.f() * 2.0).collect();
            let mut act = Act::new();
            act.quantize(ActKind::Q8, &x, toks, cols);
            let refdot = scalar_dot_fn(ty).unwrap();
            let expect: Vec<f32> = (0..toks * rows)
                .map(|i| unsafe { refdot(cols, data.as_ptr().add((i % rows) * rb), act.row_ptr(i / rows)) })
                .collect();
            let w = QMat { ty, rows, cols, data: &packed, packed: true };
            for (r0, r1) in [(0, rows), (16, rows)] {
                let mut out = expect.clone();
                for t in 0..toks {
                    out[t * rows + r0..t * rows + r1].fill(f32::NAN);
                }
                gemm_rows(&w, &act, 0, toks, SyncPtr::new(out.as_mut_ptr()), rows, r0, r1, dot_fn(ty).unwrap());
                for (i, (g, e)) in out.iter().zip(&expect).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "{rows}x{cols}, {toks} tokens: row {} token {}",
                        i % rows,
                        i / rows
                    );
                }
            }
            let pool = ThreadPool::new(3);
            let mut out = vec![f32::NAN; toks * rows];
            gemm(&pool, &w, &act, &mut out, rows).unwrap();
            assert!(out.iter().zip(&expect).all(|(g, e)| g.to_bits() == e.to_bits()));
        }
    }

    #[test]
    fn q8_quantizers_agree() {
        let mut rng = Rng(42);
        let x: Vec<f32> = (0..4096).map(|_| rng.f() * 3.0).collect();
        let mut a = vec![0u8; 128 * 40];
        let mut b = vec![0u8; 128 * 40];
        scalar::quantize_q8_0_act(&x, &mut a);
        quantize_q8(&x, &mut b);
        assert_eq!(a, b);
    }

    /// The K-quant AMX kernels walk long rows in several K-ranges and many row groups in
    /// bands; the results must not depend on either.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn amx_k_ranges_and_bands_match_single_row_kernels() {
        if !crate::simd_x86_amx() {
            return;
        }
        let mut rng = Rng(23);
        // 512 tokens of 3072 columns are more than one K-range; 17 row groups are two bands
        let (rows, cols, toks) = (272, 3072, 512);
        for (ty, f) in [
            (GgmlType::Q4_K, kamx::gemm_q4_k_amx as q32::GemmFn),
            (GgmlType::Q5_K, kamx::gemm_q5_k_amx),
            (GgmlType::Q6_K, kamx::gemm_q6_k_amx),
        ] {
            let data: Vec<u8> = (0..rows).flat_map(|_| random_row(ty, cols, &mut rng)).collect();
            let x: Vec<f32> = (0..toks * cols).map(|_| rng.f() * 2.0).collect();
            let mut act = Act::new();
            act.quantize(act_kind(ty).unwrap(), &x, toks, cols);
            let rb = ty.row_bytes(cols).unwrap();
            let dot = dot_fn(ty).unwrap();
            for (r0, r1, a0) in [(0, rows, 0), (16, rows - 5, 7)] {
                let mut out = vec![f32::NAN; toks * rows];
                unsafe {
                    f(
                        data.as_ptr(),
                        rb,
                        cols / 256,
                        act.row_ptr(0),
                        act.stride,
                        a0,
                        toks,
                        SyncPtr::new(out.as_mut_ptr()),
                        rows,
                        r0,
                        r1,
                    )
                };
                for t in a0..toks {
                    for r in r0..r1 {
                        let e = unsafe { dot(cols, data.as_ptr().add(r * rb), act.row_ptr(t)) };
                        let g = out[t * rows + r];
                        assert_eq!(g.to_bits(), e.to_bits(), "{ty:?}: row {r} token {t} ({g} vs {e})");
                    }
                }
            }
        }
    }

    /// Every K-quant kernel computes the scalar definition bit for bit (see `kq.rs`), and
    /// the Q8_0/Q4_0 batch kernels match their single-row kernels.
    #[test]
    fn batch_kernels_match_single_row_kernels_exactly() {
        let mut rng = Rng(11);
        let kq_shapes: &[(usize, usize, usize)] =
            &[(37, 512, 70), (9, 1024, 3), (16, 256, 5), (70, 768, 17), (8, 256, 16)];
        // Q8_0/Q4_0 blocks are 32 wide: 544 and 96 columns give odd block counts
        let q0: &[(usize, usize, usize)] = &[(37, 512, 70), (9, 544, 3), (16, 96, 5), (5, 1024, 66), (40, 544, 17)];
        for &ty in &[
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::IQ4_NL,
            GgmlType::MXFP4,
            GgmlType::IQ4_XS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
        ] {
            let kquant = ty.block_size() == 256;
            let shapes = if kquant { kq_shapes } else { q0 };
            for &(rows, cols, toks) in shapes {
                let data: Vec<u8> = (0..rows).flat_map(|_| random_row(ty, cols, &mut rng)).collect();
                let w = QMat::new(ty, rows, cols, &data).unwrap();
                let x: Vec<f32> = (0..toks * cols).map(|_| rng.f() * 2.0).collect();
                let mut act = Act::new();
                act.quantize(act_kind(ty).unwrap(), &x, toks, cols);
                let rb = w.row_bytes();
                // the reference: the scalar kernel (every kernel computes its definition)
                let refdot = scalar_dot_fn(ty).unwrap();
                let expect: Vec<f32> = (0..toks * rows)
                    .map(|i| unsafe { refdot(cols, data.as_ptr().add((i % rows) * rb), act.row_ptr(i / rows)) })
                    .collect();
                let check = |name: &str, got: &[f32]| {
                    for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "{ty:?} {name}: row {} token {} ({g} vs {e})",
                            i % rows,
                            i / rows
                        );
                    }
                };
                // the single-row kernel the engine picks
                let dot = dot_fn(ty).unwrap();
                let single: Vec<f32> = (0..toks * rows)
                    .map(|i| unsafe { dot(cols, data.as_ptr().add((i % rows) * rb), act.row_ptr(i / rows)) })
                    .collect();
                check("dot_fn", &single);
                // the batch path the engine picks, from several activation offsets
                for a0 in [0, 1.min(toks - 1)] {
                    let mut out = expect.clone();
                    out[a0 * rows..].fill(f32::NAN);
                    gemm_rows(&w, &act, a0, toks, SyncPtr::new(out.as_mut_ptr()), rows, 0, rows, dot);
                    check("gemm_rows", &out);
                }
                #[cfg(target_arch = "x86_64")]
                if crate::simd_x86() {
                    let nb = cols / ty.block_size();
                    let vnni = crate::simd_x86_vnni();
                    let amx = crate::simd_x86_amx();
                    let variants: Vec<(&str, q32::GemmFn, bool)> = match ty {
                        GgmlType::Q4_K => vec![
                            ("avx2", kq::gemm_q4_k, true),
                            ("vnni", kq::gemm_q4_k_vnni, vnni),
                            ("amx", kamx::gemm_q4_k_amx, amx),
                        ],
                        GgmlType::Q5_K => vec![
                            ("avx2", kq::gemm_q5_k, true),
                            ("vnni", kq::gemm_q5_k_vnni, vnni),
                            ("amx", kamx::gemm_q5_k_amx, amx),
                        ],
                        GgmlType::Q6_K => vec![
                            ("avx2", kq::gemm_q6_k, true),
                            ("vnni", kq::gemm_q6_k_vnni, vnni),
                            ("amx", kamx::gemm_q6_k_amx, amx),
                        ],
                        GgmlType::Q8_0 => vec![
                            ("avx2", q32::gemm_q8_0, true),
                            ("vnni", q32::gemm_q8_0_vnni, vnni),
                            ("amx", q32::gemm_q8_0_amx, amx),
                        ],
                        GgmlType::Q4_0 => vec![
                            ("avx2", q32::gemm_q4_0, true),
                            ("vnni", q32::gemm_q4_0_vnni, vnni),
                            ("amx", q32::gemm_q4_0_amx, amx),
                        ],
                        GgmlType::Q5_0 => vec![
                            ("avx2", q32::gemm_q5_0, true),
                            ("vnni", q32::gemm_q5_0_vnni, vnni),
                            ("amx", q32::gemm_q5_0_amx, amx),
                        ],
                        GgmlType::IQ4_NL => vec![
                            ("avx2", q32::gemm_iq4_nl, true),
                            ("vnni", q32::gemm_iq4_nl_vnni, vnni),
                            ("amx", q32::gemm_iq4_nl_amx, amx),
                        ],
                        GgmlType::MXFP4 => vec![
                            ("avx2", q32::gemm_mxfp4, true),
                            ("vnni", q32::gemm_mxfp4_vnni, vnni),
                            ("amx", q32::gemm_mxfp4_amx, amx),
                        ],
                        GgmlType::F32 => vec![("avx512", fgemm::gemm_f32, crate::simd_x86_512())],
                        GgmlType::F16 => vec![("avx512", fgemm::gemm_f16, crate::simd_x86_512())],
                        GgmlType::BF16 => vec![("avx512", fgemm::gemm_bf16, crate::simd_x86_512())],
                        _ => vec![],
                    };
                    for (name, f, on) in variants {
                        if !on {
                            continue;
                        }
                        // all rows, and a slice of rows and activations
                        for (r0, r1, a0) in [(0, rows, 0), (rows / 3, rows - rows / 4, toks / 5)] {
                            let mut out = expect.clone();
                            for t in a0..toks {
                                out[t * rows + r0..t * rows + r1].fill(f32::NAN);
                            }
                            unsafe {
                                f(
                                    data.as_ptr(),
                                    rb,
                                    nb,
                                    act.row_ptr(0),
                                    act.stride,
                                    a0,
                                    toks,
                                    SyncPtr::new(out.as_mut_ptr()),
                                    rows,
                                    r0,
                                    r1,
                                )
                            };
                            check(name, &out);
                        }
                    }
                    // many rows times one activation
                    let gemvs: Vec<(&str, q32::GemvFn, bool)> = match ty {
                        GgmlType::Q8_0 => {
                            vec![("gemv avx2", q32::gemv_q8_0, true), ("gemv vnni", q32::gemv_q8_0_vnni, vnni)]
                        }
                        GgmlType::Q4_0 => {
                            vec![("gemv avx2", q32::gemv_q4_0, true), ("gemv vnni", q32::gemv_q4_0_vnni, vnni)]
                        }
                        GgmlType::Q5_0 => {
                            vec![("gemv avx2", q32::gemv_q5_0, true), ("gemv vnni", q32::gemv_q5_0_vnni, vnni)]
                        }
                        GgmlType::IQ4_NL => {
                            vec![("gemv avx2", q32::gemv_iq4_nl, true), ("gemv vnni", q32::gemv_iq4_nl_vnni, vnni)]
                        }
                        GgmlType::MXFP4 => {
                            vec![("gemv avx2", q32::gemv_mxfp4, true), ("gemv vnni", q32::gemv_mxfp4_vnni, vnni)]
                        }
                        _ => vec![],
                    };
                    for (name, f, on) in gemvs {
                        if !on {
                            continue;
                        }
                        for (r0, r1) in [(0, rows), (rows / 3, rows - rows / 4)] {
                            let mut out = expect.clone();
                            for t in 0..toks {
                                out[t * rows + r0..t * rows + r1].fill(f32::NAN);
                                unsafe {
                                    f(data.as_ptr(), rb, nb, act.row_ptr(t), out.as_mut_ptr().add(t * rows), r0, r1)
                                };
                            }
                            check(name, &out);
                        }
                    }
                    if kquant {
                        let avx2dot: DotFn = match ty {
                            GgmlType::Q4_K => kq::dot_q4_k,
                            GgmlType::Q5_K => kq::dot_q5_k,
                            GgmlType::IQ4_XS => avx2::dot_iq4_xs,
                            GgmlType::IQ2_XXS => avx2::dot_iq2_xxs,
                            GgmlType::IQ2_XS => avx2::dot_iq2_xs,
                            GgmlType::IQ2_S => avx2::dot_iq2_s,
                            GgmlType::IQ3_XXS => avx2::dot_iq3_xxs,
                            GgmlType::IQ3_S => avx2::dot_iq3_s,
                            GgmlType::IQ1_S => scalar::dot_iq1_s,
                            GgmlType::IQ1_M => scalar::dot_iq1_m,
                            _ => kq::dot_q6_k,
                        };
                        let got: Vec<f32> = (0..toks * rows)
                            .map(|i| unsafe {
                                avx2dot(cols, data.as_ptr().add((i % rows) * rb), act.row_ptr(i / rows))
                            })
                            .collect();
                        check("avx2 dot", &got);
                    }
                }
            }
        }
    }

    /// On ARM every NEON kernel gives the scalar kernel's bits (run once more with
    /// TUBALI_NO_DOTPROD=1 for the path without the dot-product instructions).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_kernels_match_scalar_exactly() {
        let mut rng = Rng(21);
        for &ty in &[
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::IQ4_NL,
            GgmlType::MXFP4,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_XS,
        ] {
            for &n in &[256usize, 1024, 3072] {
                for _ in 0..10 {
                    let w = random_row(ty, n, &mut rng);
                    let x: Vec<f32> = (0..n).map(|_| rng.f() * 3.0).collect();
                    let mut act = Act::new();
                    act.quantize(act_kind(ty).unwrap(), &x, 1, n);
                    let s = unsafe { scalar_dot_fn(ty).unwrap()(n, w.as_ptr(), act.row_ptr(0)) };
                    let f = unsafe { dot_fn(ty).unwrap()(n, w.as_ptr(), act.row_ptr(0)) };
                    assert_eq!(s.to_bits(), f.to_bits(), "{ty} n={n}: scalar {s} vs neon {f}");
                }
            }
        }
    }

    /// Float weights (routers, small tensors kept in F32, F16 or BF16) give the same bits on
    /// every path: the SIMD kernels follow the scalar kernel's lanes and order.
    #[test]
    fn float_kernels_match_scalar_exactly() {
        let mut rng = Rng(33);
        for &ty in &[GgmlType::F32, GgmlType::F16, GgmlType::BF16] {
            for &n in &[1usize, 7, 8, 31, 32, 33, 40, 100, 256, 1000, 2048] {
                for _ in 0..10 {
                    let w = random_row(ty, n, &mut rng);
                    let x: Vec<f32> = (0..n).map(|_| rng.f() * 3.0).collect();
                    let mut act = Act::new();
                    act.quantize(act_kind(ty).unwrap(), &x, 1, n);
                    let s = unsafe { scalar_dot_fn(ty).unwrap()(n, w.as_ptr(), act.row_ptr(0)) };
                    let f = unsafe { dot_fn(ty).unwrap()(n, w.as_ptr(), act.row_ptr(0)) };
                    assert_eq!(s.to_bits(), f.to_bits(), "{ty} n={n}: scalar {s} vs simd {f}");
                }
            }
        }
    }

    /// Activations at the edges of their range and weights at the edges of theirs: the
    /// exactness argument of the VNNI Q4_K kernel rests on these bounds.
    #[test]
    fn kquant_kernels_agree_at_extremes() {
        let mut rng = Rng(5);
        for &ty in &[GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
            let (rows, cols, toks) = (24, 512, 33);
            let mut data: Vec<u8> = (0..rows).flat_map(|_| random_row(ty, cols, &mut rng)).collect();
            let ts = ty.type_size();
            for (bi, blk) in data.chunks_mut(ts).enumerate() {
                match (ty, bi % 3) {
                    // every weight and scale at its maximum
                    (GgmlType::Q4_K | GgmlType::Q5_K, 0) => blk[4..].fill(0xff),
                    (GgmlType::Q6_K, 0) => {
                        blk[..192].fill(0xff);
                        blk[192..208].fill(0x80);
                    }
                    (GgmlType::Q6_K, 1) => {
                        blk[..192].fill(0);
                        blk[192..208].fill(0x7f);
                    }
                    _ => {}
                }
            }
            let w = QMat::new(ty, rows, cols, &data).unwrap();
            // whole blocks of +max, -max, and alternating signs
            let x: Vec<f32> = (0..toks * cols)
                .map(|i| match (i / 256) % 4 {
                    0 => 1.0,
                    1 => -1.0,
                    2 => {
                        if i % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => rng.f(),
                })
                .collect();
            let mut act = Act::new();
            act.quantize(act_kind(ty).unwrap(), &x, toks, cols);
            let rb = w.row_bytes();
            let refdot = scalar_dot_fn(ty).unwrap();
            let mut out = vec![0f32; toks * rows];
            let dot = dot_fn(ty).unwrap();
            gemm_rows(&w, &act, 0, toks, SyncPtr::new(out.as_mut_ptr()), rows, 0, rows, dot);
            for t in 0..toks {
                for r in 0..rows {
                    let e = unsafe { refdot(cols, data.as_ptr().add(r * rb), act.row_ptr(t)) };
                    let f = unsafe { dot(cols, data.as_ptr().add(r * rb), act.row_ptr(t)) };
                    assert_eq!(out[t * rows + r].to_bits(), e.to_bits(), "{ty:?} batch row {r} token {t}");
                    assert_eq!(f.to_bits(), e.to_bits(), "{ty:?} single row {r} token {t}");
                }
            }
        }
    }

    #[test]
    fn q8k_quantizers_agree() {
        let mut rng = Rng(43);
        let mut x: Vec<f32> = (0..8192).map(|_| rng.f() * 3.0).collect();
        // exact ties, repeated magnitudes of both signs, a zero block
        for i in 0..256 {
            x[i] = (i as f32 - 128.0) * 0.5;
        }
        x[300] = 5.0;
        x[301] = -5.0;
        for v in &mut x[512..768] {
            *v = 0.0;
        }
        let mut a = vec![0u8; 32 * 292];
        let mut b = vec![0u8; 32 * 292];
        scalar::quantize_q8k_act(&x, &mut a);
        quantize_q8k(&x, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn gemm_matches_rowwise() {
        let pool = ThreadPool::new(3);
        let mut rng = Rng(7);
        for &ty in &[GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::F16, GgmlType::Q6_K] {
            let (rows, cols, toks) = (67, 512, 5);
            let data: Vec<u8> = (0..rows).flat_map(|_| random_row(ty, cols, &mut rng)).collect();
            let w = QMat::new(ty, rows, cols, &data).unwrap();
            let x: Vec<f32> = (0..toks * cols).map(|_| rng.f()).collect();
            let mut act = Act::new();
            act.quantize(act_kind(ty).unwrap(), &x, toks, cols);
            let mut out = vec![0f32; toks * rows];
            gemm(&pool, &w, &act, &mut out, rows).unwrap();
            let dot = dot_fn(ty).unwrap();
            for t in 0..toks {
                for r in 0..rows {
                    let e = unsafe { dot(cols, data.as_ptr().add(r * w.row_bytes()), act.row_ptr(t)) };
                    assert_eq!(out[t * rows + r], e);
                }
            }
            // gathering already-quantized rows gives the same bytes as quantizing them again
            let mut g = Act::new();
            g.gather(&act, &[4, 1]);
            let mut q = Act::new();
            q.quantize_gather(act_kind(ty).unwrap(), &x, cols, &[4, 1]);
            for r in 0..2 {
                let n = act_row_bytes(g.kind(), cols);
                let a = unsafe { std::slice::from_raw_parts(g.row_ptr(r), n) };
                let b = unsafe { std::slice::from_raw_parts(q.row_ptr(r), n) };
                assert_eq!(a, b);
            }
        }
    }
}
