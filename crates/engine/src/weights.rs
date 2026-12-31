//! Loading weights. The "trunk" (everything except routed experts) is always held
//! in memory. Routed experts are either held in memory too, or left on disk for
//! the expert cache to stream (see [`crate::experts`]).

use crate::config::Config;
use crate::{Error, Result};
use std::sync::Arc;
use tubali_core::aligned::AlignedBuf;
use tubali_core::gguf::{Gguf, TensorInfo};
use tubali_core::quant::QMat;
use tubali_core::sys::DirectFile;
use tubali_core::GgmlType;

/// Bytes a tensor lives in.
pub enum Buffer {
    Heap(AlignedBuf),
    Map { ptr: *mut u8, len: usize },
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    fn as_slice(&self) -> &[u8] {
        match self {
            Buffer::Heap(b) => b.as_slice(),
            // SAFETY: the mapping lives as long as the Buffer.
            Buffer::Map { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Buffer::Map { ptr, len } = self {
            // SAFETY: mapped by `map_file` with this length. Map is only created on unix.
            #[cfg(unix)]
            unsafe {
                libc::munmap(*ptr as *mut libc::c_void, *len);
            }
        }
    }
}

#[derive(Clone)]
pub struct Tensor {
    pub name: String,
    pub ty: GgmlType,
    pub shape: Vec<usize>,
    buf: Arc<Buffer>,
    off: usize,
    len: usize,
    /// Each matrix laid out in packed groups of 16 rows for this CPU's kernels (see
    /// [`tubali_core::quant::pack_rows`]); read rows with [`Tensor::row`].
    pub packed: bool,
}

impl Tensor {
    pub fn data(&self) -> &[u8] {
        &self.buf.as_slice()[self.off..self.off + self.len]
    }
    pub fn cols(&self) -> usize {
        self.shape[0]
    }
    pub fn rows(&self) -> usize {
        self.shape.iter().skip(1).product()
    }
    pub fn mat(&self) -> QMat<'_> {
        QMat { ty: self.ty, rows: self.rows(), cols: self.cols(), data: self.data(), packed: self.packed }
    }
    /// Row `r`'s bytes in the row-major ggml layout (also when the tensor is packed).
    pub fn row(&self, r: usize, dst: &mut [u8]) -> Result<()> {
        Ok(tubali_core::quant::packed_row(self.ty, self.data(), self.cols(), self.packed, r, dst)?)
    }
    /// Rows `start..start + n` of a matrix, sharing its memory (fused QKV or gate/up tensors).
    pub fn rows_view(&self, start: usize, n: usize, name: &str) -> Result<Tensor> {
        let rb = self.ty.row_bytes(self.cols()).ok_or_else(|| Error::Format(format!("bad rows in {}", self.name)))?;
        if self.shape.len() != 2 || start + n > self.rows() {
            return Err(Error::Format(format!("{} has {} rows, not {}", self.name, self.rows(), start + n)));
        }
        if self.packed && (start % 16 != 0 || n % 16 != 0) {
            // the split falls inside a packed group (small test models): copy the rows out
            let mut copy = AlignedBuf::new((n * rb).max(1), 64);
            for (i, r) in (start..start + n).enumerate() {
                self.row(r, &mut copy.as_mut_slice()[i * rb..(i + 1) * rb])?;
            }
            return Ok(Tensor {
                name: name.to_string(),
                ty: self.ty,
                shape: vec![self.cols(), n],
                buf: Arc::new(Buffer::Heap(copy)),
                off: 0,
                len: n * rb,
                packed: false,
            });
        }
        Ok(Tensor {
            name: name.to_string(),
            ty: self.ty,
            shape: vec![self.cols(), n],
            buf: self.buf.clone(),
            off: self.off + start * rb,
            len: n * rb,
            packed: self.packed,
        })
    }

    /// The f32 values of a small tensor (norm weights, biases).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let n: usize = self.shape.iter().product();
        let mut v = vec![0f32; n];
        tubali_core::quant::dequantize_row(self.ty, self.data(), &mut v)?;
        Ok(v)
    }
}

/// Where one part (gate, up or down) of a layer's routed experts sits on disk.
#[derive(Clone, Debug)]
pub struct ExpertPart {
    pub ty: GgmlType,
    /// Rows and columns of one expert's matrix.
    pub rows: usize,
    pub cols: usize,
    pub file: usize,
    /// Absolute offset of expert 0.
    pub offset: u64,
    /// Bytes of one expert's matrix.
    pub bytes: usize,
    /// Distance between experts: `bytes`, or twice that when gate and up share a tensor.
    pub stride: usize,
}

impl ExpertPart {
    pub fn offset_of(&self, e: usize) -> u64 {
        self.offset + (e * self.stride) as u64
    }
}

#[derive(Clone, Debug)]
pub struct ExpertLayout {
    pub gate: ExpertPart,
    pub up: ExpertPart,
    pub down: ExpertPart,
}

impl ExpertLayout {
    pub fn parts(&self) -> [&ExpertPart; 3] {
        [&self.gate, &self.up, &self.down]
    }
    pub fn expert_bytes(&self) -> usize {
        self.gate.bytes + self.up.bytes + self.down.bytes
    }
}

pub struct SharedExpert {
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
    /// Qwen2-MoE scales the shared expert by sigmoid(gate_inp . x).
    pub gate_inp: Option<Vec<f32>>,
}

/// Per-expert biases (gpt-oss): `[n_expert][n_ff]` for gate and up, `[n_expert][n_embd]` for down.
pub struct ExpertBias {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// Gemma 4's mixture of experts: a dense MLP and the routed experts side by side, each
/// with its own norms, and a router that reads the unweighted, scaled hidden state.
pub struct MoeNorms {
    /// Norm of the routed experts' input (the dense MLP's is the layer's `ffn_norm`).
    pub pre_experts: Vec<f32>,
    /// Norms of the dense MLP's output and of the experts' output.
    pub post_shared: Vec<f32>,
    pub post_experts: Vec<f32>,
    /// Per input dimension, applied with `1/sqrt(n_embd)` to the RMS-normalized router input.
    pub router_scale: Vec<f32>,
}

/// Routed experts held in memory: gate, up and down for all experts. When gate and up share
/// one tensor (`gate_up_exps`), an expert's gate rows come first, then its up rows.
pub struct Resident {
    pub gate_up: Option<Tensor>,
    pub gate: Option<Tensor>,
    pub up: Option<Tensor>,
    pub down: Tensor,
}

pub enum Ffn {
    Dense {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
    },
    Moe {
        router: Tensor,
        /// Added to the router's scores (gpt-oss).
        router_b: Option<Vec<f32>>,
        shared: Option<SharedExpert>,
        layout: ExpertLayout,
        /// Present when the experts are held in memory.
        resident: Option<Resident>,
        bias: Option<ExpertBias>,
        /// Multiplies each expert's output (Gemma 4's `ffn_down_exps.scale`).
        exp_scale: Option<Vec<f32>>,
        norms: Option<MoeNorms>,
    },
}

/// Softmax attention over the KV cache.
pub struct Attn {
    /// Queries; with [`crate::config::Config::q_gate`], a query then an output gate per head.
    pub wq: Tensor,
    /// Keys and values; none in a layer that reads another layer's KV (Gemma 4), and no
    /// value matrix where the values are the keys before their norm and rope (Gemma 4).
    pub wk: Option<Tensor>,
    pub wv: Option<Tensor>,
    pub wo: Tensor,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub bo: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// A learned logit per query head that joins each softmax (gpt-oss).
    pub sinks: Option<Vec<f32>>,
    /// Gate on the attention output, `out * sigmoid(gate . x)` (Muse Glimmer).
    pub gate: Option<Tensor>,
}

/// Gated DeltaNet: linear attention with a recurrent state per sequence (Qwen3.5).
pub struct DeltaNet {
    /// Q, K and V before the convolution (`2 * key_dim + d_inner` rows).
    pub wqkv: Tensor,
    /// The output gate z (`d_inner` rows).
    pub wz: Tensor,
    /// One row per value head each.
    pub wbeta: Tensor,
    pub walpha: Tensor,
    /// Convolution taps, `[tap][channel]`, oldest input first.
    pub conv: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)` per value head.
    pub a: Vec<f32>,
    /// RMS norm weights of a value head's output.
    pub norm: Vec<f32>,
    pub wout: Tensor,
}

/// What mixes information across positions in a layer.
pub enum Mixer {
    Attn(Attn),
    Delta(DeltaNet),
}

/// A layer's share of the per-layer token embeddings (Gemma 4 E2B and E4B).
pub struct LayerEmbedding {
    /// Hidden state to the layer's slice width, through GELU, times the token's slice.
    pub gate: Tensor,
    /// Back to the hidden width, then the norm, added to the hidden state.
    pub proj: Tensor,
    pub post_norm: Vec<f32>,
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub mixer: Mixer,
    /// Norm of the attention output before the residual add (Gemma 3).
    pub attn_post_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    /// Norm of the feed-forward output before the residual add (Gemma 3).
    pub ffn_post_norm: Option<Vec<f32>>,
    pub ffn: Ffn,
    pub per_layer: Option<LayerEmbedding>,
    /// Multiplies the layer's output (Gemma 4's `layer_output_scale`).
    pub out_scale: Option<f32>,
}

/// A table read one row at a time: mapped, or left on disk.
pub enum RowTable {
    Mapped(Tensor),
    OnDisk { file: std::fs::File, offset: u64, ty: GgmlType, row_bytes: usize, rows: usize },
}

impl RowTable {
    /// Row `i`'s bytes into `buf`.
    pub fn read_row(&self, i: usize, buf: &mut Vec<u8>) -> Result<()> {
        match self {
            RowTable::Mapped(t) => {
                let rb = t.ty.row_bytes(t.cols()).ok_or_else(|| Error::Format("bad table row".into()))?;
                let src =
                    t.data().get(i * rb..(i + 1) * rb).ok_or_else(|| Error::Format("row outside the table".into()))?;
                buf.clear();
                buf.extend_from_slice(src);
            }
            RowTable::OnDisk { file, offset, row_bytes, rows, .. } => {
                if i >= *rows {
                    return Err(Error::Format("row outside the table".into()));
                }
                buf.resize(*row_bytes, 0);
                let file_offset = offset + (i * row_bytes) as u64;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    file.read_exact_at(buf, file_offset)?;
                }
                #[cfg(windows)]
                {
                    use std::os::windows::fs::FileExt;
                    let mut done = 0;
                    while done < buf.len() {
                        match file.seek_read(&mut buf[done..], file_offset + done as u64) {
                            Ok(0) => return Err(Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"))),
                            Ok(n) => done += n,
                            Err(e) => return Err(Error::Io(e)),
                        }
                    }
                }
                #[cfg(not(any(unix, windows)))]
                return Err(Error::Format("positioned file reads not supported on this platform".into()));
            }
        }
        Ok(())
    }
    pub fn ty(&self) -> GgmlType {
        match self {
            RowTable::Mapped(t) => t.ty,
            RowTable::OnDisk { ty, .. } => *ty,
        }
    }
}

/// Gemma 4 E2B and E4B: each token also looks up a slice of a large table for every layer
/// (read from disk, one row per token), mixed with a projection of its embedding.
pub struct PerLayerInputs {
    /// `[vocab][n_layer * width]`.
    pub table: RowTable,
    pub model_proj: Tensor,
    pub proj_norm: Vec<f32>,
}

pub struct Weights {
    pub token_embd: Tensor,
    pub output_norm: Vec<f32>,
    pub output: Tensor,
    /// A classifier head (rerankers): scores from the pooled state.
    pub cls_out: Option<Tensor>,
    pub cls_out_b: Option<Vec<f32>>,
    /// Per-frequency divisors (Llama 3.1 rope_freqs, Phi-3 LongRoPE long/short factors).
    pub rope_freqs: Option<Vec<f32>>,
    pub rope_long: Option<Vec<f32>>,
    pub rope_short: Option<Vec<f32>>,
    pub per_layer_inputs: Option<PerLayerInputs>,
    pub layers: Vec<Layer>,
    /// Bytes of weights held in memory (trunk, plus experts when resident).
    pub resident_bytes: u64,
    /// Bytes of routed experts in the file.
    pub expert_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum LoadMode {
    /// Map the files; the OS page cache decides what stays in memory (like llama.cpp).
    Mmap,
    /// Read everything into private memory.
    Ram,
    /// Read the trunk into private memory; stream routed experts through the expert cache.
    Stream,
}

/// Where each layer's routed experts sit in the file (`None` for layers without experts).
pub fn expert_layouts(g: &Gguf, cfg: &Config) -> Result<Vec<Option<ExpertLayout>>> {
    let part = |name: &str, rows: usize, cols: usize| -> Result<ExpertPart> {
        let t = g.tensor(name).ok_or_else(|| Error::Format(format!("missing {name}")))?;
        if t.shape.len() != 3 || t.shape[0] as usize != cols || t.shape[1] as usize != rows {
            return Err(Error::Format(format!("{name} has shape {:?}, expected [{cols}, {rows}, n_expert]", t.shape)));
        }
        let bytes = (t.nbytes / t.shape[2]) as usize;
        Ok(ExpertPart { ty: t.ty, rows, cols, file: t.file, offset: t.offset, bytes, stride: bytes })
    };
    let (d, ff) = (cfg.n_embd, cfg.n_ff_exp.max(1));
    (0..cfg.n_layer)
        .map(|i| {
            let n = |s: &str| format!("blk.{i}.{s}");
            let (gate, up) = if g.tensor(&n("ffn_gate_up_exps.weight")).is_some() {
                // one tensor: each expert's gate rows, then its up rows
                let both = part(&n("ffn_gate_up_exps.weight"), 2 * ff, d)?;
                let half = both.bytes / 2;
                let gate = ExpertPart { rows: ff, bytes: half, stride: both.bytes, ..both.clone() };
                let up = ExpertPart { offset: both.offset + half as u64, ..gate.clone() };
                (gate, up)
            } else if g.tensor(&n("ffn_gate_exps.weight")).is_some() {
                (part(&n("ffn_gate_exps.weight"), ff, d)?, part(&n("ffn_up_exps.weight"), ff, d)?)
            } else {
                return Ok(None);
            };
            Ok(Some(ExpertLayout { gate, up, down: part(&n("ffn_down_exps.weight"), d, ff)? }))
        })
        .collect()
}

/// Routed-expert weight matrices (streamed in [`LoadMode::Stream`]); their biases are small
/// and stay with the trunk.
pub fn is_expert_tensor(name: &str) -> bool {
    name.contains("_exps.") && name.ends_with(".weight")
}

/// Tensors read from disk a row at a time in every mode but [`LoadMode::Mmap`]: Gemma 4's
/// per-layer token embeddings (gigabytes, of which a token needs a few kilobytes).
pub const ROW_TABLE: &str = "per_layer_token_embd.weight";

/// Total bytes of the tensors that stay in memory in [`LoadMode::Stream`].
pub fn trunk_bytes(g: &Gguf) -> u64 {
    g.tensors
        .iter()
        .filter(|t| !is_expert_tensor(&t.name) && t.name != ROW_TABLE)
        .map(|t| (t.nbytes + 63) / 64 * 64)
        .sum()
}

pub fn expert_bytes(g: &Gguf) -> u64 {
    g.tensors.iter().filter(|t| is_expert_tensor(&t.name)).map(|t| t.nbytes).sum()
}

fn map_file(path: &std::path::Path) -> Result<Buffer> {
    let f = std::fs::File::open(path)?;
    let len = f.metadata()?.len() as usize;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: read-only shared mapping of a regular file.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            return Err(Error::Io(std::io::Error::last_os_error()));
        }
        return Ok(Buffer::Map { ptr: p as *mut u8, len });
    }
    // Windows: load the whole file into an aligned heap buffer instead of mmap.
    // A proper CreateFileMapping implementation is a future improvement.
    #[cfg(not(unix))]
    {
        use std::io::Read;
        let mut buf = AlignedBuf::new(len, 64);
        let mut f = f;
        f.read_exact(buf.as_mut_slice())?;
        return Ok(Buffer::Heap(buf));
    }
}

struct Loader<'a> {
    g: &'a Gguf,
    mode: LoadMode,
    maps: Vec<Arc<Buffer>>,
    arena: Option<Arc<Buffer>>,
    arena_off: std::collections::HashMap<String, usize>,
    packed: std::collections::HashSet<String>,
}

/// Whether a loaded tensor is laid out for this CPU's kernels: matrices (and stacks of
/// expert matrices) in a format with packed kernels, rows in whole groups of 16, and that
/// are only ever read as matrices or by row (TUBALI_NO_PACK=1 keeps everything as stored).
fn packable(t: &TensorInfo) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("TUBALI_NO_PACK").is_some()) {
        return false;
    }
    let rows = t.shape.get(1).copied().unwrap_or(0) as usize;
    (t.shape.len() == 2 || t.shape.len() == 3)
        && t.name.ends_with(".weight")
        && tubali_core::quant::can_pack(t.ty, rows)
}

impl<'a> Loader<'a> {
    fn new(g: &'a Gguf, mode: LoadMode, progress: &dyn Fn(u64, u64)) -> Result<Loader<'a>> {
        let mut l = Loader {
            g,
            mode,
            maps: Vec::new(),
            arena: None,
            arena_off: Default::default(),
            packed: Default::default(),
        };
        match mode {
            LoadMode::Mmap => {
                for p in &g.paths {
                    l.maps.push(Arc::new(map_file(p)?));
                }
            }
            LoadMode::Ram | LoadMode::Stream => {
                let wanted: Vec<&TensorInfo> = g
                    .tensors
                    .iter()
                    .filter(|t| (mode == LoadMode::Ram || !is_expert_tensor(&t.name)) && t.name != ROW_TABLE)
                    .collect();
                let mut total = 0usize;
                for t in &wanted {
                    l.arena_off.insert(t.name.clone(), total);
                    total += (t.nbytes as usize + 63) / 64 * 64;
                }
                let mut arena = AlignedBuf::new(total, 4096);
                let files: Vec<DirectFile> =
                    g.paths.iter().map(|p| DirectFile::open(p, false)).collect::<std::io::Result<_>>()?;
                let mut done = 0u64;
                for t in &wanted {
                    let off = l.arena_off[&t.name];
                    let dst = &mut arena.as_mut_slice()[off..off + t.nbytes as usize];
                    let mut got = 0usize;
                    while got < dst.len() {
                        let step = (dst.len() - got).min(64 << 20);
                        let n = files[t.file].read_at(&mut dst[got..got + step], t.offset + got as u64)?;
                        if n == 0 {
                            return Err(Error::Format(format!("{} ends early", t.name)));
                        }
                        got += n;
                        done += n as u64;
                        progress(done, total as u64);
                    }
                    if packable(t) {
                        let cols = t.shape[0] as usize;
                        let rows = t.shape[1] as usize;
                        let per = t.ty.row_bytes(cols).unwrap_or(0) * rows;
                        if per > 0 {
                            for m in dst.chunks_exact_mut(per) {
                                tubali_core::quant::pack_rows(t.ty, m, rows, cols)?;
                            }
                            l.packed.insert(t.name.clone());
                        }
                    }
                }
                l.arena = Some(Arc::new(Buffer::Heap(arena)));
            }
        }
        Ok(l)
    }

    fn info(&self, name: &str) -> Option<&'a TensorInfo> {
        self.g.tensor(name)
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        self.opt(name)?.ok_or_else(|| Error::Format(format!("missing tensor {name}")))
    }

    fn opt(&self, name: &str) -> Result<Option<Tensor>> {
        let Some(t) = self.info(name) else { return Ok(None) };
        let (buf, off) = match self.mode {
            LoadMode::Mmap => (self.maps[t.file].clone(), t.offset as usize),
            _ => {
                let Some(&off) = self.arena_off.get(name) else {
                    return Err(Error::Format(format!("{name} was not loaded")));
                };
                (self.arena.clone().unwrap(), off)
            }
        };
        Ok(Some(Tensor {
            name: name.to_string(),
            ty: t.ty,
            shape: t.shape.iter().map(|&d| d as usize).collect(),
            buf,
            off,
            len: t.nbytes as usize,
            packed: self.packed.contains(name),
        }))
    }

    fn vec(&self, name: &str) -> Result<Option<Vec<f32>>> {
        match self.opt(name)? {
            Some(t) => Ok(Some(t.to_f32()?)),
            None => Ok(None),
        }
    }
}

pub fn load(g: &Gguf, cfg: &Config, mode: LoadMode, progress: &dyn Fn(u64, u64)) -> Result<Weights> {
    for t in &g.tensors {
        if !tubali_core::quant::is_supported(t.ty) && !t.name.starts_with("token_embd") {
            return Err(Error::Unsupported(format!(
                "tensor {} is {} ({})",
                t.name, t.ty, "re-quantize the model to Q4_K_M, Q5_K_M, Q6_K, Q8_0 or Q4_0"
            )));
        }
    }
    let l = Loader::new(g, mode, progress)?;
    let layouts = expert_layouts(g, cfg)?;
    let token_embd = l.get("token_embd.weight")?;
    if token_embd.cols() != cfg.n_embd {
        return Err(Error::Format("token embedding width does not match the model".into()));
    }
    let output = match l.opt("output.weight")? {
        Some(t) => t,
        None => token_embd.clone(),
    };
    let output_norm = l.vec("output_norm.weight")?.ok_or_else(|| Error::Format("missing output_norm".into()))?;
    let cls_out = l.opt("cls.output.weight")?;
    let cls_out_b = l.vec("cls.output.bias")?;
    let rope_freqs = l.vec("rope_freqs.weight")?;
    let rope_long = l.vec("rope_factors_long.weight")?;
    let rope_short = l.vec("rope_factors_short.weight")?;
    let gpt_oss = cfg.arch == "gpt-oss";
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for i in 0..cfg.n_layer {
        let n = |s: &str| format!("blk.{i}.{s}");
        let attn_norm =
            l.vec(&n("attn_norm.weight"))?.ok_or_else(|| Error::Format(format!("missing blk.{i}.attn_norm")))?;
        // gpt-oss names its pre-feed-forward norm "post_attention_norm" (attn_post_norm in ggml)
        let (ffn_norm, attn_post_norm) = if gpt_oss {
            (l.vec(&n("post_attention_norm.weight"))?, None)
        } else {
            (
                l.vec(&n("ffn_norm.weight"))?.or(match cfg.arch.as_str() {
                    "gemma3" | "gemma4" | "muse-glimmer" => None,
                    _ => l.vec(&n("post_attention_norm.weight"))?,
                }),
                if matches!(cfg.arch.as_str(), "gemma3" | "gemma4" | "muse-glimmer") {
                    l.vec(&n("post_attention_norm.weight"))?
                } else {
                    None
                },
            )
        };
        let ffn_norm = ffn_norm.ok_or_else(|| Error::Format(format!("missing blk.{i}.ffn_norm")))?;
        let ffn = if l.info(&n("ffn_gate_inp.weight")).is_some() {
            let router = l.get(&n("ffn_gate_inp.weight"))?;
            let ff = cfg.n_ff_exp.max(1);
            let fused = l.info(&n("ffn_gate_up_exps.weight")).is_some();
            let layout =
                layouts[i].clone().ok_or_else(|| Error::Format(format!("blk.{i} has a router but no experts")))?;
            let shared = match l.opt(&n("ffn_gate_shexp.weight"))? {
                Some(gate) => Some(SharedExpert {
                    gate,
                    up: l.get(&n("ffn_up_shexp.weight"))?,
                    down: l.get(&n("ffn_down_shexp.weight"))?,
                    gate_inp: l.vec(&n("ffn_gate_inp_shexp.weight"))?,
                }),
                // Gemma 4: the dense MLP runs beside the experts
                None if cfg.arch == "gemma4" => Some(SharedExpert {
                    gate: l.get(&n("ffn_gate.weight"))?,
                    up: l.get(&n("ffn_up.weight"))?,
                    down: l.get(&n("ffn_down.weight"))?,
                    gate_inp: None,
                }),
                None => None,
            };
            let resident = if mode == LoadMode::Stream {
                None
            } else if fused {
                Some(Resident {
                    gate_up: Some(l.get(&n("ffn_gate_up_exps.weight"))?),
                    gate: None,
                    up: None,
                    down: l.get(&n("ffn_down_exps.weight"))?,
                })
            } else {
                Some(Resident {
                    gate_up: None,
                    gate: Some(l.get(&n("ffn_gate_exps.weight"))?),
                    up: Some(l.get(&n("ffn_up_exps.weight"))?),
                    down: l.get(&n("ffn_down_exps.weight"))?,
                })
            };
            let exp_scale = l.vec(&n("ffn_down_exps.scale"))?;
            if exp_scale.as_ref().is_some_and(|v| v.len() != cfg.n_expert) {
                return Err(Error::Format(format!("blk.{i}.ffn_down_exps.scale has the wrong size")));
            }
            let norms = match l.vec(&n("pre_ffw_norm_2.weight"))? {
                Some(pre_experts) => Some(MoeNorms {
                    pre_experts,
                    post_shared: l
                        .vec(&n("post_ffw_norm_1.weight"))?
                        .ok_or_else(|| Error::Format(format!("missing blk.{i}.post_ffw_norm_1")))?,
                    post_experts: l
                        .vec(&n("post_ffw_norm_2.weight"))?
                        .ok_or_else(|| Error::Format(format!("missing blk.{i}.post_ffw_norm_2")))?,
                    router_scale: l
                        .vec(&n("ffn_gate_inp.scale"))?
                        .ok_or_else(|| Error::Format(format!("missing blk.{i}.ffn_gate_inp.scale")))?,
                }),
                None => None,
            };
            let bias = match (
                l.vec(&n("ffn_gate_exps.bias"))?,
                l.vec(&n("ffn_up_exps.bias"))?,
                l.vec(&n("ffn_down_exps.bias"))?,
            ) {
                (None, None, None) => None,
                (g, u, dn) => {
                    let ne = cfg.n_expert;
                    let fill = |v: Option<Vec<f32>>, len: usize| -> Result<Vec<f32>> {
                        let v = v.unwrap_or_else(|| vec![0.0; len]);
                        if v.len() != len {
                            return Err(Error::Format(format!(
                                "blk.{i} expert bias has {} values, not {len}",
                                v.len()
                            )));
                        }
                        Ok(v)
                    };
                    Some(ExpertBias {
                        gate: fill(g, ne * ff)?,
                        up: fill(u, ne * ff)?,
                        down: fill(dn, ne * cfg.n_embd)?,
                    })
                }
            };
            Ffn::Moe {
                router,
                router_b: l.vec(&n("ffn_gate_inp.bias"))?,
                shared,
                layout,
                resident,
                bias,
                exp_scale,
                norms,
            }
        } else {
            match l.opt(&n("ffn_gate.weight"))? {
                Some(gate) => Ffn::Dense { gate, up: l.get(&n("ffn_up.weight"))?, down: l.get(&n("ffn_down.weight"))? },
                None => {
                    // Phi-3: gate and up stacked in one matrix, gate first
                    let up2 = l.get(&n("ffn_up.weight"))?;
                    let ff = up2.rows() / 2;
                    Ffn::Dense {
                        gate: up2.rows_view(0, ff, &n("ffn_gate.weight"))?,
                        up: up2.rows_view(ff, ff, &n("ffn_up.weight"))?,
                        down: l.get(&n("ffn_down.weight"))?,
                    }
                }
            }
        };
        let mixer = if cfg.is_recurrent(i) {
            Mixer::Delta(load_delta(&l, cfg, i)?)
        } else {
            let hd = cfg.hd_of(i);
            let nq = cfg.heads_of(i) * hd * if cfg.q_gate { 2 } else { 1 };
            let (nk, nv) = (cfg.kv_heads_of(i) * hd, cfg.kv_heads_of(i) * cfg.hdv_of(i));
            Mixer::Attn(load_attn(&l, cfg, i, nq, nk, nv)?)
        };
        let per_layer = match l.opt(&n("inp_gate.weight"))? {
            Some(gate) => Some(LayerEmbedding {
                gate,
                proj: l.get(&n("proj.weight"))?,
                post_norm: l
                    .vec(&n("post_norm.weight"))?
                    .ok_or_else(|| Error::Format(format!("missing blk.{i}.post_norm")))?,
            }),
            None => None,
        };
        let out_scale = match l.vec(&n("layer_output_scale.weight"))? {
            Some(v) if v.len() == 1 => Some(v[0]),
            Some(_) => return Err(Error::Format(format!("blk.{i}.layer_output_scale is not one value"))),
            None => None,
        };
        layers.push(Layer {
            attn_norm,
            mixer,
            attn_post_norm,
            ffn_norm,
            ffn_post_norm: l.vec(&n("post_ffw_norm.weight"))?,
            ffn,
            per_layer,
            out_scale,
        });
    }
    let per_layer_inputs = if cfg.n_embd_per_layer > 0 {
        let info = l.info(ROW_TABLE).ok_or_else(|| Error::Format(format!("missing {ROW_TABLE}")))?;
        let cols = info.shape[0] as usize;
        if cols != cfg.n_embd_per_layer * cfg.n_layer {
            return Err(Error::Format("per_layer_token_embd does not fit the layers".into()));
        }
        let table = match mode {
            LoadMode::Mmap => RowTable::Mapped(l.get(ROW_TABLE)?),
            _ => RowTable::OnDisk {
                file: std::fs::File::open(&g.paths[info.file])?,
                offset: info.offset,
                ty: info.ty,
                row_bytes: info
                    .ty
                    .row_bytes(cols)
                    .ok_or_else(|| Error::Format("bad per-layer embedding row".into()))?,
                rows: info.shape.get(1).copied().unwrap_or(0) as usize,
            },
        };
        Some(PerLayerInputs {
            table,
            model_proj: l.get("per_layer_model_proj.weight")?,
            proj_norm: l
                .vec("per_layer_proj_norm.weight")?
                .ok_or_else(|| Error::Format("missing per_layer_proj_norm".into()))?,
        })
    } else {
        None
    };
    let resident_bytes = match mode {
        LoadMode::Mmap => 0,
        LoadMode::Ram => g.tensors.iter().filter(|t| t.name != ROW_TABLE).map(|t| t.nbytes).sum(),
        LoadMode::Stream => trunk_bytes(g),
    };
    Ok(Weights {
        token_embd,
        output_norm,
        output,
        cls_out,
        cls_out_b,
        rope_freqs,
        rope_long,
        rope_short,
        per_layer_inputs,
        layers,
        resident_bytes,
        expert_bytes: expert_bytes(g),
    })
}

fn load_attn(l: &Loader, cfg: &Config, i: usize, nq: usize, nk: usize, nv: usize) -> Result<Attn> {
    let n = |s: &str| format!("blk.{i}.{s}");
    // Q, K and V: separate, or stacked in one matrix (Phi-3)
    let (wq, wk, wv, bq, bk, bv) = match l.opt(&n("attn_qkv.weight"))? {
        Some(qkv) => {
            if qkv.rows() != nq + nk + nv {
                return Err(Error::Format(format!("blk.{i}.attn_qkv has {} rows, not {}", qkv.rows(), nq + nk + nv)));
            }
            let (bq, bk, bv) = match l.vec(&n("attn_qkv.bias"))? {
                Some(b) => (Some(b[..nq].to_vec()), Some(b[nq..nq + nk].to_vec()), Some(b[nq + nk..].to_vec())),
                None => (l.vec(&n("attn_q.bias"))?, l.vec(&n("attn_k.bias"))?, l.vec(&n("attn_v.bias"))?),
            };
            (
                qkv.rows_view(0, nq, &n("attn_q.weight"))?,
                Some(qkv.rows_view(nq, nk, &n("attn_k.weight"))?),
                Some(qkv.rows_view(nq + nk, nv, &n("attn_v.weight"))?),
                bq,
                bk,
                bv,
            )
        }
        None => (
            l.get(&n("attn_q.weight"))?,
            // a layer reading another's KV needs no keys or values of its own
            if cfg.has_kv(i) { Some(l.get(&n("attn_k.weight"))?) } else { None },
            if cfg.has_kv(i) { l.opt(&n("attn_v.weight"))? } else { None },
            l.vec(&n("attn_q.bias"))?,
            l.vec(&n("attn_k.bias"))?,
            l.vec(&n("attn_v.bias"))?,
        ),
    };
    if wv.is_none() && wk.is_some() && cfg.arch != "gemma4" {
        return Err(Error::Format(format!("missing tensor blk.{i}.attn_v.weight")));
    }
    let sinks = l.vec(&n("attn_sinks.weight"))?;
    if sinks.as_ref().is_some_and(|s| s.len() != cfg.n_head) {
        return Err(Error::Format(format!("blk.{i}.attn_sinks does not have one value per head")));
    }
    if wq.rows() != nq {
        return Err(Error::Format(format!("blk.{i}.attn_q has {} rows, not {nq}", wq.rows())));
    }
    Ok(Attn {
        wq,
        wk,
        wv,
        wo: l.get(&n("attn_output.weight"))?,
        bq,
        bk,
        bv,
        bo: l.vec(&n("attn_output.bias"))?,
        q_norm: l.vec(&n("attn_q_norm.weight"))?,
        k_norm: l.vec(&n("attn_k_norm.weight"))?,
        sinks,
        gate: if cfg.q_gate { None } else { l.opt(&n("attn_gate.weight"))? },
    })
}

/// A Gated DeltaNet layer: Q, K, V and the gate z come fused in one matrix or as two,
/// beta and alpha likewise.
fn load_delta(l: &Loader, cfg: &Config, i: usize) -> Result<DeltaNet> {
    let n = |s: &str| format!("blk.{i}.{s}");
    let ss = cfg.ssm.as_ref().ok_or_else(|| Error::Format("linear-attention layer without its sizes".into()))?;
    let (cd, vd, nvh) = (ss.conv_dim(), ss.d_inner, ss.n_v_heads);
    let (wqkv, wz) = match l.opt(&n("attn_qkv_gate.weight"))? {
        Some(t) => {
            if t.rows() != cd + vd {
                return Err(Error::Format(format!("blk.{i}.attn_qkv_gate has {} rows, not {}", t.rows(), cd + vd)));
            }
            (t.rows_view(0, cd, &n("attn_qkv.weight"))?, t.rows_view(cd, vd, &n("attn_gate.weight"))?)
        }
        None => (l.get(&n("attn_qkv.weight"))?, l.get(&n("attn_gate.weight"))?),
    };
    let (wbeta, walpha) = match l.opt(&n("ssm_beta_alpha.weight"))? {
        Some(t) => {
            if t.rows() != 2 * nvh {
                return Err(Error::Format(format!("blk.{i}.ssm_beta_alpha has {} rows, not {}", t.rows(), 2 * nvh)));
            }
            (t.rows_view(0, nvh, &n("ssm_beta.weight"))?, t.rows_view(nvh, nvh, &n("ssm_alpha.weight"))?)
        }
        None => (l.get(&n("ssm_beta.weight"))?, l.get(&n("ssm_alpha.weight"))?),
    };
    let need = |name: String, len: usize| -> Result<Vec<f32>> {
        let v = l.vec(&name)?.ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
        if v.len() != len {
            return Err(Error::Format(format!("{name} has {} values, not {len}", v.len())));
        }
        Ok(v)
    };
    let check = |t: &Tensor, rows: usize, cols: usize| -> Result<()> {
        if t.rows() != rows || t.cols() != cols {
            return Err(Error::Format(format!("{} is {}x{}, not {rows}x{cols}", t.name, t.rows(), t.cols())));
        }
        Ok(())
    };
    check(&wqkv, cd, cfg.n_embd)?;
    check(&wz, vd, cfg.n_embd)?;
    check(&wbeta, nvh, cfg.n_embd)?;
    check(&walpha, nvh, cfg.n_embd)?;
    let wout = l.get(&n("ssm_out.weight"))?;
    check(&wout, cfg.n_embd, vd)?;
    // the file keeps each channel's taps together; the convolution reads a tap's channels
    let taps = need(n("ssm_conv1d.weight"), cd * ss.d_conv)?;
    let mut conv = vec![0f32; cd * ss.d_conv];
    for c in 0..cd {
        for k in 0..ss.d_conv {
            conv[k * cd + c] = taps[c * ss.d_conv + k];
        }
    }
    Ok(DeltaNet {
        wqkv,
        wz,
        wbeta,
        walpha,
        conv,
        dt_bias: need(n("ssm_dt.bias"), nvh)?,
        a: need(n("ssm_a"), nvh)?,
        norm: need(n("ssm_norm.weight"), ss.head_v_dim())?,
        wout,
    })
}
