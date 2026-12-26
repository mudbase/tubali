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
            // SAFETY: mapped by `map_file` with this length.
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
        QMat { ty: self.ty, rows: self.rows(), cols: self.cols(), data: self.data() }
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
    /// Bytes of one expert's matrix (also the distance between experts).
    pub bytes: usize,
}

impl ExpertPart {
    pub fn offset_of(&self, e: usize) -> u64 {
        self.offset + (e * self.bytes) as u64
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

pub enum Ffn {
    Dense {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
    },
    Moe {
        router: Tensor,
        shared: Option<SharedExpert>,
        layout: ExpertLayout,
        /// Present when the experts are held in memory: gate, up, down tensors for all experts.
        resident: Option<[Tensor; 3]>,
    },
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub bo: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub ffn: Ffn,
}

pub struct Weights {
    pub token_embd: Tensor,
    pub output_norm: Vec<f32>,
    pub output: Tensor,
    /// A classifier head (rerankers): scores from the pooled state.
    pub cls_out: Option<Tensor>,
    pub cls_out_b: Option<Vec<f32>>,
    pub rope_freqs: Option<Vec<f32>>,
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

pub fn is_expert_tensor(name: &str) -> bool {
    name.contains("_exps.")
}

/// Total bytes of the tensors that stay in memory in [`LoadMode::Stream`].
pub fn trunk_bytes(g: &Gguf) -> u64 {
    g.tensors.iter().filter(|t| !is_expert_tensor(&t.name)).map(|t| (t.nbytes + 63) / 64 * 64).sum()
}

pub fn expert_bytes(g: &Gguf) -> u64 {
    g.tensors.iter().filter(|t| is_expert_tensor(&t.name)).map(|t| t.nbytes).sum()
}

fn map_file(path: &std::path::Path) -> Result<Buffer> {
    let f = std::fs::File::open(path)?;
    let len = f.metadata()?.len() as usize;
    use std::os::unix::io::AsRawFd;
    // SAFETY: read-only shared mapping of a regular file.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
    if p == libc::MAP_FAILED {
        return Err(Error::Io(std::io::Error::last_os_error()));
    }
    Ok(Buffer::Map { ptr: p as *mut u8, len })
}

struct Loader<'a> {
    g: &'a Gguf,
    mode: LoadMode,
    maps: Vec<Arc<Buffer>>,
    arena: Option<Arc<Buffer>>,
    arena_off: std::collections::HashMap<String, usize>,
}

impl<'a> Loader<'a> {
    fn new(g: &'a Gguf, mode: LoadMode, progress: &dyn Fn(u64, u64)) -> Result<Loader<'a>> {
        let mut l = Loader { g, mode, maps: Vec::new(), arena: None, arena_off: Default::default() };
        match mode {
            LoadMode::Mmap => {
                for p in &g.paths {
                    l.maps.push(Arc::new(map_file(p)?));
                }
            }
            LoadMode::Ram | LoadMode::Stream => {
                let wanted: Vec<&TensorInfo> =
                    g.tensors.iter().filter(|t| mode == LoadMode::Ram || !is_expert_tensor(&t.name)).collect();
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
        }))
    }

    fn vec(&self, name: &str) -> Result<Option<Vec<f32>>> {
        match self.opt(name)? {
            Some(t) => Ok(Some(t.to_f32()?)),
            None => Ok(None),
        }
    }

    fn expert_part(&self, name: &str, rows: usize, cols: usize) -> Result<ExpertPart> {
        let t = self.info(name).ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
        if t.shape.len() != 3 || t.shape[0] as usize != cols || t.shape[1] as usize != rows {
            return Err(Error::Format(format!("{name} has shape {:?}, expected [{cols}, {rows}, n_expert]", t.shape)));
        }
        let bytes = t.nbytes as usize / t.shape[2] as usize;
        Ok(ExpertPart { ty: t.ty, rows, cols, file: t.file, offset: t.offset, bytes })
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
        if t.name.contains("gate_up_exps") {
            return Err(Error::Unsupported("merged gate_up expert tensors".into()));
        }
    }
    let l = Loader::new(g, mode, progress)?;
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
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for i in 0..cfg.n_layer {
        let n = |s: &str| format!("blk.{i}.{s}");
        let attn_norm =
            l.vec(&n("attn_norm.weight"))?.ok_or_else(|| Error::Format(format!("missing blk.{i}.attn_norm")))?;
        let ffn_norm = l
            .vec(&n("ffn_norm.weight"))?
            .or(l.vec(&n("post_attention_norm.weight"))?)
            .ok_or_else(|| Error::Format(format!("missing blk.{i}.ffn_norm")))?;
        let ffn = if l.info(&n("ffn_gate_inp.weight")).is_some() {
            let router = l.get(&n("ffn_gate_inp.weight"))?;
            let ff = cfg.n_ff_exp.max(1);
            let layout = ExpertLayout {
                gate: l.expert_part(&n("ffn_gate_exps.weight"), ff, cfg.n_embd)?,
                up: l.expert_part(&n("ffn_up_exps.weight"), ff, cfg.n_embd)?,
                down: l.expert_part(&n("ffn_down_exps.weight"), cfg.n_embd, ff)?,
            };
            let shared = match l.opt(&n("ffn_gate_shexp.weight"))? {
                Some(gate) => Some(SharedExpert {
                    gate,
                    up: l.get(&n("ffn_up_shexp.weight"))?,
                    down: l.get(&n("ffn_down_shexp.weight"))?,
                    gate_inp: l.vec(&n("ffn_gate_inp_shexp.weight"))?,
                }),
                None => None,
            };
            let resident = if mode == LoadMode::Stream {
                None
            } else {
                Some([
                    l.get(&n("ffn_gate_exps.weight"))?,
                    l.get(&n("ffn_up_exps.weight"))?,
                    l.get(&n("ffn_down_exps.weight"))?,
                ])
            };
            Ffn::Moe { router, shared, layout, resident }
        } else {
            Ffn::Dense {
                gate: l.get(&n("ffn_gate.weight"))?,
                up: l.get(&n("ffn_up.weight"))?,
                down: l.get(&n("ffn_down.weight"))?,
            }
        };
        layers.push(Layer {
            attn_norm,
            wq: l.get(&n("attn_q.weight"))?,
            wk: l.get(&n("attn_k.weight"))?,
            wv: l.get(&n("attn_v.weight"))?,
            wo: l.get(&n("attn_output.weight"))?,
            bq: l.vec(&n("attn_q.bias"))?,
            bk: l.vec(&n("attn_k.bias"))?,
            bv: l.vec(&n("attn_v.bias"))?,
            bo: l.vec(&n("attn_output.bias"))?,
            q_norm: l.vec(&n("attn_q_norm.weight"))?,
            k_norm: l.vec(&n("attn_k_norm.weight"))?,
            ffn_norm,
            ffn,
        });
    }
    let resident_bytes = match mode {
        LoadMode::Mmap => 0,
        LoadMode::Ram => g.tensors.iter().map(|t| t.nbytes).sum(),
        LoadMode::Stream => trunk_bytes(g),
    };
    Ok(Weights {
        token_embd,
        output_norm,
        output,
        cls_out,
        cls_out_b,
        rope_freqs,
        layers,
        resident_bytes,
        expert_bytes: expert_bytes(g),
    })
}
