//! A bounds-checked GGUF reader.
//!
//! Only the header (metadata and tensor table) is parsed here. Tensor data is read
//! later by whoever needs it, at the absolute offsets this module records, so a
//! model can be inspected without touching gigabytes of weights.

use crate::{Error, GgmlType, Result};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little endian
const MAX_STRING: u64 = 64 << 20;
const MAX_ARRAY: u64 = 1 << 28;
const MAX_TENSORS: u64 = 1 << 24;
const MAX_KV: u64 = 1 << 20;
const MAX_DIMS: u32 = 4;

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            Value::Bool(b) => Some(b as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::U8(v) => Some(v as i64),
            Value::U16(v) => Some(v as i64),
            Value::U32(v) => Some(v as i64),
            Value::U64(v) => i64::try_from(v).ok(),
            Value::I8(v) => Some(v as i64),
            Value::I16(v) => Some(v as i64),
            Value::I32(v) => Some(v as i64),
            Value::I64(v) => Some(v),
            Value::Bool(b) => Some(b as i64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => self.as_u64().map(|v| v != 0),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

/// One tensor's location and shape.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: `shape[0]` is the fastest-moving dimension (the row length).
    pub shape: Vec<u64>,
    pub ty: GgmlType,
    /// Index into [`Gguf::paths`].
    pub file: usize,
    /// Absolute byte offset in that file.
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.shape.iter().product()
    }
    /// Number of rows when the tensor is viewed as a matrix of `shape[0]`-long rows.
    pub fn n_rows(&self) -> u64 {
        self.shape.iter().skip(1).product()
    }
    pub fn row_len(&self) -> u64 {
        self.shape.first().copied().unwrap_or(1)
    }
}

/// A parsed GGUF model (one file or all shards of a split model).
#[derive(Debug)]
pub struct Gguf {
    pub paths: Vec<PathBuf>,
    pub file_sizes: Vec<u64>,
    pub version: u32,
    pub kv: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
}

struct Reader<R: Read> {
    r: R,
    pos: u64,
    len: u64,
}

impl<R: Read> Reader<R> {
    fn need(&self, n: u64) -> Result<()> {
        if self.pos.checked_add(n).map_or(true, |e| e > self.len) {
            return Err(Error::Format(format!("unexpected end of header at byte {}", self.pos)));
        }
        Ok(())
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.need(N as u64)?;
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > MAX_STRING {
            return Err(Error::Format(format!("string of {n} bytes is too long")));
        }
        self.need(n)?;
        let mut v = vec![0u8; n as usize];
        self.r.read_exact(&mut v)?;
        self.pos += n;
        // Token strings are not always valid UTF-8 (byte tokens); keep them lossless.
        match String::from_utf8(v) {
            Ok(s) => Ok(s),
            Err(e) => Ok(e.into_bytes().iter().map(|&b| b as char).collect()),
        }
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    return Err(Error::Format("arrays nested too deeply".into()));
                }
                let et = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ARRAY {
                    return Err(Error::Format(format!("array of {n} items is too long")));
                }
                // Every element takes at least one byte, so the file must hold that many.
                self.need(n)?;
                let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => return Err(Error::Format(format!("unknown metadata type {t}"))),
        })
    }
}

struct ParsedFile {
    version: u32,
    kv: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    file_size: u64,
}

fn parse_file(path: &Path, file_index: usize) -> Result<ParsedFile> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    let mut r = Reader { r: BufReader::with_capacity(1 << 20, f), pos: 0, len };
    let magic = r.u32()?;
    if magic != GGUF_MAGIC {
        return Err(Error::Format(format!("{} is not a GGUF file", path.display())));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(Error::Unsupported(format!("GGUF version {version}")));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    if n_tensors > MAX_TENSORS || n_kv > MAX_KV {
        return Err(Error::Format("tensor or metadata count is implausible".into()));
    }
    let mut kv = Vec::with_capacity(n_kv as usize);
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.u32()?;
        let v = r.value(ty, 0)?;
        kv.push((key, v));
    }
    let alignment = kv
        .iter()
        .find(|(k, _)| k == "general.alignment")
        .and_then(|(_, v)| v.as_u64())
        .unwrap_or(32);
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 1 << 20 {
        return Err(Error::Format(format!("bad alignment {alignment}")));
    }
    let mut raw = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()?;
        if nd == 0 || nd > MAX_DIMS {
            return Err(Error::Format(format!("tensor {name} has {nd} dimensions")));
        }
        let mut shape = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            let d = r.u64()?;
            if d == 0 || d > 1 << 40 {
                return Err(Error::Format(format!("tensor {name} has dimension {d}")));
            }
            shape.push(d);
        }
        while shape.len() > 1 && shape[shape.len() - 1] == 1 {
            shape.pop();
        }
        let tyv = r.u32()?;
        let ty = GgmlType::from_u32(tyv)
            .ok_or_else(|| Error::Unsupported(format!("tensor {name} uses unknown ggml type {tyv}")))?;
        let rel = r.u64()?;
        raw.push((name, shape, ty, rel));
    }
    let data_start = (r.pos + alignment - 1) / alignment * alignment;
    let mut tensors = Vec::with_capacity(raw.len());
    for (name, shape, ty, rel) in raw {
        let n: u64 = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or_else(|| {
            Error::Format(format!("tensor {name} is too large"))
        })?;
        if shape[0] % ty.block_size() as u64 != 0 {
            return Err(Error::Format(format!(
                "tensor {name}: row of {} is not a whole number of {} blocks",
                shape[0], ty
            )));
        }
        let nbytes = n / ty.block_size() as u64 * ty.type_size() as u64;
        let offset = data_start
            .checked_add(rel)
            .ok_or_else(|| Error::Format(format!("tensor {name} offset overflows")))?;
        if rel % alignment != 0 {
            return Err(Error::Format(format!("tensor {name} is not aligned")));
        }
        if offset.checked_add(nbytes).map_or(true, |e| e > len) {
            return Err(Error::Format(format!(
                "tensor {name} runs past the end of {} (is the download complete?)",
                path.display()
            )));
        }
        tensors.push(TensorInfo { name, shape, ty, file: file_index, offset, nbytes });
    }
    Ok(ParsedFile { version, kv, tensors, file_size: len })
}

/// Paths of every shard of a split model, given the first shard.
fn shard_paths(first: &Path, count: u32) -> Result<Vec<PathBuf>> {
    let name = first
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Error::Format("bad file name".into()))?;
    let marker = format!("-00001-of-{count:05}.gguf");
    let prefix = name.strip_suffix(&marker).ok_or_else(|| {
        Error::Format(format!("{name} is part of a split model; pass the -00001-of-{count:05}.gguf file"))
    })?;
    let dir = first.parent().unwrap_or(Path::new("."));
    Ok((1..=count).map(|i| dir.join(format!("{prefix}-{i:05}-of-{count:05}.gguf"))).collect())
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Gguf> {
        let path = path.as_ref();
        let first = parse_file(path, 0)?;
        let split_count = first
            .kv
            .iter()
            .find(|(k, _)| k == "split.count")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(1) as u32;
        let mut paths = vec![path.to_path_buf()];
        let mut file_sizes = vec![first.file_size];
        let version = first.version;
        let mut kv: BTreeMap<String, Value> = first.kv.into_iter().collect();
        let mut tensors = first.tensors;
        if split_count > 1 {
            if split_count > 1024 {
                return Err(Error::Format("too many shards".into()));
            }
            let all = shard_paths(path, split_count)?;
            for (i, p) in all.iter().enumerate().skip(1) {
                let part = parse_file(p, i)?;
                for (k, v) in part.kv {
                    kv.entry(k).or_insert(v);
                }
                tensors.extend(part.tensors);
                file_sizes.push(part.file_size);
            }
            paths = all;
        }
        let mut by_name = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            if by_name.insert(t.name.clone(), i).is_some() {
                return Err(Error::Format(format!("tensor {} appears twice", t.name)));
            }
        }
        Ok(Gguf { paths, file_sizes, version, kv, tensors, by_name })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.get(key)
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Value::as_f64)
    }
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Value::as_bool)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }
    pub fn get_arr(&self, key: &str) -> Option<&[Value]> {
        self.get(key).and_then(Value::as_arr)
    }
    /// The architecture name, for example `qwen3moe`.
    pub fn arch(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("unknown")
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }
    pub fn total_bytes(&self) -> u64 {
        self.file_sizes.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_garbage() {
        let dir = std::env::temp_dir().join(format!("tubali-gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bad.gguf");
        std::fs::write(&p, b"GGUF\x03\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff").unwrap();
        assert!(Gguf::open(&p).is_err());
        std::fs::write(&p, b"nope").unwrap();
        assert!(Gguf::open(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shard_names() {
        let p = shard_paths(Path::new("/m/Model-Q4-00001-of-00003.gguf"), 3).unwrap();
        assert_eq!(p[2], PathBuf::from("/m/Model-Q4-00003-of-00003.gguf"));
        assert!(shard_paths(Path::new("/m/Model-Q4-00002-of-00003.gguf"), 3).is_err());
    }
}
