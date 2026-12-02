//! STAND-IN, replaced by the full implementation at merge.
//!
//! Same public API as the real GGUF reader: header, metadata and tensor infos are
//! parsed for real, but `dequantize` only knows F32, F16, BF16 and Q8_0.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            GgufValue::U8(v) => *v as u64,
            GgufValue::U16(v) => *v as u64,
            GgufValue::U32(v) => *v as u64,
            GgufValue::U64(v) => *v,
            GgufValue::I8(v) if *v >= 0 => *v as u64,
            GgufValue::I16(v) if *v >= 0 => *v as u64,
            GgufValue::I32(v) if *v >= 0 => *v as u64,
            GgufValue::I64(v) if *v >= 0 => *v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        Some(match self {
            GgufValue::F32(v) => *v as f64,
            GgufValue::F64(v) => *v,
            other => other.as_u64()? as f64,
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        if let GgufValue::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        if let GgufValue::Array(a) = self { Some(a) } else { None }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub offset: u64,
}

impl GgufTensor {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn n_bytes(&self) -> u64 {
        let (be, bb) = block_size(self.ty).unwrap_or((1, 1));
        self.n_elements() / be * bb
    }
}

pub struct Gguf {
    path: PathBuf,
    file: File,
    meta: Vec<(String, GgufValue)>,
    meta_idx: HashMap<String, usize>,
    tensors: Vec<GgufTensor>,
    tensor_idx: HashMap<String, usize>,
    data_start: u64,
}

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

fn rd<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn rd_u32(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(rd(r)?))
}
fn rd_u64(r: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(rd(r)?))
}
fn rd_str(r: &mut impl Read) -> io::Result<String> {
    let n = rd_u64(r)? as usize;
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|e| bad(e.to_string()))
}
fn rd_val(r: &mut impl Read, ty: u32) -> io::Result<GgufValue> {
    Ok(match ty {
        0 => GgufValue::U8(rd::<1>(r)?[0]),
        1 => GgufValue::I8(rd::<1>(r)?[0] as i8),
        2 => GgufValue::U16(u16::from_le_bytes(rd(r)?)),
        3 => GgufValue::I16(i16::from_le_bytes(rd(r)?)),
        4 => GgufValue::U32(rd_u32(r)?),
        5 => GgufValue::I32(i32::from_le_bytes(rd(r)?)),
        6 => GgufValue::F32(f32::from_le_bytes(rd(r)?)),
        7 => GgufValue::Bool(rd::<1>(r)?[0] != 0),
        8 => GgufValue::Str(rd_str(r)?),
        9 => {
            let et = rd_u32(r)?;
            let n = rd_u64(r)? as usize;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(rd_val(r, et)?);
            }
            GgufValue::Array(v)
        }
        10 => GgufValue::U64(rd_u64(r)?),
        11 => GgufValue::I64(i64::from_le_bytes(rd(r)?)),
        12 => GgufValue::F64(f64::from_le_bytes(rd(r)?)),
        t => return Err(bad(format!("gguf: value type {t}"))),
    })
}

/// Counts bytes read so the data section's start can be computed.
struct Counting<R> {
    inner: R,
    n: u64,
}
impl<R: Read> Read for Counting<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let k = self.inner.read(buf)?;
        self.n += k as u64;
        Ok(k)
    }
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Gguf> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mut r = Counting { inner: BufReader::with_capacity(1 << 20, file.try_clone()?), n: 0 };
        let r = &mut r;
        if &rd::<4>(r)? != b"GGUF" {
            return Err(bad("not a GGUF file"));
        }
        let ver = rd_u32(r)?;
        if ver < 2 {
            return Err(bad(format!("GGUF version {ver}")));
        }
        let nt = rd_u64(r)? as usize;
        let nk = rd_u64(r)? as usize;
        let mut meta = Vec::with_capacity(nk);
        let mut meta_idx = HashMap::new();
        for _ in 0..nk {
            let k = rd_str(r)?;
            let ty = rd_u32(r)?;
            let v = rd_val(r, ty)?;
            meta_idx.insert(k.clone(), meta.len());
            meta.push((k, v));
        }
        let mut tensors = Vec::with_capacity(nt);
        let mut tensor_idx = HashMap::new();
        for _ in 0..nt {
            let name = rd_str(r)?;
            let nd = rd_u32(r)? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(rd_u64(r)?);
            }
            let ty = rd_u32(r)?;
            let offset = rd_u64(r)?;
            tensor_idx.insert(name.clone(), tensors.len());
            tensors.push(GgufTensor { name, dims, ty, offset });
        }
        let align = meta_idx.get("general.alignment").and_then(|&i| meta[i].1.as_u64()).unwrap_or(32);
        let consumed = r.n;
        let data_start = consumed.div_ceil(align) * align;
        Ok(Gguf { path, file, meta, meta_idx, tensors, tensor_idx, data_start })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn meta(&self, k: &str) -> Option<&GgufValue> {
        self.meta_idx.get(k).map(|&i| &self.meta[i].1)
    }
    pub fn metadata(&self) -> &[(String, GgufValue)] {
        &self.meta
    }
    pub fn tensors(&self) -> &[GgufTensor] {
        &self.tensors
    }
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensor_idx.get(name).map(|&i| &self.tensors[i])
    }

    fn need(&self, name: &str) -> io::Result<&GgufTensor> {
        self.tensor(name).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no gguf tensor '{name}'")))
    }

    pub fn read_raw(&self, name: &str) -> io::Result<Vec<u8>> {
        let t = self.need(name)?;
        let mut b = vec![0u8; t.n_bytes() as usize];
        self.file.read_exact_at(&mut b, self.data_start + t.offset)?;
        Ok(b)
    }

    pub fn read_f32(&self, name: &str) -> io::Result<Vec<f32>> {
        let t = self.need(name)?;
        dequantize(t.ty, &self.read_raw(name)?, t.n_elements() as usize)
    }

    pub fn read_f32_range(&self, name: &str, start: u64, count: u64) -> io::Result<Vec<f32>> {
        let t = self.need(name)?;
        let (be, bb) = block_size(t.ty).ok_or_else(|| bad("unknown tensor type"))?;
        if start % be != 0 || count % be != 0 || start + count > t.n_elements() {
            return Err(bad(format!("{name}: range {start}+{count} not block-aligned or out of bounds")));
        }
        let mut b = vec![0u8; (count / be * bb) as usize];
        self.file.read_exact_at(&mut b, self.data_start + t.offset + start / be * bb)?;
        dequantize(t.ty, &b, count as usize)
    }
}

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        8 => "Q8_0",
        30 => "BF16",
        _ => "?",
    }
}

/// `(elements per block, bytes per block)`.
pub fn block_size(ty: u32) -> Option<(u64, u64)> {
    Some(match ty {
        0 => (1, 4),
        1 | 30 => (1, 2),
        8 => (32, 34),
        _ => return None,
    })
}

fn f16(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    let v = if e == 0 {
        (m as f32) * 2f32.powi(-24)
    } else if e == 31 {
        if m == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + m as f32 / 1024.0) * 2f32.powi(e - 15)
    };
    if s == 1 { -v } else { v }
}

pub fn dequantize(ty: u32, data: &[u8], n: usize) -> io::Result<Vec<f32>> {
    let (be, bb) = block_size(ty).ok_or_else(|| bad(format!("gguf type {ty} unsupported by the stand-in")))?;
    if data.len() as u64 != (n as u64 / be) * bb {
        return Err(bad("gguf: data length does not match element count"));
    }
    Ok(match ty {
        0 => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        1 => data.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect(),
        30 => data.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        8 => {
            let mut out = Vec::with_capacity(n);
            for blk in data.chunks_exact(34) {
                let d = f16(u16::from_le_bytes([blk[0], blk[1]]));
                out.extend(blk[2..].iter().map(|&q| q as i8 as f32 * d));
            }
            out
        }
        _ => unreachable!(),
    })
}
