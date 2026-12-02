//! GGUF reader: stand-in, replaced by the full implementation.
//!
//! Header, metadata and tensor-info parsing are real; `dequantize` handles
//! only F32, F16, BF16 and Q8_0.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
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
        match self {
            GgufValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensor {
    pub name: String,
    /// ggml order: `dims[0]` is the contiguous (fastest) axis.
    pub dims: Vec<u64>,
    pub ty: u32,
    /// Byte offset from the start of the tensor data section.
    pub offset: u64,
}

impl GgufTensor {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn n_bytes(&self) -> u64 {
        match block_size(self.ty) {
            Some((elems, bytes)) => self.n_elements() / elems * bytes,
            None => 0,
        }
    }
}

pub struct Gguf {
    path: PathBuf,
    file: File,
    meta: Vec<(String, GgufValue)>,
    tensors: Vec<GgufTensor>,
    index: HashMap<String, usize>,
    data_start: u64,
}

struct Rd<R: Read>(io::BufReader<R>, u64);

impl<R: Read> Rd<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.0.read_exact(&mut b)?;
        self.1 += N as u64;
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        if n > (1 << 28) {
            return Err(bad("string too long"));
        }
        let mut b = vec![0u8; n];
        self.0.read_exact(&mut b)?;
        self.1 += n as u64;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn value(&mut self, ty: u32) -> io::Result<GgufValue> {
        Ok(match ty {
            0 => GgufValue::U8(self.bytes::<1>()?[0]),
            1 => GgufValue::I8(self.bytes::<1>()?[0] as i8),
            2 => GgufValue::U16(u16::from_le_bytes(self.bytes()?)),
            3 => GgufValue::I16(i16::from_le_bytes(self.bytes()?)),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.u32()? as i32),
            6 => GgufValue::F32(f32::from_bits(self.u32()?)),
            7 => GgufValue::Bool(self.bytes::<1>()?[0] != 0),
            8 => GgufValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                GgufValue::Array(v)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.u64()? as i64),
            12 => GgufValue::F64(f64::from_bits(self.u64()?)),
            t => return Err(bad(format!("unknown metadata type {t}"))),
        })
    }
}

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Gguf> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mut r = Rd(io::BufReader::with_capacity(1 << 20, file.try_clone()?), 0);
        if &r.bytes::<4>()? != b"GGUF" {
            return Err(bad("not a GGUF file"));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(bad(format!("unsupported GGUF version {version}")));
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        let mut meta = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = r.string()?;
            let t = r.u32()?;
            meta.push((k, r.value(t)?));
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let ty = r.u32()?;
            let offset = r.u64()?;
            tensors.push(GgufTensor { name, dims, ty, offset });
        }
        let pos = r.1;
        let align = meta
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(32)
            .max(1);
        let data_start = pos.div_ceil(align) * align;
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Gguf { path, file, meta, tensors, index, data_start })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn metadata(&self) -> &[(String, GgufValue)] {
        &self.meta
    }
    pub fn tensors(&self) -> &[GgufTensor] {
        &self.tensors
    }
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    fn need(&self, name: &str) -> io::Result<&GgufTensor> {
        self.tensor(name).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("gguf has no tensor '{name}'")))
    }

    pub fn read_raw(&self, name: &str) -> io::Result<Vec<u8>> {
        let t = self.need(name)?;
        let mut out = vec![0u8; t.n_bytes() as usize];
        self.file.read_exact_at(&mut out, self.data_start + t.offset)?;
        Ok(out)
    }

    pub fn read_f32(&self, name: &str) -> io::Result<Vec<f32>> {
        let t = self.need(name)?;
        dequantize(t.ty, &self.read_raw(name)?, t.n_elements() as usize)
    }

    /// `count` elements from element `start` (both multiples of the type's block).
    pub fn read_f32_range(&self, name: &str, start: u64, count: u64) -> io::Result<Vec<f32>> {
        let t = self.need(name)?;
        let (be, bb) = block_size(t.ty).ok_or_else(|| bad(format!("{name}: unknown type {}", t.ty)))?;
        if start % be != 0 || count % be != 0 || start + count > t.n_elements() {
            return Err(bad(format!("{name}: range {start}+{count} is not block aligned or out of range")));
        }
        let mut raw = vec![0u8; (count / be * bb) as usize];
        self.file.read_exact_at(&mut raw, self.data_start + t.offset + start / be * bb)?;
        dequantize(t.ty, &raw, count as usize)
    }
}

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0",
        43 => "F8_E4M3",
        _ => "?",
    }
}

/// `(elements per block, bytes per block)`.
pub fn block_size(ty: u32) -> Option<(u64, u64)> {
    Some(match ty {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        25 => (1, 2),
        26 => (1, 4),
        27 | 28 => (1, 8),
        29 => (256, 56),
        34 => (256, 54),
        35 => (256, 66),
        39 => (32, 17),
        40 => (64, 36),
        41 => (128, 18),
        42 => (64, 18),
        43 => (1, 1),
        _ => return None,
    })
}

fn h2f(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as u32;
    let v = if e == 0 {
        (m as f32) * (-24f32).exp2()
    } else if e == 31 {
        if m == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        f32::from_bits(((e + 112) as u32) << 23 | m << 13)
    };
    if s == 1 { -v } else { v }
}

/// Stand-in: F32, F16, BF16 and Q8_0 only.
pub fn dequantize(ty: u32, data: &[u8], n: usize) -> io::Result<Vec<f32>> {
    let (be, bb) = block_size(ty).ok_or_else(|| bad(format!("unknown tensor type {ty}")))?;
    if n as u64 % be != 0 || data.len() as u64 != n as u64 / be * bb {
        return Err(bad("dequantize: size mismatch"));
    }
    match ty {
        0 => Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        1 => Ok(data.chunks_exact(2).map(|c| h2f(u16::from_le_bytes([c[0], c[1]]))).collect()),
        30 => Ok(data.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()),
        8 => {
            let mut out = Vec::with_capacity(n);
            for b in data.chunks_exact(34) {
                let d = h2f(u16::from_le_bytes([b[0], b[1]]));
                out.extend(b[2..].iter().map(|&q| q as i8 as f32 * d));
            }
            Ok(out)
        }
        t => Err(bad(format!("dequantize: {} is not supported by the stand-in", type_name(t)))),
    }
}
