//! safetensors reader/writer.
//!
//! Format: 8-byte little-endian header length, that many bytes of JSON, then the
//! tensor data. Offsets in the JSON are relative to the start of the data
//! section. We read tensors on demand with `pread` so a 17 GB container never
//! has to be mapped into a virtual address space we do not have.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::json::Json;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Bf16,
    I8,
    U8,
    I32,
    /// OCP FP8 E4M3 (`F8_E4M3`): NVFP4 block scales and MXFP8 values.
    F8E4M3,
    Unknown,
}

impl DType {
    pub fn from_name(s: &str) -> DType {
        match s {
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::Bf16,
            "I8" => DType::I8,
            "U8" => DType::U8,
            "I32" => DType::I32,
            "F8_E4M3" => DType::F8E4M3,
            _ => DType::Unknown,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub begin: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct SafeTensors {
    path: PathBuf,
    file: File,
    data_start: u64,
    tensors: BTreeMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path)?;
        let file_len = file.metadata()?.len();

        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        // A cap keeps a corrupt file from trying to allocate absurdly.
        if header_len > 64 << 20 || 8 + header_len > file_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "implausible safetensors header length",
            ));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header)?;
        let text = std::str::from_utf8(&header)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "header is not utf-8"))?;
        let json = Json::parse(text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad header: {e}")))?;
        let obj = json
            .as_object()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "header is not an object"))?;

        let data_start = 8 + header_len;
        let data_len = file_len - data_start;
        let mut tensors = BTreeMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = DType::from_name(v.get("dtype").and_then(|d| d.as_str()).unwrap_or(""));
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|s| s.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_usize()).collect())
                .unwrap_or_default();
            let offsets = v
                .get("data_offsets")
                .and_then(|o| o.as_array())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("{name}: no data_offsets"))
                })?;
            if offsets.len() != 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{name}: data_offsets must have 2 entries"),
                ));
            }
            let begin = offsets[0].as_u64().unwrap_or(0);
            let end = offsets[1].as_u64().unwrap_or(0);
            if end < begin || end > data_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{name}: offsets out of range"),
                ));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    begin,
                    end,
                },
            );
        }

        Ok(Self {
            path,
            file,
            data_start,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn dtype(&self, name: &str) -> Option<DType> {
        self.tensors.get(name).map(|t| t.dtype)
    }

    /// Bytes `[offset, offset + out.len())` of tensor `name`, verbatim. The
    /// caller interprets them; used for packed formats (NVFP4/MXFP8 experts)
    /// read one expert at a time, so a 19.5 GB file is never resident.
    pub fn read_raw_at(&self, name: &str, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        if offset + out.len() as u64 > info.end - info.begin {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{name}: read past the tensor's end"),
            ));
        }
        self.file.read_exact_at(out, self.data_start + info.begin + offset)
    }

    /// A BF16 tensor's raw 16-bit words, without widening to f32.
    pub fn read_bf16_raw(&self, name: &str) -> io::Result<Vec<u16>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        if info.dtype != DType::Bf16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{name}: expected BF16, found {:?}", info.dtype),
            ));
        }
        let n = ((info.end - info.begin) / 2) as usize;
        let mut out = vec![0u16; n];
        // Large bf16 tensors (the packed embedding is 1-1.5 GB) are read in
        // parallel slices: one pread of that size is limited to one stream.
        let threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1)
            .min(n / (1 << 20));
        if threads > 1 {
            let per = n.div_ceil(threads);
            let res: io::Result<()> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (i, dst) in out.chunks_mut(per).enumerate() {
                    let file = &self.file;
                    let base = self.data_start + info.begin + (i * per * 2) as u64;
                    handles.push(scope.spawn(move || -> io::Result<()> {
                        // SAFETY: u16 has no invalid bit patterns, and the byte
                        // view covers exactly this chunk.
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 2)
                        };
                        file.read_exact_at(bytes, base)
                    }));
                }
                for h in handles {
                    h.join().expect("bf16 raw read thread")?;
                }
                Ok(())
            });
            res?;
        } else {
            // SAFETY: u16 has no invalid bit patterns; the slice covers exactly `out`.
            let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 2) };
            self.file.read_exact_at(bytes, self.data_start + info.begin)?;
        }
        if cfg!(target_endian = "big") {
            for w in out.iter_mut() {
                *w = u16::from_le(*w);
            }
        }
        Ok(out)
    }

    /// Read a tensor as bf16, converting as it streams.
    ///
    /// The F32 case is the packed dense half's embedding and head, and those
    /// are the largest tensors in a model. Materializing f32 first meant a 1.9 GB
    /// allocation and write just to convert it to a 0.97 GB table; this converts
    /// 256 KiB at a time and never holds the wider copy.
    pub fn read_bf16(&self, name: &str) -> io::Result<Vec<u16>> {
        const CHUNK: usize = 1 << 16;
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        if info.dtype == DType::Bf16 {
            return self.read_bf16_raw(name);
        }
        let width = match info.dtype {
            DType::F32 => 4,
            DType::F16 => 2,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("dtype {other:?} not convertible to bf16"),
                ))
            }
        };
        let n = (info.end - info.begin) as usize / width;
        // Large tensors: split the range across cores. `pread` is stateless, so
        // each thread reads its own slice and narrows it in place; the
        // embedding's 1.9 GB was a serial read and conversion before.
        let threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1)
            .min(n / (1 << 20));
        if threads > 1 {
            let mut out = vec![0u16; n];
            let per = n.div_ceil(threads);
            let res: io::Result<()> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (i, dst) in out.chunks_mut(per).enumerate() {
                    let file = &self.file;
                    let base = self.data_start + info.begin + (i * per * width) as u64;
                    let dtype = info.dtype;
                    handles.push(scope.spawn(move || -> io::Result<()> {
                        let mut raw = vec![0u8; CHUNK * width];
                        let mut done = 0usize;
                        while done < dst.len() {
                            let take = CHUNK.min(dst.len() - done);
                            let buf = &mut raw[..take * width];
                            file.read_exact_at(buf, base + (done * width) as u64)?;
                            let d = &mut dst[done..done + take];
                            match dtype {
                                DType::F32 => {
                                    for (o, c) in d.iter_mut().zip(buf.chunks_exact(4)) {
                                        *o = f32_to_bf16(f32::from_le_bytes([
                                            c[0], c[1], c[2], c[3],
                                        ]));
                                    }
                                }
                                DType::F16 => {
                                    for (o, c) in d.iter_mut().zip(buf.chunks_exact(2)) {
                                        *o = f32_to_bf16(f16_to_f32(u16::from_le_bytes([
                                            c[0], c[1],
                                        ])));
                                    }
                                }
                                _ => unreachable!(),
                            }
                            done += take;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().expect("bf16 read thread")?;
                }
                Ok(())
            });
            res?;
            return Ok(out);
        }
        let mut out = Vec::with_capacity(n);
        let mut raw = vec![0u8; CHUNK * width];
        let mut done = 0usize;
        while done < n {
            let take = CHUNK.min(n - done);
            let buf = &mut raw[..take * width];
            self.file.read_exact_at(
                buf,
                self.data_start + info.begin + (done * width) as u64,
            )?;
            match info.dtype {
                DType::F32 => out.extend(buf.chunks_exact(4).map(|c| {
                    f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                })),
                DType::F16 => out.extend(buf.chunks_exact(2).map(|c| {
                    f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                })),
                _ => unreachable!(),
            }
            done += take;
        }
        Ok(out)
    }

    /// Read an integer tensor verbatim.
    ///
    /// Needed for GPTQ checkpoints, whose 4-bit weights are packed into int32
    /// words rather than being a float dtype at all.
    pub fn read_i32(&self, name: &str) -> io::Result<Vec<i32>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        if info.dtype != DType::I32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{name}: expected I32, found {:?}", info.dtype),
            ));
        }
        let mut raw = vec![0u8; (info.end - info.begin) as usize];
        self.file
            .read_exact_at(&mut raw, self.data_start + info.begin)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Read a tensor as f32, converting F16/BF16 if needed.
    ///
    /// Chunked on purpose. Reading the whole tensor and converting into a second
    /// buffer costs twice the tensor's size at peak, which is what stopped a 30B
    /// dense half (5.8 GB of f32) from loading on a 15 GB box: the 1.2 GB
    /// embedding briefly needed 2.2 GB. Converting in 64 Ki-element chunks keeps
    /// the transient at a quarter of a megabyte.
    pub fn read_f32(&self, name: &str) -> io::Result<Vec<f32>> {
        const CHUNK: usize = 1 << 16;
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        let width = match info.dtype {
            DType::F32 => 4,
            DType::F16 | DType::Bf16 => 2,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("dtype {other:?} not convertible to f32"),
                ))
            }
        };
        let n = (info.end - info.begin) as usize / width;
        let mut out = Vec::with_capacity(n);
        // F32 is the common case for a packed dense half's embedding and head,
        // and its bytes are already the output. Copying them straight into the
        // f32 buffer is a memcpy; decoding four bytes at a time was ~2 s for a
        // 1.9 GB table on the 35B.
        if info.dtype == DType::F32 && cfg!(target_endian = "little") {
            let mut raw = vec![0f32; CHUNK];
            let mut done = 0usize;
            while done < n {
                let take = CHUNK.min(n - done);
                // SAFETY: the slice covers exactly `take` f32 values of `raw`,
                // and a byte view may alias f32 data.
                let buf = unsafe {
                    std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, take * 4)
                };
                self.file.read_exact_at(
                    buf,
                    self.data_start + info.begin + (done * 4) as u64,
                )?;
                out.extend_from_slice(&raw[..take]);
                done += take;
            }
            return Ok(out);
        }
        let mut raw = vec![0u8; CHUNK * width];
        let mut done = 0usize;
        while done < n {
            let take = CHUNK.min(n - done);
            let buf = &mut raw[..take * width];
            self.file.read_exact_at(
                buf,
                self.data_start + info.begin + (done * width) as u64,
            )?;
            match info.dtype {
                DType::F32 => out.extend(
                    buf.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                ),
                DType::F16 => out.extend(
                    buf.chunks_exact(2)
                        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
                ),
                DType::Bf16 => out.extend(buf.chunks_exact(2).map(|c| {
                    f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)
                })),
                _ => unreachable!(),
            }
            done += take;
        }
        Ok(out)
    }

    /// Write an F32-only safetensors file. Used by tests and, later, by the
    /// packer when it needs to emit a tiny probe checkpoint.
    pub fn write_f32(
        path: impl AsRef<Path>,
        tensors: &[(String, Vec<usize>, Vec<f32>)],
    ) -> io::Result<()> {
        let mut header = String::from("{");
        let mut offset = 0u64;
        for (i, (name, shape, data)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let bytes = (data.len() * 4) as u64;
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                dims.join(","),
                offset + bytes
            ));
            offset += bytes;
        }
        header.push('}');

        // Spec asks for the header to be padded to an 8-byte boundary.
        let mut header_bytes = header.into_bytes();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }

        let mut f = File::create(path.as_ref())?;
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&header_bytes)?;
        for (_, _, data) in tensors {
            let mut buf = Vec::with_capacity(data.len() * 4);
            for v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf)?;
        }
        f.sync_all()?;
        Ok(())
    }

    /// Write a BF16 safetensors file.
    ///
    /// The packed root tensors — the 1.9–2.9 GB embedding, mostly — are stored
    /// this way: half the bytes to read at every load, and the loader can copy
    /// the 16-bit words straight out.
    pub fn write_bf16(
        path: impl AsRef<Path>,
        tensors: &[(String, Vec<usize>, Vec<u16>)],
    ) -> io::Result<()> {
        let mut header = String::from("{");
        let mut offset = 0u64;
        for (i, (name, shape, data)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let bytes = (data.len() * 2) as u64;
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                dims.join(","),
                offset + bytes
            ));
            offset += bytes;
        }
        header.push('}');

        let mut header_bytes = header.into_bytes();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }

        let mut f = File::create(path.as_ref())?;
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&header_bytes)?;
        for (_, _, data) in tensors {
            let mut buf = Vec::with_capacity(data.len() * 2);
            for v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf)?;
        }
        f.sync_all()?;
        Ok(())
    }
}

/// IEEE-754 binary16 → binary32.
///
/// Hand-rolled because the crate has no dependencies and `f16` is not in std.
/// IEEE-754 f32 → bfloat16, rounded to nearest with ties to even. NaN stays NaN.
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return (b >> 16) as u16 | 0x0040;
    }
    let rounded = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    (rounded >> 16) as u16
}

/// Subnormals are the only interesting case: normalize the mantissa and adjust
/// the exponent (f16 subnormals have value `mant * 2^-24`).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let k = 31 - mant.leading_zeros(); // highest set bit, 0..=9
            let e = (127 - 24 + k as i32) as u32;
            let f = (mant << (10 - k)) & 0x3ff;
            (sign << 31) | (e << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        // inf / nan
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        // smallest subnormal = 2^-24
        let tiny = f16_to_f32(0x0001);
        assert!((tiny - 2f32.powi(-24)).abs() < 1e-14, "got {tiny}");
        // largest subnormal = 1023 * 2^-24
        let big_sub = f16_to_f32(0x03FF);
        assert!((big_sub - 1023.0 * 2f32.powi(-24)).abs() < 1e-12);
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    #[test]
    fn roundtrip_via_disk() {
        let mut p = std::env::temp_dir();
        p.push(format!("weaver-st-{}.safetensors", std::process::id()));
        let tensors = vec![
            (
                "a".to_string(),
                vec![2, 3],
                vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            ),
            ("b".to_string(), vec![4], vec![-1.0f32, 0.5, 0.25, 0.0]),
        ];
        SafeTensors::write_f32(&p, &tensors).unwrap();
        let st = SafeTensors::open(&p).unwrap();
        assert_eq!(st.len(), 2);
        assert_eq!(st.info("a").unwrap().shape, vec![2, 3]);
        assert_eq!(st.read_f32("a").unwrap(), tensors[0].2);
        assert_eq!(st.read_f32("b").unwrap(), tensors[1].2);
        assert!(st.read_f32("missing").is_err());
        std::fs::remove_file(&p).ok();
    }
}
