//! The 4-bit payload file: the dense half, solved, on disk.
//!
//! A calibration pass is expensive — a forward run over the corpus and a
//! solve per projection — and its result does not change from one run to the
//! next. So the solved payload is written next to the model and read back on
//! the next run, which is what makes the quality gate affordable to measure.
//!
//! The format is deliberately small: a header, then one record per projection.
//!
//! ```text
//! "WVQ4P"  version: u8  count: u32
//! per projection:
//!   name_len: u32  name bytes
//!   rows: u64  cols: u64  group: u64
//!   perm_len: u64  perm: u16 * perm_len
//!   scales:  f32 * rows * ceil(cols / group)
//!   nibbles: u8  * rows * cols / 2
//! ```
//!
//! The nibbles and the scales are exactly the pager's `q4` payload — the same
//! bytes the device kernel reads — so nothing is converted on the way in or
//! out.

use std::io::{self, Read, Write};

const MAGIC: &[u8; 5] = b"WVQ4P";
const VERSION: u8 = 1;

/// One projection's payload.
pub struct Record {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    /// The order the columns are in, if the solver permuted them.
    pub perm: Vec<u16>,
    pub scales: Vec<f32>,
    pub nibbles: Vec<u8>,
}

/// Write the payloads.
pub fn write(path: impl AsRef<std::path::Path>, records: &[Record]) -> io::Result<()> {
    let mut f = std::fs::File::create(path.as_ref())?;
    f.write_all(MAGIC)?;
    f.write_all(&[VERSION])?;
    f.write_all(&(records.len() as u32).to_le_bytes())?;
    for r in records {
        let name = r.name.as_bytes();
        f.write_all(&(name.len() as u32).to_le_bytes())?;
        f.write_all(name)?;
        f.write_all(&(r.rows as u64).to_le_bytes())?;
        f.write_all(&(r.cols as u64).to_le_bytes())?;
        f.write_all(&(r.group as u64).to_le_bytes())?;
        f.write_all(&(r.perm.len() as u64).to_le_bytes())?;
        for p in &r.perm {
            f.write_all(&p.to_le_bytes())?;
        }
        let mut buf = Vec::with_capacity(r.scales.len() * 4);
        for v in &r.scales {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&buf)?;
        f.write_all(&r.nibbles)?;
    }
    f.sync_all()?;
    Ok(())
}

/// Read the payloads.
pub fn read(path: impl AsRef<std::path::Path>) -> io::Result<Vec<Record>> {
    let mut f = std::fs::File::open(path.as_ref())?;
    let mut head = [0u8; 10];
    f.read_exact(&mut head)?;
    if &head[..5] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a WVQ4P payload file"));
    }
    if head[5] != VERSION {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported payload version"));
    }
    let count = u32::from_le_bytes([head[6], head[7], head[8], head[9]]) as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut b = [0u8; 4];
        f.read_exact(&mut b)?;
        let n = u32::from_le_bytes(b) as usize;
        let mut name = vec![0u8; n];
        f.read_exact(&mut name)?;
        let mut b = [0u8; 24];
        f.read_exact(&mut b)?;
        let rows = u64::from_le_bytes(b[0..8].try_into().expect("8 bytes")) as usize;
        let cols = u64::from_le_bytes(b[8..16].try_into().expect("8 bytes")) as usize;
        let group = u64::from_le_bytes(b[16..24].try_into().expect("8 bytes")) as usize;
        let mut b = [0u8; 8];
        f.read_exact(&mut b)?;
        let perm_len = u64::from_le_bytes(b.try_into().expect("8 bytes")) as usize;
        let mut perm = vec![0u16; perm_len];
        for p in perm.iter_mut() {
            let mut pb = [0u8; 2];
            f.read_exact(&mut pb)?;
            *p = u16::from_le_bytes(pb);
        }
        let ng = cols.div_ceil(group);
        let mut sb = vec![0u8; rows * ng * 4];
        f.read_exact(&mut sb)?;
        let mut scales = vec![0.0f32; rows * ng];
        for (i, s) in scales.iter_mut().enumerate() {
            let v = u32::from_le_bytes(sb[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
            *s = f32::from_bits(v);
        }
        let mut nibbles = vec![0u8; rows * cols / 2];
        f.read_exact(&mut nibbles)?;
        out.push(Record {
            name: String::from_utf8_lossy(&name).into_owned(),
            rows,
            cols,
            group,
            perm,
            scales,
            nibbles,
        });
    }
    Ok(out)
}
