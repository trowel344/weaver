use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use crate::align::{AlignedBuf, BLOCK_ALIGN};

/// O_DIRECT on Linux/x86_64 and aarch64 is 040000. Declared locally so the
/// crate stays dependency-free (std does not expose the flag, and pulling in
/// `libc` just for one constant is not worth it).
pub const O_DIRECT: i32 = 0o40000;

/// One expert's weights on disk.
///
/// `offset` is blob-aligned by construction, so a load is a single
/// `pread` of a known size with no scatter-gather — the rule from DESIGN.md M1:
/// *if a miss needs compute, the format is wrong*.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobMeta {
    pub offset: u64,
    pub len: u32,
    pub layer: u16,
    pub expert: u16,
}

/// A preallocated container file holding expert blobs.
///
/// One file, written sequentially at install time, so ext4 hands out contiguous
/// extents (DESIGN.md §10.5). Random reads over it are the steady state.
pub struct Container {
    path: PathBuf,
    file: File,
    blob_bytes: usize,
    blobs: Vec<BlobMeta>,
}

impl Container {
    /// Open an existing container for `O_DIRECT` reads.
    ///
    /// `blob_bytes` must be a multiple of 512 and is the fixed stride of every
    /// blob in the file.
    pub fn open(path: impl AsRef<Path>, blob_bytes: usize) -> io::Result<Self> {
        assert!(blob_bytes > 0, "blob_bytes must be > 0");
        assert_eq!(blob_bytes % 512, 0, "blob_bytes must be a multiple of 512");
        let path = path.as_ref().to_path_buf();
        // O_DIRECT is the default: it measures the drive, and it keeps the page
        // cache from quietly becoming a tier the numbers do not name.
        // `WEAVER_ODIRECT=0` opens buffered instead, which lets the kernel's page
        // cache hold blobs across a run — on this box that is a few GB of cache
        // for free, with no arena copy on the read path.
        let mut opts = OpenOptions::new();
        opts.read(true);
        if std::env::var("WEAVER_ODIRECT").map(|v| v != "0").unwrap_or(true) {
            opts.custom_flags(O_DIRECT);
        }
        let file = opts.open(&path)?;
        let len = file.metadata()?.len();
        let n = (len / blob_bytes as u64) as u32;
        let blobs = (0..n)
            .map(|i| BlobMeta {
                offset: i as u64 * blob_bytes as u64,
                len: blob_bytes as u32,
                layer: 0,
                expert: i as u16,
            })
            .collect();
        Ok(Self {
            path,
            file,
            blob_bytes,
            blobs,
        })
    }

    /// Create a container of `size` bytes filled with an index-dependent test
    /// pattern, then reopen it for `O_DIRECT` reads.
    ///
    /// The pattern matters for tests only; it is what proves the ring returned
    /// the blob it claimed to.
    pub fn create_synthetic(path: impl AsRef<Path>, size: u64, blob_bytes: usize) -> io::Result<Self> {
        assert!(blob_bytes > 0 && blob_bytes % 512 == 0);
        let path = path.as_ref();
        let n = (size / blob_bytes as u64).max(1) as u32;
        {
            let f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(O_DIRECT)
                .open(path)?;
            let mut buf = AlignedBuf::new(blob_bytes);
            for i in 0..n {
                buf.as_mut_slice().fill(pattern_for(i));
                f.write_all_at(buf.as_slice(), i as u64 * blob_bytes as u64)?;
            }
            f.sync_all()?;
        }
        Self::open(path, blob_bytes)
    }

    /// Write `n_blobs` blobs of `blob_bytes` each, filled by `fill`, then reopen
    /// for `O_DIRECT` reads.
    ///
    /// This is how a checkpoint becomes a container: the caller serializes one
    /// expert per blob and this writes the whole file sequentially, which is
    /// what keeps extents contiguous (§10.5) and the read path one `pread`.
    pub fn write_packed(
        path: impl AsRef<Path>,
        blob_bytes: usize,
        n_blobs: u32,
        mut fill: impl FnMut(u32, &mut [u8]),
    ) -> io::Result<Self> {
        assert!(blob_bytes > 0 && blob_bytes % 512 == 0);
        let path = path.as_ref();
        {
            let f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(O_DIRECT)
                .open(path)?;
            let mut buf = AlignedBuf::new(blob_bytes);
            for i in 0..n_blobs {
                buf.as_mut_slice().fill(0);
                fill(i, buf.as_mut_slice());
                f.write_all_at(buf.as_slice(), i as u64 * blob_bytes as u64)?;
            }
            f.sync_all()?;
        }
        Self::open(path, blob_bytes)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn blob_count(&self) -> u32 {
        self.blobs.len() as u32
    }

    pub fn blob_bytes(&self) -> usize {
        self.blob_bytes
    }

    pub fn meta(&self, idx: u32) -> BlobMeta {
        self.blobs[idx as usize]
    }

    /// Read one blob into `dst`. Exactly one `pread` semantics: `read_exact_at`
    /// loops only if the kernel returns short, which `O_DIRECT` on ext4 can.
    pub fn read_blob(&self, idx: u32, dst: &mut AlignedBuf) -> io::Result<usize> {
        let meta = self.blobs[idx as usize];
        let len = meta.len as usize;
        assert!(
            dst.len() >= len && dst.is_aligned(BLOCK_ALIGN),
            "slot too small or unaligned ({} < {len})",
            dst.len()
        );
        self.file
            .read_exact_at(&mut dst.as_mut_slice()[..len], meta.offset)?;
        Ok(len)
    }
}

/// Deterministic fill byte for synthetic blob `idx`.
pub fn pattern_for(idx: u32) -> u8 {
    (idx as u8).wrapping_mul(31).wrapping_add(7)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("weaver-store-{}-{}.bin", std::process::id(), name));
        p
    }

    #[test]
    fn roundtrip_each_blob() {
        let path = tmp("roundtrip");
        let blob = 64 * 1024;
        let c = Container::create_synthetic(&path, blob as u64 * 8, blob).unwrap();
        assert_eq!(c.blob_count(), 8);
        let mut buf = AlignedBuf::new(blob);
        for i in 0..8u32 {
            let got = c.read_blob(i, &mut buf).unwrap();
            assert_eq!(got, blob);
            let want = pattern_for(i);
            assert!(
                buf.as_slice()[..blob].iter().all(|&b| b == want),
                "blob {i} content mismatch"
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn offsets_are_blob_aligned() {
        let path = tmp("offsets");
        let blob = 4096 * 3;
        let c = Container::create_synthetic(&path, blob as u64 * 4, blob).unwrap();
        for i in 0..c.blob_count() {
            assert_eq!(c.meta(i).offset, i as u64 * blob as u64);
            assert_eq!(c.meta(i).offset % BLOCK_ALIGN as u64, 0);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn write_packed_roundtrips_real_payloads() {
        let path = tmp("packed");
        let blob = 8192;
        let payloads: Vec<Vec<u8>> = (0..5u32)
            .map(|i| (0..blob).map(|b| (b as u32 ^ i) as u8).collect())
            .collect();
        let c = Container::write_packed(&path, blob, 5, |i, dst| {
            dst[..blob].copy_from_slice(&payloads[i as usize]);
        })
        .unwrap();
        assert_eq!(c.blob_count(), 5);
        let mut buf = AlignedBuf::new(blob);
        for i in 0..5u32 {
            c.read_blob(i, &mut buf).unwrap();
            assert_eq!(&buf.as_slice()[..blob], &payloads[i as usize][..]);
        }
        std::fs::remove_file(&path).ok();
    }
}
