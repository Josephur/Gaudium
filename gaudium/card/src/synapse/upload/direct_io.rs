//! Reads a mapped checkpoint past the page cache: finds the file behind a slice and reads it in parallel.

use std::path::{Path, PathBuf};
use gaudium_base::threads::{self, Parked};

use super::*;

/// `O_DIRECT` of this target (`None`: no direct-read path).
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
pub(super) const O_DIRECT: Option<i32> = Some(0x4000);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub(super) const O_DIRECT: Option<i32> = Some(0x10000);
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")
)))]
pub(super) const O_DIRECT: Option<i32> = None;

pub(super) fn open_direct(path: &Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT?)
        .open(path)
        .ok()
}

/// Use the same cold-mapping rule for a synchronous Direct-SCAL upload.
/// Only the checked handle and the source byte offset leave this module.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn cold_mapping(bytes:&[u8])->Option<(std::fs::File,u64)>{
    if bytes.len()<DIRECT_MIN_BYTES || std::env::var(DIRECT_ENV).is_ok_and(|v|v.trim()=="0")
        || resident_fraction(bytes)>=DIRECT_RESIDENT_MAX{return None}
    let (path,offset,identity)=mapped_backing(bytes)?;
    let file=open_direct(&path)?;
    identity.covers(&file,offset,bytes.len()).then_some((file,offset))
}

#[cfg(unix)]
unsafe extern "C" {
    fn mincore(addr: *mut std::ffi::c_void, length: usize, vec: *mut u8) -> i32;
}

/// Share of the pages of `bytes` that are in memory now; `1.0` when the kernel cannot tell (so
/// the caller keeps the plain copy).
pub fn resident_fraction(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 1.0;
    }
    let start = (bytes.as_ptr() as usize) & !(BLOCK - 1);
    let end = (bytes.as_ptr() as usize + bytes.len()).next_multiple_of(BLOCK);
    let pages = (end - start) / BLOCK;
    let mut vec = vec![0u8; pages];
    // SAFETY: `[start, end)` is the page-rounded range of a live slice, and `vec` has one byte
    // per page of it; `mincore` only writes `vec`.
    let rc = unsafe {
        mincore(
            start as *mut std::ffi::c_void,
            end - start,
            vec.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return 1.0;
    }
    vec.iter().filter(|&&b| b & 1 != 0).count() as f64 / pages as f64
}

/// A checkpoint or cache path may have been replaced since the mapping or
/// direct file was opened. Compare the actual handles before bypassing the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Backing {
    pub(super) device: u64,
    pub(super) inode: u64,
}

impl Backing {
    pub(super) fn parse(device: &str, inode: &str) -> Option<Self> {
        let (major, minor) = device.split_once(':')?;
        let major = u64::from_str_radix(major, 16).ok()?;
        let minor = u64::from_str_radix(minor, 16).ok()?;
        let inode = inode.parse().ok()?;
        if major > 0xfff || minor > 0xfffff || inode == 0 {
            return None;
        }
        // Linux stat(2) encodes the 12-bit major between the two halves
        // of the minor. /proc/self/maps prints the two numbers separately.
        let device = (major << 8) | (minor & 255) | ((minor >> 8) << 20);
        Some(Self { device, inode })
    }

    // TODO(rusty-bends-overhaul): only a descriptor for the mapped file
    // covering the whole requested range may supply a direct read.
    pub(super) fn covers(self, file: &std::fs::File, offset: u64, len: usize) -> bool {
        use std::os::unix::fs::MetadataExt;
        file.metadata().is_ok_and(|m| {
            m.dev() == self.device
                && m.ino() == self.inode
                && offset
                    .checked_add(len as u64)
                    .is_some_and(|end| end <= m.len())
        })
    }
}

pub(super) fn parse_maps_line(line: &str) -> Option<(usize, usize, u64, &str, Backing)> {
    let mut it = line.splitn(6, ' ');
    let (range, _perms, offset, dev, inode) =
        (it.next()?, it.next()?, it.next()?, it.next()?, it.next()?);
    let path = it.next()?.trim_start();
    if !path.starts_with('/') || path.ends_with(" (deleted)") {
        return None;
    }
    let (a, b) = range.split_once('-')?;
    Some((
        usize::from_str_radix(a, 16).ok()?,
        usize::from_str_radix(b, 16).ok()?,
        u64::from_str_radix(offset, 16).ok()?,
        path,
        Backing::parse(dev, inode)?,
    ))
}

/// The file region a mapped slice shows: `(path, file offset of bytes[0])`. `None` when the
/// slice is not wholly inside one file-backed mapping of this process.
pub fn mapped_file_region(bytes: &[u8]) -> Option<(PathBuf, u64)> {
    mapped_backing(bytes).map(|(path, offset, _)| (path, offset))
}

pub(super) fn mapped_backing(bytes: &[u8]) -> Option<(PathBuf, u64, Backing)> {
    let lo = bytes.as_ptr() as usize;
    let hi = lo.checked_add(bytes.len())?;
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines()
        .filter_map(parse_maps_line)
        .find_map(|(a, b, off, path, backing)| {
            let delta = lo.checked_sub(a)?;
            (hi <= b).then_some(())?;
            Some((PathBuf::from(path), off.checked_add(delta as u64)?, backing))
        })
}

/// Fills `dst` from `file` at `offset` with `threads` positional readers (`dst.len()`, `offset`
/// and the buffer are block-aligned for a file opened with `O_DIRECT`). `Ok(false)`: a read failed
/// or came up short, and `dst` must be filled another way.
// TODO(rusty-bends-overhaul): a source read that parked cannot provide bytes to a DMA transfer.
pub fn read_file_parallel(
    file: &std::fs::File,
    offset: u64,
    dst: &mut [u8],
    threads: usize,
) -> Result<bool, Parked> {
    use std::os::unix::fs::FileExt;
    let fill = |part: &mut [u8], at: u64| -> bool {
        let mut got = 0usize;
        while got < part.len() {
            match file.read_at(&mut part[got..], at + got as u64) {
                Ok(0) | Err(_) => return false,
                Ok(n) => got += n,
            }
        }
        true
    };
    let n = dst.len();
    if threads <= 1 || n < PAR_MIN_BYTES {
        return Ok(fill(dst, offset));
    }
    let per = n.div_ceil(threads).next_multiple_of(BLOCK);
    threads::scope_result(|s| {
        let handles: Vec<_> = dst
            .chunks_mut(per)
            .enumerate()
            .map(|(i, part)| {
                let fill = &fill;
                s.spawn(move || fill(part, offset + (i * per) as u64))
            })
            .collect();
        for handle in handles {
            let filled = threads::wait(handle);
            #[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
            let filled = filled.unwrap_or(false);
            #[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
            let filled = filled?;
            if !filled {
                return Ok(false);
            }
        }
        Ok(true)
    })
}

/// `dst.copy_from_slice(src)` split over `threads` scoped threads for large pieces.
pub fn copy_parallel(src: &[u8], dst: &mut [u8], threads: usize) -> Result<(), Parked> {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    if threads <= 1 || n < PAR_MIN_BYTES {
        dst.copy_from_slice(src);
        return Ok(());
    }
    // whole pages per thread
    let per = n.div_ceil(threads).next_multiple_of(4096);
    threads::scope(|s| {
        for (d, c) in dst.chunks_mut(per).zip(src.chunks(per)) {
            s.spawn(move || d.copy_from_slice(c));
        }
    })
}
