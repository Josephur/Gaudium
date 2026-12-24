//! Host memory the decoder cores read and write, mapped into the card's address space.

use std::sync::{Arc, Mutex};

use super::thunk::Thunk;
use crate::media::surface::HostMappedBuffer;

/// Mapped memory: the mapping goes before the memory.
struct Mapped {
    host: HostMappedBuffer,
    va: u64,
}

/// The decoder memory of one open card. Pinning and mapping memory holds up the card's other host
/// traffic, so a running reply would stall at every video: buffers stay mapped and are used again.
pub(super) struct Memory {
    pub thunk: Arc<Thunk>,
    spare: Mutex<Vec<Mapped>>,
}

/// Buffers are whole large pages.
const PAGE: usize = 2 << 20;

/// Most memory that stays mapped without a user.
const KEPT: usize = 2 << 30;

impl Memory {
    pub fn new(thunk: Thunk) -> Self {
        Self { thunk: Arc::new(thunk), spare: Mutex::default() }
    }

    /// Mapped memory for `len` bytes that nobody uses.
    fn take(&self, len: usize) -> Result<Mapped, String> {
        let mut spare = self.spare.lock().unwrap();
        if let Some(i) = fitting(spare.iter().map(|m| m.host.used_bytes()), len) {
            return Ok(spare.remove(i));
        }
        drop(spare);
        let mut host = HostMappedBuffer::allocate(len.next_multiple_of(PAGE))?;
        let size = host.capacity_bytes() as u64;
        // SAFETY: `host` owns `size` mapped bytes until after the unmap hook has run.
        let va = unsafe { self.thunk.map_host(host.as_mut_ptr().cast(), size)? };
        let t = Arc::clone(&self.thunk);
        host.attach_device_mapping(va, Box::new(move |va| t.unmap_host(va)));
        if !va.is_multiple_of(4096) {
            return Err(format!("decoder memory: mapping at {va:#x} is not page aligned"));
        }
        Ok(Mapped { host, va })
    }

    /// Keeps `m` for the next user. Beyond the limit the ones unused for longest go.
    fn give(&self, m: Mapped) {
        let mut spare = self.spare.lock().unwrap_or_else(|p| p.into_inner());
        spare.push(m);
        while spare.iter().map(|m| m.host.capacity_bytes()).sum::<usize>() > KEPT {
            spare.remove(0);
        }
    }
}

/// The smallest of the free buffers that holds `len` bytes and is not much too large.
// TODO(rusty-bends-overhaul): a buffer has one user at a time and is never shorter than asked for.
fn fitting(free: impl Iterator<Item = usize>, len: usize) -> Option<usize> {
    let most = len.saturating_mul(2).max(PAGE);
    free.enumerate().filter(|&(_, have)| (len..=most).contains(&have)).min_by_key(|&(_, have)| have).map(|(i, _)| i)
}

/// A buffer the cores can reach, all zero at first. Its memory goes back when the last user is gone.
pub(super) struct DmaBuf {
    mapped: Option<Mapped>,
    len: usize,
    home: Arc<Memory>,
}

/// A piece of a [`DmaBuf`] that was checked against the buffer's length: the only thing an
/// address register accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    va: u64,
    len: usize,
}

impl Span {
    pub fn va(self) -> u64 {
        self.va
    }

    pub fn len(self) -> usize {
        self.len
    }
}

/// Start alignment that every buffer the cores use has here.
pub(super) const ALIGN: usize = 128;

// TODO(rusty-bends-overhaul): a span lies inside its buffer and starts at a multiple of ALIGN.
fn check_span(buf_len: usize, off: usize, len: usize) -> Result<(), String> {
    if len == 0 || !off.is_multiple_of(ALIGN) || off.checked_add(len).is_none_or(|end| end > buf_len) {
        return Err(format!("decoder memory: {len} bytes at {off} do not fit a buffer of {buf_len}"));
    }
    Ok(())
}

impl DmaBuf {
    pub fn new(home: &Arc<Memory>, len: usize) -> Result<Self, String> {
        let mut b = Self { mapped: Some(home.take(len)?), len, home: Arc::clone(home) };
        // What an earlier video left must not show in this one.
        b.bytes_mut().fill(0);
        Ok(b)
    }

    fn mapped(&self) -> &Mapped {
        self.mapped.as_ref().unwrap()
    }

    pub fn span(&self, off: usize, len: usize) -> Result<Span, String> {
        check_span(self.len, off, len)?;
        Ok(Span { va: self.mapped().va + off as u64, len })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.mapped().host.as_slice()[..self.len]
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.mapped.as_mut().unwrap().host.as_mut_slice()[..self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for DmaBuf {
    fn drop(&mut self) {
        self.home.give(self.mapped.take().unwrap());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_free_buffer_is_used_again_when_it_fits() {
        const M: usize = 1 << 20;
        let free = [64 * M, 2 * M, 12 * M, 10 * M];
        let pick = |len| fitting(free.into_iter(), len);
        assert_eq!(pick(9 * M), Some(3));
        assert_eq!(pick(11 * M), Some(2));
        assert_eq!(pick(100), Some(1));
        assert_eq!(pick(20 * M), None);
        assert_eq!(pick(65 * M), None);
        assert_eq!(pick(64 * M), Some(0));
    }

    #[test]
    fn a_span_never_leaves_its_buffer() {
        assert!(check_span(4096, 0, 4096).is_ok());
        assert!(check_span(4096, 128, 3968).is_ok());
        assert!(check_span(4096, 128, 3969).is_err());
        assert!(check_span(4096, 64, 64).is_err());
        assert!(check_span(4096, 0, 0).is_err());
        assert!(check_span(4096, usize::MAX - 127, 256).is_err());
    }
}
