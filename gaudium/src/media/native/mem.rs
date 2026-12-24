//! Host memory the decoder cores read and write, mapped into the card's address space.

use std::sync::Arc;

use super::thunk::Thunk;
use crate::media::surface::HostMappedBuffer;

/// A mapped buffer. The mapping goes before the memory, and both only when the last user is gone.
pub(super) struct DmaBuf {
    host: HostMappedBuffer,
    va: u64,
    len: usize,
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
    pub fn new(thunk: &Arc<Thunk>, len: usize) -> Result<Self, String> {
        let mut host = HostMappedBuffer::allocate(len)?;
        let size = host.capacity_bytes() as u64;
        // SAFETY: `host` owns `size` mapped bytes until after the unmap hook has run.
        let va = unsafe { thunk.map_host(host.as_mut_ptr().cast(), size)? };
        let t = Arc::clone(thunk);
        host.attach_device_mapping(va, Box::new(move |va| t.unmap_host(va)));
        if !va.is_multiple_of(4096) {
            return Err(format!("decoder memory: mapping at {va:#x} is not page aligned"));
        }
        Ok(Self { host, va, len })
    }

    pub fn span(&self, off: usize, len: usize) -> Result<Span, String> {
        check_span(self.len, off, len)?;
        Ok(Span { va: self.va + off as u64, len })
    }

    pub fn bytes(&self) -> &[u8] {
        self.host.as_slice()
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        self.host.as_mut_slice()
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
