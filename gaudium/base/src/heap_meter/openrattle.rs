//! OpenRattle's Heap is the backing allocator here. Using Global for
//! the tracking table would enter the meter recursively.
use super::{on, Layout, Meter};
use std::alloc::{AllocError, Allocator, Heap};

pub(super) unsafe fn table_zeroed(layout: Layout) -> *mut u8 {
    Heap.allocate_zeroed(layout.size(), layout.align())
        .unwrap_or(std::ptr::null_mut())
}

pub(super) unsafe fn free_table(block: *mut u8, layout: Layout) {
    unsafe { Heap.deallocate(block, layout.size(), layout.align()) }
}

// SAFETY: forward every request to the same heap with the original alignment
// and sizes. Failed requests leave the old block and charge unchanged.
unsafe impl Allocator for Meter {
    #[inline]
    fn allocate(&self, size: usize, align: usize) -> Result<*mut u8, AllocError> {
        let p = Heap.allocate(size, align)?;
        on(|m| m.allocated(p as usize, size));
        Ok(p)
    }

    #[inline]
    fn allocate_zeroed(&self, size: usize, align: usize) -> Result<*mut u8, AllocError> {
        let p = Heap.allocate_zeroed(size, align)?;
        on(|m| m.allocated(p as usize, size));
        Ok(p)
    }

    #[inline]
    unsafe fn deallocate(&self, p: *mut u8, size: usize, align: usize) {
        let key = p as usize;
        unsafe { Heap.deallocate(p, size, align) };
        on(|m| m.released(key));
    }

    #[inline]
    unsafe fn reallocate(
        &self,
        p: *mut u8,
        size: usize,
        new_size: usize,
        align: usize,
    ) -> Result<*mut u8, AllocError> {
        let key = p as usize;
        let q = unsafe { Heap.reallocate(p, size, new_size, align) }?;
        on(|m| m.reallocated(key, size, q as usize, new_size));
        Ok(q)
    }
}
