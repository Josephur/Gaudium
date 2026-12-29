//! Rust allocator hooks. A table allocation must bypass the hooks.
use super::{on, Layout, Meter};
use std::alloc::{GlobalAlloc, System};

pub(super) unsafe fn table_zeroed(layout: Layout) -> *mut u8 {
    unsafe { System.alloc_zeroed(layout) }
}

pub(super) unsafe fn free_table(block: *mut u8, layout: Layout) {
    unsafe { System.dealloc(block, layout) }
}

// SAFETY: every call is passed to `System` unchanged; the count only reads the sizes.
unsafe impl GlobalAlloc for Meter {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            on(|m| m.allocated(p as usize, l.size()));
        }
        p
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            on(|m| m.allocated(p as usize, l.size()));
        }
        p
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        on(|m| m.released(p as usize));
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new_size) };
        if !q.is_null() {
            on(|m| m.reallocated(p as usize, l.size(), q as usize, new_size));
        }
        q
    }
}
