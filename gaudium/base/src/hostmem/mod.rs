//! Host memory for the engine's own large buffers: anonymous mappings that go back to the system
//! when they are dropped, what the host and its control groups can still give, and the one
//! admission every such buffer passes before it is mapped or pinned.
//!
//! `AnonMap` is used for buffers that are large, live for a while and must leave no trace when
//! they go: the segments of the host-RAM prefix cache (`cache_ram.rs`) and the transfer ring of
//! its copies (`synapse/xfer.rs`). A mapping is a whole number of 2 MiB pages and asks for
//! transparent huge pages; it is not touched here, so its pages exist only once written (or once
//! pinned for the device, which then faults them in as memory that never has to move again).
//!
//! Because the pages come later, a mapping that the host cannot back does not fail when it is
//! made: the kernel stops the process when the pages are written. So nothing here is mapped
//! without an [`Admitted`] leave: bytes that were asked for against what the host and every
//! control group above the process had left at that moment (the verified `hm_admit`).

mod admission;
mod cgroup;
mod host;
mod map;
mod media;
#[cfg(test)]
mod tests;

pub use admission::{check_load, peak, share, Admitted, Stage, ROOM};
#[doc(hidden)]
pub use admission::{peak_in_rust, peak_index_in_rust, share_in_rust};
#[cfg(feature = "rattle")]
#[doc(hidden)]
pub use admission::{peak_in_rattle, peak_index_in_rattle, share_in_rattle};
pub use cgroup::{group_dirs, memory_group, memory_mounts, parse_cgroup, parse_meminfo_available, read_chain, MemoryHierarchy};
pub use host::{Group, HostMemory};
pub use map::AnonMap;
pub use media::{media_held, MediaHeld};

/// Size every mapping is rounded up to (the transparent huge page of x86-64 and of aarch64 with
/// 4 KiB base pages).
pub const HUGE_PAGE: u64 = 2 * 1024 * 1024;

/// Asks the C allocator to return free pages across all arenas to the operating system.
///
/// Parallel recipe deserialization and weight loading spawn short-lived worker threads whose
/// glibc non-main arenas otherwise hold freed 64 MiB sub-heaps in resident memory across model
/// loads and releases. No-op on non-glibc targets.
pub fn trim_allocator_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        let _ = malloc_trim(0);
    }
}
