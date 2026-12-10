//! Intel Gaudi 2 SynapseAI runtime, HBM allocator (`AllocGuard`), centralized graph builder,
//! compiled-recipe cache, and checked launcher.

pub mod comm_layer;
pub mod device;
pub mod ffi;
pub mod flight_recorder;
pub mod graph;
pub(crate) mod hw_block;
pub mod net_edma;
pub mod ops;
pub mod pin_watch;
pub mod placement;
pub mod preflight;
pub mod profiler;
pub mod recipe_cache;
pub mod recipe_trim;
pub(crate) mod scal_fw;
pub mod upload;
pub mod wait_poll;
pub mod waterfall;
pub mod xfer;
