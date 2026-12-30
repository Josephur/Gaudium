//! The host modules needed for media decoding, without the device SDK.
pub use gaudium_both::process;
pub use gaudium_files::json;
pub use gaudium_decisions as decisions;
pub mod card_meter;
pub mod card_node;
pub mod child_program;
pub mod heap_meter;
pub mod hostmem;
pub mod log_behind;
pub mod hw_block;
pub mod core {
    pub mod hbm;
    pub mod vdec;
    pub mod vision;
}
/// The process's signals, without the two calls that need the SDK.
pub mod signals {
    pub use gaudium_both::signals::*;
}
