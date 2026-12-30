//! Host-side parts of card access that are not a feature of their own: the readiness checks before a
//! card is opened, direct reads of weight files, places of the stock firmware images, and the
//! records of copies between the card and host memory.

pub use gaudium_base::hw_block;
pub mod preflight;
pub mod profiler;
pub mod scal_fw;
pub mod upload;
pub mod xfer;
