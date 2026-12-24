//! Paged prompt attention for the Direct-SCAL engines, shared by the model families.
pub(crate) mod bench;
pub(crate) mod grid;
pub(crate) mod joint;
pub(crate) mod kernels;
pub(crate) mod program;
pub(crate) mod row_pipe;

pub(crate) type Error = Box<dyn std::error::Error>;
