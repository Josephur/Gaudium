//! The contract of every kernel launch of the family.
//!
//! Each authorized text is tied to a concrete set of dimensions, operands,
//! index-space partitions and scalar words before any kernel is staged.
pub(super) use crate::engine::direct_abi::{
    pin, signature, space, Bound, Program, Sig, Slot, Texts,
};
