//! Whether the addresses bound to a launch are valid.
//!
//! Launch binding invariants (`synapse/recipe_cache.rs::verify_launch_bindings`):
//!   - Any tensor with address 0 or `addr < offset_in_section` is invalid (`lb_addr_valid`).
//!   - A tensor's section base is `addr - offset_in_section` (`lb_section_base`), valid without
//!     underflow only when `lb_addr_valid(addr, offset)` holds.
//!   - Persistent sections and non-zero section bases are in 1-to-1 correspondence (`lb_pair_ok`):
//!     no two distinct sections may alias one HBM base (`synLaunch` status 30), and two tensors
//!     in the same persistent section must agree on the exact same base address.
//!   - A recipe with `ws_size > 0` requires a non-zero workspace address (`lb_ws_ok`).

#[inline]
pub fn lb_ws_ok(ws_size: u64, ws_addr: u64) -> bool {
    ((((ws_size) == (0_u64))) || (((ws_addr) > (0_u64))))
}

#[inline]
pub fn lb_addr_valid(addr: u64, offset: u64) -> bool {
    ((((addr) > (0_u64))) && (((offset) <= (addr))))
}

#[inline]
pub fn lb_section_base(addr: u64, offset: u64) -> u64 {
    (addr).saturating_sub(offset)
}

#[inline]
pub(crate) fn lb_bool_eq(a: bool, b: bool) -> bool {
    match (a, b) {
        (true, true) => true,
        (false, false) => true,
        (_, _) => false,
    }
}

#[inline]
pub fn lb_pair_ok(sec_a: u64, base_a: u64, sec_b: u64, base_b: u64) -> bool {
    lb_bool_eq(((sec_a) == (sec_b)), ((base_a) == (base_b)))
}
