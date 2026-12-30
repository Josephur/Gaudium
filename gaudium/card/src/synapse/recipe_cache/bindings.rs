//! Checks a launch's tensors against what its compiled recipe expects.

use std::collections::{BTreeMap, BTreeSet};

// ============================================================================
// 3. Placement & Launch Binding Guard
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetrievedTensorDesc {
    pub name: String,
    pub tensor_id: u64,
    pub section_id: u32,
    pub offset_in_section: u64,
    pub is_input: bool,
    pub dtype: u32,
    pub dims: Vec<u64>,
}

use crate::decisions::{lb_addr_valid, lb_pair_ok, lb_section_base, lb_ws_ok};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingViolation {
    UnboundTensor(String),
    AddressBeforeSectionOffset {
        tensor_name: String,
        addr: u64,
        offset_in_section: u64,
    },
    MissingWorkspace {
        needed: u64,
    },
    DuplicatePersistentSectionAddress {
        addr: u64,
        first_section: u32,
        second_section: u32,
        tensor_name: String,
    },
    MismatchedSectionBase {
        section: u32,
        first_base: u64,
        second_base: u64,
        tensor_name: String,
    },
    UnexpectedExtraBinding(String),
}

/// Pure host-testable checked-launch validator (`AGENTS.md` §8):
///   - Refuses any missing binding for a recipe's persistent tensors
///   - Refuses missing workspace when `ws_size > 0`
///   - Refuses binding addresses below `offset_in_section` (prevents section-base underflow)
///   - Refuses binding one HBM address to two distinct persistent sections (`synLaunch` status 30)
///     and refuses two tensors in the same persistent section resolving to different bases
pub fn verify_launch_bindings(
    recipe_tensors: &[RetrievedTensorDesc],
    bindings: &BTreeMap<String, u64>,
    ws_size: u64,
    ws_addr: u64,
) -> Result<(), BindingViolation> {
    if !lb_ws_ok(ws_size, ws_addr) {
        return Err(BindingViolation::MissingWorkspace { needed: ws_size });
    }
    let mut section_by_base: BTreeMap<u64, u32> = BTreeMap::new();
    let mut base_by_section: BTreeMap<u32, u64> = BTreeMap::new();
    let mut known_names: BTreeSet<&str> = BTreeSet::new();

    for t in recipe_tensors {
        known_names.insert(t.name.as_str());
        let Some(&addr) = bindings.get(&t.name) else {
            return Err(BindingViolation::UnboundTensor(t.name.clone()));
        };
        if !lb_addr_valid(addr, t.offset_in_section) {
            if addr == 0 {
                return Err(BindingViolation::UnboundTensor(t.name.clone()));
            }
            return Err(BindingViolation::AddressBeforeSectionOffset {
                tensor_name: t.name.clone(),
                addr,
                offset_in_section: t.offset_in_section,
            });
        }
        // Compute base section address (`addr - offset_in_section`) via verified helper.
        let sec_base = lb_section_base(addr, t.offset_in_section);
        if let Some(&prev_sec) = section_by_base.get(&sec_base) {
            if !lb_pair_ok(prev_sec as u64, sec_base, t.section_id as u64, sec_base) {
                return Err(BindingViolation::DuplicatePersistentSectionAddress {
                    addr: sec_base,
                    first_section: prev_sec,
                    second_section: t.section_id,
                    tensor_name: t.name.clone(),
                });
            }
        } else {
            section_by_base.insert(sec_base, t.section_id);
        }
        if let Some(&prev_base) = base_by_section.get(&t.section_id) {
            if !lb_pair_ok(t.section_id as u64, prev_base, t.section_id as u64, sec_base) {
                return Err(BindingViolation::MismatchedSectionBase {
                    section: t.section_id,
                    first_base: prev_base,
                    second_base: sec_base,
                    tensor_name: t.name.clone(),
                });
            }
        } else {
            base_by_section.insert(t.section_id, sec_base);
        }
    }

    for bound_name in bindings.keys() {
        if !known_names.contains(bound_name.as_str()) {
            return Err(BindingViolation::UnexpectedExtraBinding(bound_name.clone()));
        }
    }
    Ok(())
}
