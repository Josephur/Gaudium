//! Upload bytes of the drafter's own weights.
use super::{DraftPlan, Result};
use crate::engine::shared::weight_pack::transpose_bf16;
use std::borrow::Cow;

impl DraftPlan {
    /// Device bytes of one weight of the drafter's slab. `source` holds the
    /// tensor as the speculative recipes upload it. A matrix a product
    /// reads arrives as N rows of K and leaves as K rows of N, so a folded
    /// product finds part `i` in rows `i * k..(i + 1) * k`. Each element
    /// keeps its bits. Every other weight passes through unchanged.
    // TODO(rusty-bends-overhaul): The packed bytes are a permutation of the source's elements onto exactly the planned region.
    pub fn pack<'a>(&self, name: &str, source: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        let region = self
            .storage
            .regions
            .get(name)
            .filter(|r| r.offset < self.storage.weights)
            .ok_or_else(|| format!("{name} is not a weight of the drafter's slab"))?;
        if source.len() as u64 != region.bytes {
            return Err(format!(
                "{name}: {} source bytes, planned {}",
                source.len(),
                region.bytes
            ));
        }
        Ok(match self.matrices.get(name) {
            Some(m) => Cow::Owned(transpose_bf16(source, m.n as usize, (m.k * m.parts) as usize)),
            None => Cow::Borrowed(source),
        })
    }

    /// The weights [`DraftPlan::pack`] reorders.
    #[cfg(test)]
    pub fn matrices(&self) -> impl Iterator<Item = &str> {
        self.matrices.keys().map(String::as_str)
    }
}
