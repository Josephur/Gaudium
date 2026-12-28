//! How many keys the attention index of a decode step scans.

use super::ctx_bucket_for;

/// Lengths halfway between the long context buckets, each a whole number of batches of six chunks.
const MIDPOINTS: [u32; 3] = [196_608, 393_216, 786_432];

/// Turns the midpoints and [`DsaGeometry::even_batches`] on for decode steps.
///
/// [`DsaGeometry::even_batches`]: crate::engine::nemochonk::sparse::DsaGeometry
pub(crate) const FINE_SCAN_ENV: &str = "GAUDIUM_NEMO_FINE_SCAN";

/// The context bucket of a decode step that ends at `active_tokens`.
///
/// Keys behind the cursor are masked, so a longer scan costs time and changes nothing. With
/// `fine` the buckets above 128K grow in steps of a third to a half instead of doubling. Prompt
/// tiles keep the plain buckets: their programs take ten times as long to prepare.
// TODO(rusty-bends-overhaul): for every active_tokens <= capacity_len the result b satisfies
// active_tokens <= b <= ctx_bucket_for(active_tokens, capacity_len), and b % 128 == 0 whenever
// capacity_len % 128 == 0.
pub(crate) fn step_ctx_bucket(
    active_tokens: u64,
    capacity_len: u32,
    fine: bool,
) -> Result<u32, String> {
    let plain = ctx_bucket_for(active_tokens, capacity_len)?;
    if !fine {
        return Ok(plain);
    }
    Ok(MIDPOINTS
        .into_iter()
        .find(|&m| m < plain && u64::from(m) >= active_tokens)
        .unwrap_or(plain))
}
