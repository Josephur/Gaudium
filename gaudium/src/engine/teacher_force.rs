//! Teacher forcing (`GenParams::force_tokens`), written once for the engine families: the forced
//! token of a position.

use crate::engine::qwen3::Qwen3GenParams as GenParams;

/// The token the request forces at generated position `pos` (0 = the first generated token),
/// if any.
pub fn forced_at(params: &GenParams, pos: usize) -> Option<i32> {
    params.force_tokens.as_ref().and_then(|f| f.get(pos).copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_forced_token_belongs_to_its_position() {
        let p = GenParams { force_tokens: Some(vec![4, 5]), ..GenParams::default() };
        assert_eq!([0, 1, 2].map(|at| forced_at(&p, at)), [Some(4), Some(5), None]);
        assert_eq!(forced_at(&GenParams::default(), 0), None);
    }
}
