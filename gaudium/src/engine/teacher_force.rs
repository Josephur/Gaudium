//! Teacher forcing (`GenParams::force_tokens`), written once for the engine families: the request
//! check every engine runs before it generates, and the forced token of a position.

use crate::engine::qwen3::Qwen3GenParams as GenParams;

/// Refuses a teacher-forced reference stream an engine cannot run, before anything is generated:
/// an id the model cannot emit (negative, or at or past `vocab_out`; each forced id is emitted in
/// place of the engine's token and fed back to the embedding gather), or a sampled request (the
/// forks and the top-1 agreement teacher forcing reports compare the reference stream with the
/// greedy token, which a sampled pick is not).
// TODO(rusty-bends-overhaul): Ok iff force is None, or temperature <= 0 and every id is in 0..vocab_out.
pub fn check_forced_tokens(
    force: Option<&[i32]>,
    vocab_out: u64,
    temperature: f32,
) -> Result<(), String> {
    if force.is_some() && temperature > 0.0 {
        return Err(format!(
            "teacher forcing compares the reference stream with the greedy token: it needs temperature 0, got {temperature}"
        ));
    }
    match force
        .into_iter()
        .flatten()
        .enumerate()
        .find(|&(_, &id)| id < 0 || id as u64 >= vocab_out)
    {
        Some((pos, &bad)) => Err(format!(
            "forced token id {bad} at position {pos} is outside the model's output vocabulary (0..{vocab_out})"
        )),
        None => Ok(()),
    }
}

/// The token the request forces at generated position `pos` (0 = the first generated token),
/// if any.
pub fn forced_at(params: &GenParams, pos: usize) -> Option<i32> {
    params.force_tokens.as_ref().and_then(|f| f.get(pos).copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forced_tokens_outside_the_vocabulary_or_sampled_are_refused() {
        assert!(check_forced_tokens(None, 10, 0.0).is_ok());
        assert!(check_forced_tokens(Some(&[]), 10, 0.0).is_ok());
        assert!(check_forced_tokens(Some(&[0, 5, 9]), 10, 0.0).is_ok());
        let e = check_forced_tokens(Some(&[1, -1, 2]), 10, 0.0).unwrap_err();
        assert!(e.contains("-1") && e.contains("position 1"), "{e}");
        let e = check_forced_tokens(Some(&[1, 2, 10]), 10, 0.0).unwrap_err();
        assert!(e.contains("10") && e.contains("position 2"), "{e}");
        assert!(check_forced_tokens(Some(&[i32::MAX]), 10, 0.0).is_err());
        let e = check_forced_tokens(Some(&[1, 2]), 10, 0.7).unwrap_err();
        assert!(e.contains("temperature 0"), "{e}");
        assert!(check_forced_tokens(None, 10, 0.7).is_ok());
    }

    #[test]
    fn a_forced_token_belongs_to_its_position() {
        let p = GenParams { force_tokens: Some(vec![4, 5]), ..GenParams::default() };
        assert_eq!([0, 1, 2].map(|at| forced_at(&p, at)), [Some(4), Some(5), None]);
        assert_eq!(forced_at(&GenParams::default(), 0), None);
    }
}
