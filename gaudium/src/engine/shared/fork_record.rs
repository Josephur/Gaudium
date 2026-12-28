//! A token of a teacher-forced run where the engine would have gone another way.

/// One greedy-vs-reference disagreement observed under teacher forcing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForkRecord {
    /// Index into the generated stream (0 = first generated token).
    pub pos: usize,
    pub engine_token: i32,
    pub forced_token: i32,
    /// BF16 logits of the two tokens at this position, widened to f32.
    pub engine_logit: f32,
    pub forced_logit: f32,
}

impl ForkRecord {
    /// The disagreement at `pos` between the engine's token and the forced one, from the BF16
    /// logit row both are indexed in.
    pub(crate) fn of(pos: usize, engine: i32, forced: i32, row: &[u16]) -> Result<Self, String> {
        let logit = |id: i32| {
            row.get(id as usize)
                .copied()
                .map(crate::fp8::bf16_to_f32)
                .ok_or("invalid forced or predicted ID")
        };
        Ok(Self {
            pos,
            engine_token: engine,
            forced_token: forced,
            engine_logit: logit(engine)?,
            forced_logit: logit(forced)?,
        })
    }

    /// The disagreement at `pos` between the engine's token and the forced one, from the FP32
    /// logit row both are indexed in.
    pub(crate) fn of_f32(pos: usize, engine: i32, forced: i32, row: &[f32]) -> Result<Self, String> {
        let logit = |id: i32| {
            usize::try_from(id)
                .ok()
                .and_then(|i| row.get(i).copied())
                .ok_or("invalid forced or predicted ID")
        };
        Ok(Self {
            pos,
            engine_token: engine,
            forced_token: forced,
            engine_logit: logit(engine)?,
            forced_logit: logit(forced)?,
        })
    }
}
