//! What one request asks of generation: sampling, stops, drafting, reuse and the host-side readers of its tokens.

#[derive(Debug, Clone)]
pub struct Qwen3GenParams {
    /// Private proposal callback for an admitted DFusion engine.
    pub dfusion: Option<crate::dfusion::Tap>,
    pub max_new: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u64,
    pub min_p: f32,
    pub seed: u64,
    pub stop_on_eos: bool,
    pub extra_eos_ids: Vec<i32>,
    /// Optional auxiliary prompt-lookup tokens (e.g. line-number-stripped code blocks, separated
    /// by `-1` sentinels) indexed by shared [`spec_lookup::SuffixIndex`] so coding edits match
    /// across stripped line-number gutters without altering target output.
    pub lookup_extra_tokens: Vec<i32>,
    /// Teacher forcing for exactness checks: when set, generated position `i` continues with
    /// `force_tokens[i]` instead of the engine's own greedy token, and every position where the
    /// two differ is recorded in `Qwen3GenReport::forks` with both BF16 logits.
    pub force_tokens: Option<Vec<i32>>,
    /// Sampled speculative requests: the drafter draws its drafts with the verify's position
    /// noise on its own scores (DSpine's coupled walk). Never changes the tokens, only how many
    /// drafts are accepted. `false`: the drafter's greedy chain.
    pub coupled: bool,
    /// Coupled drafts also apply top-k / top-p / min-p to the drafter's candidates.
    pub draft_trunc: bool,
    /// Debug check: every row the card samples is sampled again on the host from the card's own
    /// logits with the bit-exact CPU twin; rows and mismatches are counted in the report.
    /// Runs one launch at a time.
    pub sample_check: bool,
    /// Run this request on the non-speculative `K = 0` path of an engine loaded with `--spec`
    /// (the exactness reference of the speculative stream, without a second engine load).
    pub non_speculative: bool,
    /// Measurement runs on an engine loaded with several `--draft-k` widths: verify exactly this
    /// many drafts per launch (one of the listed widths) instead of the width policy's choice.
    pub spec_k: Option<u64>,
    /// [step] Measurement: verify exactly this many drafts in every launch of the request (one
    /// of the engine's `--draft-k` widths) instead of letting the width policy choose.
    pub force_draft_k: Option<u64>,
    /// [step] Run the `K = 0` decode of this request as the plain loop (one host round trip per
    /// token) even where the enqueue-ahead loop applies: the reference of `--compare-k0`.
    pub k0_plain: bool,
    /// The request may resume its prefill from state the engine holds for a prefix of its prompt
    /// (`false`: a cold prefill from position 0, the reference a resumed one is identical to).
    pub cache_prompt: bool,
    /// The server reads the start of a chat's next turn ahead ([`crate::engine::shared::prefix_cache::Reuse::Ahead`]).
    pub read_ahead: bool,
    /// It goes on from no row that was only read ahead ([`crate::engine::shared::prefix_cache::Reuse::Asked`]): a card owner's
    /// copy of what [`steer::Request::steered`](crate::steer::Request::steered) says.
    pub asked_only: bool,
    /// Presence / frequency / repetition penalties and the logit bias (`sampler_penalty`). An
    /// active set runs the request on the host-picked `K = 0` path (`pen_path_allowed`).
    pub penalties: crate::sampler_penalty::Penalties,
    /// The reply's own tokens at the end of the prompt: a reply resumed as a new generation after
    /// a thinking budget's forced close is prompted with the reasoning it kept and the marker.
    /// The penalties count them as generated (`PenaltyState::resume`); empty for any other
    /// request.
    pub pen_carried: Vec<i32>,
    /// The reply's grammar (`response_format`, strict tools: `crate::grammar`). A constrained
    /// request runs on the host-picked `K = 0` path too (`gram_host_pick`), each position masked
    /// to the tokens the grammar admits.
    pub grammar: Option<std::sync::Arc<crate::grammar::constraint::Plan>>,
    /// Per-token log-probabilities: every emitted token's entry goes to this tap before the
    /// token goes to `on_token` (`None`: the request does not ask; nothing is read back).
    pub logprobs: Option<crate::logprobs::LogprobTap>,
    /// Ghost drafts (`crate::ghost`): every chain speculative step's drafts go to this tap while
    /// the step runs (`None`: the request does not ask; nothing more is read back).
    pub ghost: Option<crate::ghost::GhostTap>,
    /// The readouts of the features on the NIC cores (`--context-radar`): what they compute for
    /// this request's decode steps goes to this tap (`None`: the request does not ask; the
    /// cores are sent nothing for it).
    pub insight: Option<crate::nic::insight::InsightTap>,
    /// Steering (`--steer`): the request's own control, and the verdict its runs share (`None`:
    /// the live control, and a verdict for each run).
    pub steer: Option<crate::steer::Request>,
    /// The cards of the alias read the prompt together (set by the engine over them all).
    pub together: Option<crate::engine::multi_card::Together>,
}

impl Qwen3GenParams {
    /// The recipe verifier emits its own accepted tokens. Only the plain loop applies
    /// each forced ID before the next row and scores the reference continuation.
    pub(in crate::engine) fn recipe_drafter(&self, available: bool) -> bool {
        // TODO(rusty-bends-overhaul): every replay row consumes the reference prefix.
        self.force_tokens.is_none()
            && crate::verified::spec_request_runs_drafter(available, self.non_speculative)
    }

    /// The request's own steering control (`gaudium_steer`), if it named one.
    pub fn steer_ask(&self) -> Option<crate::steer::Ask> {
        self.steer.as_ref().and_then(|s| s.ask)
    }

    /// What the request may take over, and what becomes of the rows it reads.
    pub fn reuse(&self) -> crate::engine::shared::prefix_cache::Reuse {
        use crate::engine::shared::prefix_cache::Reuse;
        let asked_only = self.asked_only || self.steer.as_ref().is_some_and(crate::steer::Request::steered);
        match (self.read_ahead, asked_only) {
            (true, _) => Reuse::Ahead,
            (false, true) => Reuse::Asked,
            (false, false) => Reuse::Keep,
        }
        .only_if(self.cache_prompt)
    }

    /// Sets that again from a card owner's copy ([`crate::engine::shared::prefix_cache::Reuse::word`]).
    pub(crate) fn set_reuse(&mut self, word: u8) -> std::io::Result<()> {
        use crate::engine::shared::prefix_cache::Reuse;
        let reuse = Reuse::of_word(word).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid prompt reuse"))?;
        (self.cache_prompt, self.read_ahead, self.asked_only) = (reuse.wanted(), reuse == Reuse::Ahead, reuse == Reuse::Asked);
        Ok(())
    }

    /// The request's tokens are picked on the host, where its penalties and its grammar apply.
    pub fn host_picked(&self) -> bool {
        crate::verified::gram_host_pick(self.penalties.active(), self.grammar.is_some())
    }

    /// The request's penalty ledger before its first token from `prompt_len` prompt tokens, of
    /// which the last are the reply's own when it resumes (`pen_carried`).
    pub fn pen_begin(&self, prompt_len: usize) -> crate::sampler_penalty::PenaltyState {
        crate::sampler_penalty::PenaltyState::resume(prompt_len, &self.pen_carried)
    }
}

impl Default for Qwen3GenParams {
    fn default() -> Self {
        Self {
            dfusion: None,
            max_new: 64,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
            stop_on_eos: true,
            extra_eos_ids: Vec::new(),
            lookup_extra_tokens: Vec::new(),
            force_tokens: None,
            coupled: true,
            draft_trunc: true,
            sample_check: false,
            non_speculative: false,
            spec_k: None,
            force_draft_k: None,
            k0_plain: false,
            cache_prompt: true,
            read_ahead: false,
            asked_only: false,
            penalties: crate::sampler_penalty::Penalties::default(),
            pen_carried: Vec::new(),
            grammar: None,
            logprobs: None,
            ghost: None,
            insight: None,
            steer: None,
            together: None,
        }
    }
}
