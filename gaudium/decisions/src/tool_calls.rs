//! Tool calls: the choice policy, the life of a streamed call and why a reply ended.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoice {
    TcAuto,
    TcNone,
    TcRequired,
    TcNamed,
}

/// The request's tools are shown to the model and its tool calls are parsed.
#[inline]
pub fn tool_choice_offers(c: ToolChoice, tools_given: bool) -> bool {
    match c {
        ToolChoice::TcNone => false,
        _ => tools_given,
    }
}

/// The reply must be a tool call.
#[inline]
pub fn tool_choice_forces(c: ToolChoice, tools_given: bool) -> bool {
    match c {
        ToolChoice::TcRequired => tools_given,
        ToolChoice::TcNamed => tools_given,
        _ => false,
    }
}

/// `required` and a named function need a non-empty tool list (else the request is refused).
#[inline]
pub fn tool_choice_valid(c: ToolChoice, tools_given: bool) -> bool {
    match c {
        ToolChoice::TcRequired => tools_given,
        ToolChoice::TcNamed => tools_given,
        _ => true,
    }
}

/// A reply that continues the final message is never forced into a call.
#[inline]
pub fn tool_force_applies(forces: bool, continue_final: bool) -> bool {
    ((forces) && ((!(continue_final))))
}

/// A forced call opens the reply, so the model cannot reason first.
#[inline]
pub fn tool_thinking_allowed(wants_thinking: bool, force_applies: bool) -> bool {
    ((wants_thinking) && ((!(force_applies))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallPhase {
    CpText,
    CpBlock,
    CpArgs,
    CpStopped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallEvent {
    CeOpen,
    CeHeader,
    CeFragment,
    CeFinish,
    CeAbandon,
}

/// CpText: outside a call. CpBlock: inside a tool block whose name is not complete (it may still
/// turn out to be plain text). CpArgs: the call's header is out and its arguments stream.
/// CpStopped: the call limit ended the stream.
#[inline]
pub fn call_accepts(p: CallPhase, ev: CallEvent) -> bool {
    match (p, ev) {
        (CallPhase::CpText, CallEvent::CeOpen) => true,
        (CallPhase::CpBlock, CallEvent::CeHeader) => true,
        (CallPhase::CpBlock, CallEvent::CeAbandon) => true,
        (CallPhase::CpArgs, CallEvent::CeFragment) => true,
        (CallPhase::CpArgs, CallEvent::CeFinish) => true,
        (_, _) => false,
    }
}

#[inline]
pub fn call_step(p: CallPhase, ev: CallEvent) -> CallPhase {
    match (p, ev) {
        (CallPhase::CpText, CallEvent::CeOpen) => CallPhase::CpBlock,
        (CallPhase::CpBlock, CallEvent::CeHeader) => CallPhase::CpArgs,
        (CallPhase::CpBlock, CallEvent::CeAbandon) => CallPhase::CpText,
        (CallPhase::CpArgs, CallEvent::CeFinish) => CallPhase::CpText,
        (st, _) => st,
    }
}

#[inline]
pub fn call_is_streaming(p: CallPhase) -> bool {
    match p {
        CallPhase::CpArgs => true,
        _ => false,
    }
}

#[inline]
pub fn call_phase_eq(a: CallPhase, b: CallPhase) -> bool {
    match (a, b) {
        (CallPhase::CpText, CallPhase::CpText) => true,
        (CallPhase::CpBlock, CallPhase::CpBlock) => true,
        (CallPhase::CpArgs, CallPhase::CpArgs) => true,
        (CallPhase::CpStopped, CallPhase::CpStopped) => true,
        (_, _) => false,
    }
}

#[inline]
pub fn call_limit_phase(reached: bool) -> CallPhase {
    match reached {
        true => CallPhase::CpStopped,
        false => CallPhase::CpText,
    }
}

/// The phase after a call finished, `done` calls having finished before it.
#[inline]
pub fn call_after_finish(done: u64, has_limit: bool, limit: u64) -> CallPhase {
    match has_limit {
        false => CallPhase::CpText,
        true => call_limit_phase(((limit) <= ((1_u64).checked_add(done).expect("a number past 64 bits")))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenEnd {
    GeEos,
    GeStopString,
    GeCallLimit,
    GeLength,
    GeCancelled,
}

/// A stop string and the call limit end a generation by cancelling it, so they are read before the
/// cancel flag; an end-of-sequence token that arrived anyway is a normal end.
#[inline]
pub fn gen_end(stop_string: bool, call_limit: bool, eos: bool, cancelled: bool) -> GenEnd {
    match stop_string {
        true => GenEnd::GeStopString,
        false => match call_limit {
        true => GenEnd::GeCallLimit,
        false => match eos {
        true => GenEnd::GeEos,
        false => match cancelled {
        true => GenEnd::GeCancelled,
        false => GenEnd::GeLength,
    },
    },
    },
    }
}

#[inline]
pub fn ge_is_cancelled(e: GenEnd) -> bool {
    match e {
        GenEnd::GeCancelled => true,
        _ => false,
    }
}

#[inline]
pub fn ge_is_stop_string(e: GenEnd) -> bool {
    match e {
        GenEnd::GeStopString => true,
        _ => false,
    }
}

/// The generation ended where the model ended it: an end-of-sequence token, or the call limit
/// after a whole call. A generation cut by the length limit, a stop string or a cancel did not.
/// (The server-side tool loop runs a round's calls only after such an end.)
#[inline]
pub fn ge_model_ended(e: GenEnd) -> bool {
    match e {
        GenEnd::GeEos => true,
        GenEnd::GeCallLimit => true,
        _ => false,
    }
}

/// How a generation ended, from the engine's flags and the parser's. stopped: the parser stopped the
/// generation (a stop string or the call limit); repaired: the parser closed the last call itself
/// when the generation ended, so the model never finished that call. The call limit counts only
/// when a call the model finished reached it: a generation whose last call was repaired ends as the
/// engine ended it (a cancel, the length limit, an end-of-sequence token).
#[inline]
pub fn gen_end_closed(stop_string: bool, stopped: bool, repaired: bool, eos: bool, cancelled: bool) -> GenEnd {
    gen_end(stop_string, ((stopped) && ((!(repaired)))), eos, cancelled)
}

#[inline]
pub fn gen_end_guarded(loop_cut: bool, stop_string: bool, stopped: bool, repaired: bool, eos: bool, cancelled: bool) -> GenEnd {
    match loop_cut {
        true => GenEnd::GeLength,
        false => gen_end_closed(stop_string, stopped, repaired, eos, cancelled),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    FrStop,
    FrLength,
    FrToolCalls,
    FrCancelled,
}

#[inline]
pub fn finish_pick(has_calls: bool, otherwise: FinishReason) -> FinishReason {
    match has_calls {
        true => FinishReason::FrToolCalls,
        false => otherwise,
    }
}

/// `finish_reason` of a chat completion.
#[inline]
pub fn finish_reason(e: GenEnd, has_calls: bool) -> FinishReason {
    match e {
        GenEnd::GeCancelled => FinishReason::FrCancelled,
        GenEnd::GeLength => finish_pick(has_calls, FinishReason::FrLength),
        _ => finish_pick(has_calls, FinishReason::FrStop),
    }
}

#[inline]
pub fn fr_is_tool_calls(f: FinishReason) -> bool {
    match f {
        FinishReason::FrToolCalls => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    SrEndTurn,
    SrMaxTokens,
    SrStopSequence,
    SrToolUse,
}

#[inline]
pub fn stop_pick(has_calls: bool, otherwise: StopReason) -> StopReason {
    match has_calls {
        true => StopReason::SrToolUse,
        false => otherwise,
    }
}

/// `stop_reason` of a block-structured message: a call cut by the token limit reports the limit.
#[inline]
pub fn stop_reason(e: GenEnd, has_calls: bool) -> StopReason {
    match e {
        GenEnd::GeLength => StopReason::SrMaxTokens,
        GenEnd::GeStopString => stop_pick(has_calls, StopReason::SrStopSequence),
        _ => stop_pick(has_calls, StopReason::SrEndTurn),
    }
}

#[inline]
pub fn sr_is_tool_use(s: StopReason) -> bool {
    match s {
        StopReason::SrToolUse => true,
        _ => false,
    }
}

#[inline]
pub fn sr_is_stop_sequence(s: StopReason) -> bool {
    match s {
        StopReason::SrStopSequence => true,
        _ => false,
    }
}

/// The longest tail of a `buf_len`-byte buffer that may still be the start of a `tag_len`-byte tag:
/// a proper prefix of the tag, and no longer than the buffer.
#[inline]
pub fn hold_max(buf_len: u64, tag_len: u64) -> u64 {
    match tag_len {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let t = __rb_n0 - 1_u64; (buf_len).min(t) },
    }
}

/// Bytes released when `held` bytes stay back.
#[inline]
pub fn hold_release(buf_len: u64, held: u64) -> u64 {
    (buf_len).saturating_sub(held)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    BkNone,
    BkThinking,
    BkText,
    BkTool,
}

/// Stop events owed when the open block ends.
#[inline]
pub fn block_close_events(open: BlockKind) -> u64 {
    match open {
        BlockKind::BkNone => 0_u64,
        _ => 1_u64,
    }
}

#[inline]
pub fn block_close(open: BlockKind) -> BlockKind {
    match open {
        _ => BlockKind::BkNone,
    }
}

#[inline]
pub fn block_is_tool(k: BlockKind) -> bool {
    match k {
        BlockKind::BkTool => true,
        _ => false,
    }
}

/// Text of kind `want` arrives while `open` is the open block: must a new block start? A call's
/// header always starts its own block (`want` is BkTool for a header only).
#[inline]
pub fn block_must_open(want: BlockKind, open: BlockKind) -> bool {
    match (want, open) {
        (BlockKind::BkNone, _) => false,
        (BlockKind::BkTool, _) => true,
        (BlockKind::BkThinking, BlockKind::BkThinking) => false,
        (BlockKind::BkText, BlockKind::BkText) => false,
        (_, _) => true,
    }
}

/// A slice bound of a forward slice over `len` items: `mag` counted from the end when `from_end`,
/// else from the start; clamped into the sequence.
#[inline]
pub fn slice_bound(from_end: bool, mag: u64, len: u64) -> u64 {
    match from_end {
        true => (len).saturating_sub(mag),
        false => (mag).min(len),
    }
}

/// Where a forced call's opening goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForcePlace {
    FpNone,
    FpPlace,
    FpInReasoning,
    FpCannotWrite,
}

/// A forced call's opening ends the prompt, unless the prompt ends inside the model's reasoning or
/// the model's format cannot write the opening (`can_place` false, e.g. a call without a name).
#[inline]
pub fn tool_force_place(forces: bool, reasoning_open: bool, can_place: bool) -> ForcePlace {
    match forces {
        false => ForcePlace::FpNone,
        true => match reasoning_open {
        true => ForcePlace::FpInReasoning,
        false => match can_place {
        true => ForcePlace::FpPlace,
        false => ForcePlace::FpCannotWrite,
    },
    },
    }
}

#[inline]
pub fn force_is_placed(p: ForcePlace) -> bool {
    match p {
        ForcePlace::FpPlace => true,
        _ => false,
    }
}

#[inline]
pub fn force_is_none(p: ForcePlace) -> bool {
    match p {
        ForcePlace::FpNone => true,
        _ => false,
    }
}
