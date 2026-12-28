//! Safe Rust FFI wrapper for Rattle's Mistral v15 chat formatter (`gr_mistral_format`).
use super::{
    assemble_pieces, assemble_segments, role_name, ChatErr, ChatOut, PieceOut, RawNode, SegOut,
    Segment, TapeBuilder,
};

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_mistral_format(
        nodes: *const RawNode,
        n_nodes: usize,
        in_text: *const u8,
        in_text_len: usize,
        msgs_idx: usize,
        tools_idx: usize,
        schema_idx: usize,
        allowed_idx: usize,
        req_effort_idx: usize,
        def_effort_idx: usize,
        continue_final: bool,
        out_segs: *mut SegOut,
        segs_room: usize,
        out_pieces: *mut PieceOut,
        pieces_room: usize,
        out_text: *mut u8,
        text_room: usize,
        res: *mut ChatOut,
    );
}

/// Formats Mistral v15 segments from a pre-flattened [`TapeBuilder`].
// TODO(rusty-bends-overhaul): no segment, piece, or byte beyond Rattle's reported lengths is read.
#[allow(clippy::too_many_arguments)]
pub fn format_segments(
    tape: &TapeBuilder,
    msgs_idx: usize,
    tools_idx: usize,
    schema_idx: usize,
    allowed_idx: usize,
    req_effort_idx: usize,
    def_effort_idx: usize,
    continue_final: bool,
    allowed_efforts_display: &str,
) -> Result<Vec<Segment>, String> {
    let mut segs = Vec::<SegOut>::with_capacity(64);
    let mut pieces = Vec::<PieceOut>::with_capacity(128);
    let mut out_text = Vec::<u8>::with_capacity(tape.text.len().max(256));
    loop {
        let mut res: ChatOut = unsafe { std::mem::zeroed() };
        // SAFETY: Rattle reads `tape` and writes at most each buffer's capacity and `res`.
        unsafe {
            gr_mistral_format(
                tape.nodes.as_ptr(),
                tape.nodes.len(),
                tape.text.as_ptr(),
                tape.text.len(),
                msgs_idx,
                tools_idx,
                schema_idx,
                allowed_idx,
                req_effort_idx,
                def_effort_idx,
                continue_final,
                segs.as_mut_ptr(),
                segs.capacity(),
                pieces.as_mut_ptr(),
                pieces.capacity(),
                out_text.as_mut_ptr(),
                out_text.capacity(),
                &mut res,
            );
        }
        if res.err.code != 0 {
            if res.err.piece_len > 0 && (res.n_pieces > pieces.capacity() || res.n_text > out_text.capacity()) {
                pieces.reserve(res.n_pieces.saturating_sub(pieces.len()));
                out_text.reserve(res.n_text.saturating_sub(out_text.len()));
                continue;
            }
            // SAFETY: when `res.err.piece_len > 0`, Rattle fit and wrote `res.n_pieces` and `res.n_text`.
            unsafe {
                if res.n_pieces <= pieces.capacity() { pieces.set_len(res.n_pieces); }
                if res.n_text <= out_text.capacity() { out_text.set_len(res.n_text); }
            }
            return Err(format_err(&res.err, &pieces, &tape.text, &out_text, allowed_efforts_display));
        }
        if res.n_segs > segs.capacity() || res.n_pieces > pieces.capacity() || res.n_text > out_text.capacity() {
            segs.reserve(res.n_segs.saturating_sub(segs.len()));
            pieces.reserve(res.n_pieces.saturating_sub(pieces.len()));
            out_text.reserve(res.n_text.saturating_sub(out_text.len()));
            continue;
        }
        // SAFETY: all three buffers had room and Rattle initialized their reported prefixes.
        unsafe {
            segs.set_len(res.n_segs);
            pieces.set_len(res.n_pieces);
            out_text.set_len(res.n_text);
        }
        return Ok(assemble_segments(&segs, &pieces, &tape.text, &out_text));
    }
}

fn format_err(
    e: &ChatErr,
    pieces: &[PieceOut],
    in_text: &[u8],
    out_text: &[u8],
    allowed_efforts_display: &str,
) -> String {
    let role = role_name(e.role);
    let payload = || assemble_pieces(pieces, e.piece_first, e.piece_len, in_text, out_text);
    match e.code {
        1 => "conversation must have at least one message".into(),
        2 => "message missing string 'role'".into(),
        3 => format!("unsupported role '{}' (expected system, developer, user, assistant, or tool)", payload()),
        4 => format!("thinking chunks are only supported in assistant messages, not '{role}'"),
        5 => format!("image chunks are only supported in user and tool messages, not '{role}'"),
        6 => format!("unsupported content chunk type '{}' in {role} message", payload()),
        7 => format!("{role} message 'content' must be a string or list"),
        8 => "message cannot have both thinking chunks in content and a top-level reasoning/reasoning_content field".into(),
        9 => format!("reasoning field is only supported in assistant messages, not '{role}'"),
        10 => "assistant tool_call missing 'function'".into(),
        11 => "assistant tool_call.function missing 'name'".into(),
        12 => "assistant message must have non-empty content or tool_calls".into(),
        13 => format!("reasoning_effort '{}' is not supported by this model (supported: {allowed_efforts_display})", payload()),
        14 => "tool definition missing 'function' object".into(),
        15 => "tool.function missing string 'name'".into(),
        _ => format!("mistral chat error (code {})", e.code),
    }
}
