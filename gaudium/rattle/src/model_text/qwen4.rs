//! Safe Rust FFI wrapper for Rattle's Qwen4 chat formatter (`gr_qwen4_format`).
use super::{
    assemble_pieces, assemble_segments, ChatErr, ChatOut, PieceOut, RawNode, SegOut, Segment,
    TapeBuilder,
};

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_qwen4_format(
        nodes: *const RawNode,
        n_nodes: usize,
        in_text: *const u8,
        in_text_len: usize,
        msgs_idx: usize,
        tools_idx: usize,
        add_generation_prompt: bool,
        enable_thinking: i8,
        reasoning_effort: u8,
        preserve_thinking: i8,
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

/// Formats Qwen4 chat segments from a pre-flattened [`TapeBuilder`].
// TODO(rusty-bends-overhaul): no segment, piece, or byte beyond Rattle's reported lengths is read.
#[allow(clippy::too_many_arguments)]
pub fn format_segments(
    tape: &TapeBuilder,
    msgs_idx: usize,
    tools_idx: usize,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: u8,
    preserve_thinking: Option<bool>,
    continue_final: bool,
) -> Result<Vec<Segment>, String> {
    let et: i8 = match enable_thinking {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    let pt: i8 = match preserve_thinking {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    let mut segs = Vec::<SegOut>::with_capacity(64);
    let mut pieces = Vec::<PieceOut>::with_capacity(128);
    let mut out_text = Vec::<u8>::with_capacity(tape.text.len().max(256));
    loop {
        let mut res: ChatOut = unsafe { std::mem::zeroed() };
        // SAFETY: Rattle reads `tape` and writes at most each buffer's capacity and `res`.
        unsafe {
            gr_qwen4_format(
                tape.nodes.as_ptr(),
                tape.nodes.len(),
                tape.text.as_ptr(),
                tape.text.len(),
                msgs_idx,
                tools_idx,
                add_generation_prompt,
                et,
                reasoning_effort,
                pt,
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
            return Err(format_err(&res.err, &pieces, &tape.text, &out_text));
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

fn format_err(e: &ChatErr, pieces: &[PieceOut], in_text: &[u8], out_text: &[u8]) -> String {
    let payload = || assemble_pieces(pieces, e.piece_first, e.piece_len, in_text, out_text);
    match e.code {
        20 => {
            let et = match e.aux_a {
                0 => "none",
                1 => "false",
                _ => "true",
            };
            let eff = match e.aux_b {
                1 => "xhigh",
                2 => "high",
                3 => "low",
                4 => "off",
                _ => "none",
            };
            format!("conflicting thinking settings: enable_thinking={et} reasoning_effort={eff}")
        }
        21 => "a message is not an object".into(),
        22 => "a message has no role".into(),
        23 => format!(
            "unsupported message role: '{}', expected one of system, user, assistant, tool",
            payload()
        ),
        24 => format!("unsupported tool spec: {}", payload()),
        25 => format!("unsupported content part: {}", payload()),
        26 => format!("unsupported content part type: {}", payload()),
        27 => "tool_calls is not a list".into(),
        28 => format!("a tool call is not an object: {}", payload()),
        29 => format!("tool call name is not a string: {}", payload()),
        30 => format!("tool arguments are not valid JSON: {:?}", payload()),
        31 => format!("a list argument element must be an object, got {}", payload()),
        32 => format!("unsupported tool arguments: {}", payload()),
        _ => format!("qwen4 chat error (code {})", e.code),
    }
}
