//! Safe Rust FFI bridge for Rattle's Mistral v15 and Qwen4 chat/tool/think formatters.
//!
//! Zero dependencies outside `std`: callers flatten JSON values into [`TapeBuilder`] and receive
//! flat [`Segment`] values back.
pub mod mistral;
pub mod qwen4;

use std::fmt::Write as _;
use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RawNode {
    pub(crate) what: u64,
    pub(crate) at: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PieceOut {
    pub(crate) kind: u8,
    pub(crate) at: u64,
    pub(crate) len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SegOut {
    pub(crate) piece_first: usize,
    pub(crate) piece_len: usize,
    pub(crate) allow_special: u8,
    pub(crate) trainable: u8,
    pub(crate) tag_id: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ChatErr {
    pub(crate) code: u8,
    pub(crate) role: u8,
    pub(crate) aux_a: u8,
    pub(crate) aux_b: u8,
    pub(crate) piece_first: usize,
    pub(crate) piece_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ChatOut {
    pub(crate) n_segs: usize,
    pub(crate) n_pieces: usize,
    pub(crate) n_text: usize,
    pub(crate) err: ChatErr,
}

/// Sentinel index for absent nodes (matches `json.rt::NOWHERE`).
pub const NOWHERE: usize = usize::MAX;

/// Flat JSON tape constructed iteratively on the Rust side and passed read-only to Rattle.
#[derive(Default)]
pub struct TapeBuilder {
    pub(crate) nodes: Vec<RawNode>,
    pub(crate) text: Vec<u8>,
}

impl TapeBuilder {
    pub fn with_capacity(nodes: usize, text: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(nodes),
            text: Vec::with_capacity(text),
        }
    }

    pub fn pos(&self) -> usize {
        self.nodes.len()
    }

    pub fn text_len(&self) -> usize {
        self.text.len()
    }

    pub fn push_null(&mut self) -> usize {
        let i = self.nodes.len();
        self.nodes.push(RawNode { what: 0, at: 0 });
        i
    }

    pub fn push_bool(&mut self, b: bool) -> usize {
        let i = self.nodes.len();
        self.nodes.push(RawNode { what: if b { 2 } else { 1 }, at: 0 });
        i
    }

    pub fn push_int(&mut self, v: i64) -> usize {
        let i = self.nodes.len();
        self.nodes.push(RawNode { what: 3, at: v as u64 });
        i
    }

    pub fn push_float(&mut self, f: f64) -> usize {
        let i = self.nodes.len();
        self.nodes.push(RawNode { what: 4, at: f.to_bits() });
        i
    }

    pub fn push_str(&mut self, s: &str) -> usize {
        self.push_raw_bytes(s.as_bytes())
    }

    /// Pushes raw (possibly non-UTF-8) bytes as a string tape node; used to exercise Rattle's
    /// `#![never_panics]` UTF-8 boundary handling directly across FFI.
    pub fn push_raw_bytes(&mut self, b: &[u8]) -> usize {
        let i = self.nodes.len();
        let off = self.text.len();
        self.text.extend_from_slice(b);
        self.nodes.push(RawNode { what: ((b.len() as u64) << 8) | 5, at: off as u64 });
        i
    }

    pub fn begin_array(&mut self) -> usize {
        let i = self.nodes.len();
        self.nodes.push(RawNode { what: 7, at: 0 });
        i
    }

    pub fn begin_object(&mut self) -> usize {
        let i = self.nodes.len();
        self.nodes.push(RawNode { what: 8, at: 0 });
        i
    }

    pub fn end_container(&mut self) {
        self.nodes.push(RawNode { what: 9, at: 0 });
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.text.clear();
        if self.nodes.capacity() > 4096 {
            self.nodes.shrink_to(1024);
        }
        if self.text.capacity() > 65536 {
            self.text.shrink_to(4096);
        }
    }
}

/// One formatted chat segment produced by Rattle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: &'static str,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_dump_json_spaced(
        nodes: *const RawNode,
        n_nodes: usize,
        in_text: *const u8,
        in_text_len: usize,
        root: usize,
        dedup_keys: bool,
        py_floats: bool,
        out_pieces: *mut PieceOut,
        pieces_room: usize,
        out_text: *mut u8,
        text_room: usize,
        res: *mut ChatOut,
    );
}

/// Formats `root` in `tape` as spaced JSON (`dump_json_spaced` when `!dedup_keys && !py_floats`,
/// or `py_json` when `dedup_keys && py_floats`).
// TODO(rusty-bends-overhaul): no piece or byte beyond `n_pieces`/`n_text` is read.
pub fn dump_json_spaced(tape: &TapeBuilder, root: usize, dedup_keys: bool, py_floats: bool) -> String {
    const STACK_PIECES: usize = 64;
    let mut stack_pieces = [const { MaybeUninit::<PieceOut>::uninit() }; STACK_PIECES];
    let mut heap_pieces: Vec<PieceOut> = Vec::new();
    let mut out_text = Vec::<u8>::with_capacity(
        tape.text.len().saturating_add(tape.nodes.len().saturating_mul(5)).max(128),
    );
    let mut use_heap = false;
    loop {
        let (p_ptr, p_cap) = if use_heap {
            (heap_pieces.as_mut_ptr(), heap_pieces.capacity())
        } else {
            (stack_pieces.as_mut_ptr().cast::<PieceOut>(), STACK_PIECES)
        };
        let mut res: ChatOut = unsafe { std::mem::zeroed() };
        // SAFETY: Rattle reads `tape` and writes at most each buffer's capacity and `res`.
        unsafe {
            gr_dump_json_spaced(
                tape.nodes.as_ptr(),
                tape.nodes.len(),
                tape.text.as_ptr(),
                tape.text.len(),
                root,
                dedup_keys,
                py_floats,
                p_ptr,
                p_cap,
                out_text.as_mut_ptr(),
                out_text.capacity(),
                &mut res,
            );
        }
        if res.n_pieces > p_cap || res.n_text > out_text.capacity() {
            if res.n_pieces > p_cap {
                use_heap = true;
                heap_pieces.reserve(res.n_pieces.saturating_sub(heap_pieces.len()));
            }
            if res.n_text > out_text.capacity() {
                out_text.reserve(res.n_text.saturating_sub(out_text.len()));
            }
            continue;
        }
        // SAFETY: Rattle initialized `res.n_pieces` and `res.n_text`.
        unsafe {
            out_text.set_len(res.n_text);
        }
        let pieces: &[PieceOut] = if use_heap {
            // SAFETY: Rattle initialized `res.n_pieces` in `heap_pieces`.
            unsafe {
                heap_pieces.set_len(res.n_pieces);
            }
            &heap_pieces
        } else {
            // SAFETY: Rattle initialized `res.n_pieces <= STACK_PIECES` in `stack_pieces`.
            unsafe { std::slice::from_raw_parts(stack_pieces.as_ptr().cast::<PieceOut>(), res.n_pieces) }
        };
        if pieces.len() == 1 && pieces[0].kind == 2 && pieces[0].at == 0 && pieces[0].len == out_text.len() {
            return String::from_utf8(out_text)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
        }
        return assemble_pieces(pieces, 0, pieces.len(), &tape.text, &out_text);
    }
}

pub(crate) fn static_text(id: u64) -> &'static str {
    match id {
        1 => "<s>",
        2 => "</s>",
        3 => "[INST]",
        4 => "[/INST]",
        5 => "[SYSTEM_PROMPT]",
        6 => "[/SYSTEM_PROMPT]",
        7 => "[AVAILABLE_TOOLS]",
        8 => "[/AVAILABLE_TOOLS]",
        9 => "[MODEL_SETTINGS]",
        10 => "[/MODEL_SETTINGS]",
        11 => "[TOOL_CALLS]",
        12 => "[ARGS]",
        13 => "[TOOL_RESULTS]",
        14 => "[/TOOL_RESULTS]",
        15 => "[THINK]",
        16 => "[/THINK]",
        17 => "[IMG]",
        18 => "{}",
        19 => "<|im_start|>system\n",
        20 => "<|im_start|>user\n",
        21 => "<|im_start|>assistant\n",
        22 => "<|im_start|>tool\n",
        23 => "<|im_end|>\n",
        24 => "\n<|im_end|>\n",
        25 => "<|im_end|>",
        26 => "\n",
        27 => "\n\n",
        28 => "<think>",
        29 => "</think>",
        30 => "<tool_call>\n",
        31 => "</tool_call>",
        32 => "<|vision_start|><|image_pad|><|vision_end|>",
        33 => "<|vision_start|><|video_pad|><|vision_end|>",
        34 => "<|audio_start|><|audio_pad|><|audio_end|>",
        35 => "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        36 => "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        37 => "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        38 => "Reasoning effort is set to xhigh.",
        39 => "Reasoning effort is set to high.",
        40 => "Reasoning effort is set to low.",
        41 => "Reasoning effort is set to off.",
        _ => "",
    }
}

pub(crate) fn tag_name(id: u8) -> &'static str {
    match id {
        1 => "bos",
        2 => "system/open",
        3 => "system/text",
        4 => "system/close",
        5 => "tools/open",
        6 => "tools/json",
        7 => "tools/close",
        8 => "settings/open",
        9 => "settings/json",
        10 => "settings/close",
        11 => "user/open",
        12 => "user/text",
        13 => "user/image",
        14 => "user/close",
        15 => "assistant/think_open",
        16 => "assistant/think",
        17 => "assistant/think_close",
        18 => "assistant/text",
        19 => "assistant/tool_open",
        20 => "assistant/tool_name",
        21 => "assistant/tool_args_sep",
        22 => "assistant/tool_args",
        23 => "assistant/eos",
        24 => "tool/open",
        25 => "tool/text",
        26 => "tool/image",
        27 => "tool/close",
        30 => "sys/role",
        31 => "sys/content",
        32 => "sys/sep",
        33 => "tools/prose",
        34 => "tools/schema",
        35 => "tools/sep",
        36 => "tools/prose2",
        37 => "tools/ex",
        38 => "user/role",
        39 => "user/content",
        40 => "user/content/image",
        41 => "user/content/video",
        42 => "user/content/audio",
        43 => "asst/role",
        44 => "asst/content",
        45 => "asst/think",
        46 => "tool/role",
        47 => "tool/content",
        48 => "content/image",
        49 => "content/video",
        50 => "content/audio",
        51 => "tc/open",
        52 => "tc/body",
        53 => "tc/close",
        54 => "gen",
        _ => "",
    }
}

pub(crate) fn role_name(role: u8) -> &'static str {
    match role {
        1 => "system",
        2 => "user",
        3 => "assistant",
        4 => "tool",
        _ => "",
    }
}

/// Exact Python `repr(float)` matching `qwen4_chat::py_float`.
pub(crate) fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    let sci = format!("{:e}", f.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let sign = if f.is_sign_negative() { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let n = digits.len() as i32;
        let body = if exp >= 0 {
            if n <= exp + 1 {
                format!("{digits}{}.0", "0".repeat((exp + 1 - n) as usize))
            } else {
                let (a, b) = digits.split_at((exp + 1) as usize);
                format!("{a}.{b}")
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        };
        format!("{sign}{body}")
    } else {
        let esign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{mant}e{esign}{:02}", exp.abs())
    }
}

#[inline]
fn push_bytes_str(out: &mut String, s: &[u8]) {
    match std::str::from_utf8(s) {
        Ok(v) => out.push_str(v),
        Err(_) => out.push_str(&String::from_utf8_lossy(s)),
    }
}

pub(crate) fn assemble_pieces(
    pieces: &[PieceOut],
    first: usize,
    len: usize,
    in_text: &[u8],
    out_text: &[u8],
) -> String {
    let slice = &pieces[first..first + len];
    if slice.len() == 1 {
        let p = slice[0];
        if p.kind == 0 {
            return static_text(p.at).to_owned();
        }
        if p.kind == 1 {
            let s = &in_text[p.at as usize..p.at as usize + p.len];
            return match std::str::from_utf8(s) {
                Ok(v) => v.to_owned(),
                Err(_) => String::from_utf8_lossy(s).into_owned(),
            };
        }
        if p.kind == 2 {
            let s = &out_text[p.at as usize..p.at as usize + p.len];
            return match std::str::from_utf8(s) {
                Ok(v) => v.to_owned(),
                Err(_) => String::from_utf8_lossy(s).into_owned(),
            };
        }
    }
    let mut cap = 0usize;
    for p in slice {
        cap += match p.kind {
            0 => static_text(p.at).len(),
            1 | 2 => p.len,
            _ => 16,
        };
    }
    let mut out = String::with_capacity(cap);
    for p in slice {
        match p.kind {
            0 => out.push_str(static_text(p.at)),
            1 => {
                let s = &in_text[p.at as usize..p.at as usize + p.len];
                push_bytes_str(&mut out, s);
            }
            2 => {
                let s = &out_text[p.at as usize..p.at as usize + p.len];
                push_bytes_str(&mut out, s);
            }
            3 => {
                let f = f64::from_bits(p.at);
                if !f.is_finite() { out.push_str("null"); } else { let _ = write!(out, "{f:?}"); }
            }
            4 => out.push_str(&py_float(f64::from_bits(p.at))),
            _ => {}
        }
    }
    out
}

pub(crate) fn assemble_segments(segs: &[SegOut], pieces: &[PieceOut], in_text: &[u8], out_text: &[u8]) -> Vec<Segment> {
    let mut out = Vec::with_capacity(segs.len());
    for s in segs {
        out.push(Segment {
            text: assemble_pieces(pieces, s.piece_first, s.piece_len, in_text, out_text),
            allow_special: s.allow_special != 0,
            trainable: s.trainable != 0,
            tag: tag_name(s.tag_id),
        });
    }
    out
}
