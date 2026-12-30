//! The commands of a copy on the network DMA engines: their encoding, and how ranges are cut into them.

use super::*;

// ---- command bytes ----

/// The eight words of one linear copy of `bytes` bytes from `src` to `dst`, signalling on the
/// sync object whose bus address is `sob_bus`.
pub fn encode_copy(dst: u64, src: u64, bytes: u32, sob_bus: u32) -> [u32; 8] {
    [
        // scheduler header: opcode, engine group, size of the command in bytes
        OP_ENGINE_OPS | (GROUP_REDUCTION0 << 5) | ((CMD_BYTES as u32) << 16),
        // engine opcode, and the low 27 bits of the sync object's address
        ENG_LINEAR_COPY | ((sob_bus & 0x7ff_ffff) << 4),
        // element sizes in and out, element type
        ELEM_32BIT | (ELEM_32BIT << 2) | (ELEM_FLOAT << 4),
        bytes,
        dst as u32,
        (dst >> 32) as u32,
        src as u32,
        // 24 address bits of the source; no reduction
        ((src >> 32) as u32) & 0xff_ffff,
    ]
}

/// Why a copy was not made, or did not end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EdmaError {
    /// A range these engines may not copy; nothing was submitted and the transport is unchanged.
    Refused(String),
    /// The transport is dead; nothing was submitted by this call.
    Dead(String),
    /// The transport died during this call. `live`: a command may still be running.
    Died { why: String, live: bool },
}

impl std::fmt::Display for EdmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(w) => write!(f, "not copied on the network engines: {w}"),
            Self::Dead(w) => write!(f, "the network-engine transport is out of use: {w}"),
            Self::Died { why, live } => write!(
                f,
                "the network-engine transport failed: {why}{}",
                if *live {
                    " (a copy may still be running: device memory stays allocated until the card is released)"
                } else {
                    ""
                }
            ),
        }
    }
}

/// What one copy did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EdmaStats {
    pub bytes: u64,
    pub ranges: u64,
    pub commands: u64,
    pub submissions: u64,
    pub encode_s: f64,
    pub wait_s: f64,
}

/// The commands of a copy, in order: `(source, destination, bytes)` of each.
/// `Err`: the first range or command the verified rules refuse. Every range and every command
/// cut from it passes `ne_range_ok`, and no destination of the copy overlaps another range of
/// it (`ne_apart`): the engines run the commands of a submission side by side.
pub fn plan_commands(ranges: &[(u64, u64, u64)], min_bytes: u64) -> Result<Vec<(u64, u64, u32)>, String> {
    let refused = |src: u64, dst: u64, bytes: u64| {
        format!(
            "a range of {bytes} bytes from 0x{src:x} to 0x{dst:x} (overlapping, not whole 4-byte words, under {min_bytes} bytes, or in different address regions)"
        )
    };
    let mut cmds = Vec::with_capacity(ranges.len());
    // (start, end, is a destination) of every range, for the walk in address order below
    let mut spans: Vec<(u64, u64, bool)> = Vec::with_capacity(2 * ranges.len());
    for &(src, dst, bytes) in ranges {
        if bytes == 0 {
            continue;
        }
        // (a sum that wraps is refused before the rule builds it)
        let (Some(src_end), Some(dst_end)) = (src.checked_add(bytes), dst.checked_add(bytes)) else {
            return Err(format!("a range of {bytes} bytes wraps the address space"));
        };
        if !ne_range_ok(src, dst, bytes, WORD, min_bytes, HIGH_PART) {
            return Err(refused(src, dst, bytes));
        }
        spans.push((src, src_end, false));
        spans.push((dst, dst_end, true));
        let mut left = bytes / WORD;
        let mut off = 0u64;
        while left > 0 {
            let take = ne_piece(left, MAX_PIECE_WORDS);
            let n = take * WORD;
            // a command is itself a range the engines must be allowed to copy (the last one of
            // a long range could be smaller than the smallest trial)
            if take == 0 || !ne_range_ok(src + off, dst + off, n, WORD, min_bytes, HIGH_PART) {
                return Err(refused(src + off, dst + off, n));
            }
            cmds.push((src + off, dst + off, n as u32));
            off += n;
            left -= take;
        }
    }
    // in address order: a destination lies after everything before it, and everything lies
    // after every destination before it (sources may share bytes with each other)
    spans.sort_unstable();
    let (mut end_all, mut end_dst) = (0u64, 0u64);
    for &(start, end, is_dst) in &spans {
        if !ne_apart(if is_dst { end_all } else { end_dst }, start) {
            return Err(format!(
                "the range at 0x{start:x} overlaps another range of the same copy"
            ));
        }
        end_all = end_all.max(end);
        if is_dst {
            end_dst = end_dst.max(end);
        }
    }
    Ok(cmds)
}
