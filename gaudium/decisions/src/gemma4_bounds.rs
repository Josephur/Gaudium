//! Gemma 4 dimension checks, the channel order of its tensors, and the pinning of host memory.

/// Position of channel c inside its 128-channel block: even -> c/2, odd -> 64 + c/2.
#[inline]
pub(crate) fn g4_lane_if(half: u64, is_even: bool) -> u64 {
    match is_even {
        true => half,
        false => (64_u64).checked_add(half).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn g4_lane(c: u64) -> u64 {
    g4_lane_if({ let __a = { let __a = c; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }, (({ let __a = { let __a = c; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))
}

/// Inverse mapping: TPC vector half h in {0, 1}, lane j in 0..64 -> natural channel in 0..128.
#[inline]
pub(crate) fn g4_nat_if(p: u64, low_half: bool) -> u64 {
    match low_half {
        true => (2_u64).checked_mul(p).expect("a number past 64 bits"),
        false => ((2_u64).checked_mul((p).saturating_sub(64_u64)).expect("a number past 64 bits")).checked_add(1_u64).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn g4_nat(h: u64, j: u64) -> u64 {
    g4_nat_if(((2_u64).checked_mul(j).expect("a number past 64 bits")).checked_add(h).expect("a number past 64 bits"), ((((2_u64).checked_mul(j).expect("a number past 64 bits")).checked_add(h).expect("a number past 64 bits")) < (64_u64)))
}

/// Gemma 4 attention head guard: ga_* kernels take 256 or 512 channels (2 or 4 128-lane vectors),
/// nh % nkv == 0, nh + nkv <= 2048, and 1 <= pairs <= dh / 2.
#[inline]
pub fn g4_heads_valid(nh: u64, nkv: u64, dh: u64, pairs: u64) -> bool {
    ((((((dh) == (256_u64))) || (((dh) == (512_u64))))) && (((((nkv) > (0_u64))) && (((((nh) > (0_u64))) && ((((({ let __a = nh; let __b = nkv; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((((nh).checked_add(nkv).expect("a number past 64 bits")) <= (2048_u64))) && (((((pairs) >= (1_u64))) && (((pairs) <= ({ let __a = dh; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))))))))))))
}

/// Gemma 4 per-layer input embedding (PLE) guard: either disabled (0), or multiple of 128 <= 1024 with matching vocab.
#[inline]
pub(crate) fn g4_ple_valid_if(ple_dim: u64, ple_vocab: u64, vocab: u64, is_off: bool) -> bool {
    match is_off {
        true => true,
        false => ((((ple_dim) <= (1024_u64))) && ((((({ let __a = ple_dim; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((ple_vocab) == (vocab)))))),
    }
}

#[inline]
pub fn g4_ple_valid(ple_dim: u64, ple_vocab: u64, vocab: u64) -> bool {
    g4_ple_valid_if(ple_dim, ple_vocab, vocab, ((ple_dim) == (0_u64)))
}

/// Gemma 4 KV-sharing layer count guard: 1 <= n_layers <= 64 and kv_shared < n_layers (at least one unshared layer).
#[inline]
pub fn g4_kv_share_valid(n_layers: u64, kv_shared: u64) -> bool {
    ((((n_layers) >= (1_u64))) && (((((n_layers) <= (64_u64))) && (((kv_shared) < (n_layers))))))
}

/// Gemma 4 causal audio encoder context guard: 2 <= left <= 17 and right == 0.
#[inline]
pub fn g4_audio_ctx_valid(a_left: u64, a_right: u64) -> bool {
    ((((a_left) >= (2_u64))) && (((((a_left) <= (17_u64))) && (((a_right) == (0_u64))))))
}

/// Gemma 4 vision head guard: heads * head_dim == hidden, head_dim % 4 == 0 (2-axis RoPE), non-zero.
#[inline]
pub fn g4_vision_heads_valid(v_heads: u64, v_head_dim: u64, v_hidden: u64) -> bool {
    ((((v_heads) > (0_u64))) && (((((v_head_dim) > (0_u64))) && ((((((v_heads).checked_mul(v_head_dim).expect("a number past 64 bits")) == (v_hidden))) && ((({ let __a = v_head_dim; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinState {
    PinUnmapped,
    PinPartial(u64),
    PinMapped(u64),
    PinRolledBack,
}

#[inline]
pub fn pin_mapped_count(s: PinState) -> u64 {
    match s {
        PinState::PinUnmapped => 0_u64,
        PinState::PinPartial(m) => m,
        PinState::PinMapped(m) => m,
        PinState::PinRolledBack => 0_u64,
    }
}

#[inline]
pub fn pin_is_usable(s: PinState) -> bool {
    match s {
        PinState::PinMapped(_) => true,
        _ => false,
    }
}

#[inline]
pub(crate) fn pin_add_extent_if(m: u64, is_last: bool) -> PinState {
    match is_last {
        true => PinState::PinMapped((1_u64).checked_add(m).expect("a number past 64 bits")),
        false => PinState::PinPartial((1_u64).checked_add(m).expect("a number past 64 bits")),
    }
}

#[inline]
pub fn pin_add_extent(s: PinState, is_last: bool) -> PinState {
    match s {
        PinState::PinUnmapped => pin_add_extent_if(0_u64, is_last),
        PinState::PinPartial(m) => pin_add_extent_if(m, is_last),
        PinState::PinMapped(m) => PinState::PinMapped(m),
        PinState::PinRolledBack => PinState::PinRolledBack,
    }
}

/// Atomic rollback on any failed synHostMap extent or insufficient 2 MiB hugepage ratio.
#[inline]
pub fn pin_rollback(s: PinState) -> PinState {
    match s {
        PinState::PinUnmapped => PinState::PinRolledBack,
        PinState::PinPartial(_) => PinState::PinRolledBack,
        PinState::PinMapped(_) => PinState::PinRolledBack,
        PinState::PinRolledBack => PinState::PinRolledBack,
    }
}
