//! The mask and row counts that let one prompt program serve tiles of any length.
//!
//! Row counts are data. The program and every address within it depend only on the bucket.
use crate::engine::direct_abi::{pin, Pinned};
use crate::engine::direct_graph::{exact, rows_space};
use crate::engine::nemochonk::sparse::DsaStep;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::PacketError,
    tpc::{
        Element::I32,
        IndexSpace, KernelSpec,
        Operand::{Input, Output},
        Tensor,
    },
};

pub(super) const WAVE: u32 = 256;

/// Each operation has its own cache line. The last group is one GDP slot per wave.
#[derive(Clone, Copy, Debug)]
pub(super) enum Control {
    Zero,
    Cache,
    Head,
    State,
    Conv,
    Pending,
    Wave,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Mask {
    base: Span,
    slots: u32,
}

impl Mask {
    pub(super) fn bytes(rows: u32) -> u64 {
        (Control::Wave as u64 + u64::from(rows.div_ceil(WAVE))) * CACHE_LINE
    }

    pub(super) fn new(base: Span, slots: u32) -> Result<Self, String> {
        if !matches!(slots, 1 | 2) {
            return Err(format!("invalid GDP slot count {slots}"));
        }
        Ok(Self { base, slots })
    }

    fn view(self, line: u64, bytes: u64) -> Result<Span, String> {
        self.base
            .subspan(line * CACHE_LINE, bytes)
            .map_err(|e| e.to_string())
    }

    pub(super) fn control(self, which: Control) -> Result<Span, String> {
        self.view(
            which as u64,
            if matches!(which, Control::Zero) {
                4
            } else {
                12
            },
        )
    }

    pub(super) fn wave(self, index: usize) -> Result<Span, String> {
        self.view(Control::Wave as u64 + index as u64, 8)
    }

    // TODO(rusty-bends-overhaul): only the wave containing valid-1 may leave pending rows.
    // Its local chunk parity selects scratch, global chunk parity selects the live slot.
    pub(super) fn pack(
        self,
        slab: Span,
        buf: &mut [u8],
        pos: u32,
        valid: u32,
    ) -> Result<(), String> {
        let wave = (valid - 1) / WAVE;
        let local = valid - wave * WAVE;
        let slot = ((pos + valid) / 16) % self.slots;
        let mut put = |span: Span, words: &[u32]| {
            let off = (span.address() - slab.address()) as usize;
            for (chunk, word) in buf[off..off + words.len() * 4]
                .chunks_exact_mut(4)
                .zip(words)
            {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
        };
        put(self.control(Control::Cache)?, &[0, pos, valid]);
        put(self.control(Control::Head)?, &[valid - 1, 0, 1]);
        put(self.control(Control::State)?, &[wave, slot, 1]);
        put(self.control(Control::Conv)?, &[wave, 0, 1]);
        put(
            self.control(Control::Pending)?,
            &[(local / 16) & 1, slot, u32::from(valid % 16 != 0)],
        );
        put(self.wave(wave as usize)?, &[0, local]);
        Ok(())
    }
}

// TODO(rusty-bends-overhaul): each packed row range lies in disjoint, line-aligned tensors
// with a common word stride and signed 32-bit offsets. Empty ranges never store.
fn validate(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [words, src, dst] = *s else {
        return Err(PacketError::Job);
    };
    let extent = |rows: u32| {
        words
            .checked_mul(rows)
            .filter(|&n| n > 0 && n <= i32::MAX as u32)
            .ok_or(PacketError::Job)
    };
    let (a, b) = (extent(src)?, extent(dst)?);
    exact(
        t,
        &[(I32, &[a]), (I32, &[3]), (I32, &[b])],
        1,
        [a.min(b).div_ceil(64), 1],
        sp,
    )
}

/// The same raw copy handles GDP FP32, BF16 residuals and quantized cache data and scales.
pub(super) fn commit(
    src: Span,
    dst: Span,
    row_bytes: u64,
    control: Span,
) -> Result<DsaStep, String> {
    if row_bytes == 0
        || row_bytes % 4 != 0
        || src.bytes() % row_bytes != 0
        || dst.bytes() % row_bytes != 0
    {
        return Err("masked prefill requires whole word-aligned rows".into());
    }
    let count = |n| u32::try_from(n).map_err(|_| "masked prefill extent overflow".to_string());
    let scalars = vec![
        count(row_bytes / 4)?,
        count(src.bytes() / row_bytes)?,
        count(dst.bytes() / row_bytes)?,
    ];
    let (a, b) = (count(src.bytes() / 4)?, count(dst.bytes() / 4)?);
    let p = Pinned {
        file: "nemo_commit_gaudi2.o",
        spec: KernelSpec {
            text_sha384: pin("f85fbd7e38b900cef7f91cb03da054d00b8f57760651967f95ec5479aa5919ead8159c1d62bf50a61783ae3de9447730"),
            operands: &[Input(I32), Input(I32), Output(I32)],
            scalar_words: 3,
            validate,
        },
        scalars: &[],
        space: rows_space(a.min(b).div_ceil(64)),
    };
    let tensors = [(src, a), (control, 3), (dst, b)]
        .into_iter()
        .map(|(s, n)| Tensor::dense(s, &[n]).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    validate(&tensors, &scalars, &p.space).map_err(|e| e.to_string())?;
    Ok(DsaStep::Kernel(p, tensors, scalars))
}

/// Stage every persistent sparse output at cursor zero. Commit the indexer before its
/// scan, and K/V before the first gather. Scales follow exactly the same row interval.
// TODO(rusty-bends-overhaul): each temporary holds one full physical tile in the live
// format. The cache destination capacity is measured in rows of that same format.
pub(in crate::engine::nemochonk::cards) fn stage_cache(
    sc: &mut crate::engine::nemochonk::cards::direct_stage::ScratchBump,
    live: crate::engine::nemochonk::sparse::DsaLayerCache,
    rows: u32,
    control: Span,
) -> Result<
    (
        crate::engine::nemochonk::sparse::DsaLayerCache,
        Vec<DsaStep>,
        Vec<DsaStep>,
    ),
    String,
> {
    let mut staged = live;
    let mut idx = Vec::new();
    let mut kv = Vec::new();
    let mut stage = |dst: Span, steps: &mut Vec<DsaStep>| {
        let bytes = dst
            .bytes()
            .checked_div(u64::from(live.max_len))
            .ok_or("empty cache")?;
        let src = sc.alloc(
            bytes
                .checked_mul(u64::from(rows))
                .ok_or("cache staging overflow")?,
        )?;
        steps.push(commit(src, dst, bytes, control)?);
        Ok::<_, String>(src)
    };
    staged.max_len = rows;
    staged.k_cache = stage(live.k_cache, &mut kv)?;
    staged.v_cache = stage(live.v_cache, &mut kv)?;
    staged.kv_scale = live.kv_scale.map(|s| stage(s, &mut kv)).transpose()?;
    staged.idx_k_cache = live.idx_k_cache.map(|s| stage(s, &mut idx)).transpose()?;
    staged.idx_k_scale = live.idx_k_scale.map(|s| stage(s, &mut idx)).transpose()?;
    Ok((staged, idx, kv))
}

#[cfg(test)]
mod tests {
    use super::super::PrefillCtrlLayout;
    use super::*;
    use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
    use g2cf_exec::arena::Arena;

    #[test]
    fn masked_prefill_controls_select_only_live_rows_and_global_gdp_slots() {
        let backing = Arena::hbm(0x1001_60fa_0000_0000, 1 << 20)
            .unwrap()
            .backing();
        for slots in [1, 2] {
            for rows in [32, 64, 128, 256, 512, 1024] {
                let c =
                    PrefillCtrlLayout::allocate(&mut ScratchBump::new(backing), rows, Some(slots))
                        .unwrap();
                let m = c.mask.unwrap();
                for pos in [0u32, 16, 32, 31_744] {
                    for valid in 17..=rows {
                        let end = pos + valid;
                        let buf = c
                            .validate_and_pack(
                                pos.into(),
                                valid,
                                end.into(),
                                end,
                                64,
                                true,
                                &vec![37; valid as usize],
                            )
                            .unwrap();
                        let read = |s: Span| {
                            let off = (s.address() - backing.address()) as usize;
                            buf[off..off + s.bytes() as usize]
                                .chunks_exact(4)
                                .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                                .collect::<Vec<_>>()
                        };
                        assert!(read(c.s_toks)[valid as usize..].iter().all(|&x| x == 0));
                        assert_eq!(read(c.s_cur_4), [pos]);
                        assert_eq!(read(c.s_slot_full), [0, valid]);
                        let wave = (valid - 1) / WAVE;
                        for w in 0..rows.div_ceil(WAVE) {
                            let want = if w == wave { valid - w * WAVE } else { 0 };
                            assert_eq!(read(m.wave(w as usize).unwrap()), [0, want]);
                        }
                        let slot = end / 16 % slots;
                        assert_eq!(read(m.control(Control::Head).unwrap()), [valid - 1, 0, 1]);
                        assert_eq!(read(m.control(Control::Cache).unwrap()), [0, pos, valid]);
                        assert_eq!(read(m.control(Control::State).unwrap()), [wave, slot, 1]);
                        assert_eq!(read(m.control(Control::Conv).unwrap()), [wave, 0, 1]);
                        assert_eq!(
                            read(m.control(Control::Pending).unwrap()),
                            [valid / 16 % 2, slot, u32::from(end % 16 != 0)]
                        );
                    }
                }
                for (pos, n) in [(0, 0), (0, rows + 1), (1, 17), (1024, 17)] {
                    assert!(c
                        .validate_and_pack(pos, n, 1024, 1024, 64, false, &[])
                        .is_err());
                }
                assert!(c
                    .validate_and_pack(0, 17, 1024, 1024, 64, true, &[64; 17])
                    .is_err());
                assert!(c
                    .validate_and_pack(0, 17, 1024, 1024, 64, true, &[0; 16])
                    .is_err());
            }
        }
        let ctrl = backing.subspan(0, 12).unwrap();
        let src = backing.subspan(128, 128).unwrap();
        let dst = backing.subspan(256, 128).unwrap();
        assert!(commit(src, dst, 4, ctrl).is_ok());
        assert!(commit(src, src, 4, ctrl).is_err());
        assert!(commit(src, dst, 12, ctrl).is_err());
        assert!(commit(src, dst, 0, ctrl).is_err());
    }
}
