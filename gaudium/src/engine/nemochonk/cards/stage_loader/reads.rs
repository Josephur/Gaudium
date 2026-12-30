//! What the programs of a stage read of its resident weights: the bytes a writing step and one
//! draft pass over, by part, in the formats the arena was planned in.
//!
//! A matrix counts once per step, whatever the step's rows: a product reads it once for all of them.
//! A prompt tile reads the same matrices, some of them more than once; that is not counted here.

use super::plan::{FfnWeightsPlan, MixerWeightsPlan, SparseMqaWeightsPlan, StageArenaPlan};
use crate::engine::nemochonk::experts::weights::SpanSlice;

fn sum(parts: &[Option<SpanSlice>]) -> u64 {
    parts.iter().flatten().map(|s| s.bytes).sum()
}

/// What an FP8 matrix with its scales saves against the same matrix in BF16. Nothing without scales.
fn pair(weights: SpanSlice, scale: Option<SpanSlice>) -> u64 {
    scale.map_or(0, |s| weights.bytes.saturating_sub(s.bytes))
}

fn attention(a: &SparseMqaWeightsPlan) -> u64 {
    let indexer = a.indexer.as_ref().map_or(0, |i| sum(&[Some(i.wq_b), Some(i.wk), Some(i.weights_proj_pad)]));
    sum(&[Some(a.wq), a.wq_scale, Some(a.wk), a.wk_scale, Some(a.wv), a.wv_scale, Some(a.wo), a.wo_scale]) + indexer
}

/// Weight bytes one writing step of a stage reads, by part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepReads {
    /// Recurrent mixers: the q/k/v, gate, output, decay and beta projections.
    pub recurrent: u64,
    /// Attention mixers: q, k, v, o and the indexer's projections.
    pub attention: u64,
    /// Dense feed-forward blocks, with their scales in FP8.
    pub dense_ffn: u64,
    /// Shared experts, with their scales in FP8.
    pub shared_expert: u64,
    /// Router and latent projections of the expert blocks.
    pub expert_frame: u64,
    /// The routed experts of one row in every expert block, in the low-bit format of the file at
    /// full width. V2 rows without their dead channels are fewer; rows that pick the same expert share it.
    pub routed_per_row: u64,
    /// The target's head.
    pub target_head: u64,
}

impl StepReads {
    // TODO(rusty-bends-overhaul): every byte counted lies in a weight slice of `arena`, each slice
    // is counted at most once at its active read size, and every FP8 scale slice is counted beside its matrix.
    pub(in crate::engine::nemochonk::cards) fn blocks(blocks: &[super::plan::StageBlockPlan]) -> Self {
        let mut r = Self::default();
        for block in blocks {
            r.add_block(&block.mixer, &block.ffn);
        }
        r
    }

    pub fn of(arena: &StageArenaPlan) -> Self {
        let mut r = Self::blocks(&arena.blocks);
        if let Some(p) = arena.packed.as_ref().filter(|_| arena.formats.lbf16_trunk) {
            // TODO(rusty-bends-overhaul): replace each selected slab exactly once, retaining all raw FFN exceptions.
            let mut parts = [&mut r.recurrent, &mut r.attention, &mut r.dense_ffn, &mut r.shared_expert, &mut r.expert_frame];
            for e in arena.trunk.iter().filter(|e| !e.raw) { *parts[e.part] -= e.dst.bytes; }
            for (dst, bytes) in parts.iter_mut().zip(p.trunk) { **dst += bytes; }
        }
        if let Some((_, head)) = &arena.head {
            r.target_head = match arena.packed.as_ref().filter(|_| arena.formats.lbf16_head) {
                Some(p) => p.head,
                None => sum(&[Some(head.output_w), head.output_w_scale]),
            };
        }
        r
    }

    /// What the FP8 matrices of `arena` save a step against BF16 of the same matrices, by part:
    /// a byte a weight less, and one BF16 scale a row more. Parts in BF16 are zero.
    // TODO(rusty-bends-overhaul): `of(bf16 arena).part - of(arena).part == saved(arena).part` for
    // every part, when the two arenas differ in formats only.
    pub fn saved(arena: &StageArenaPlan) -> Self {
        let mut r = Self::default();
        for block in &arena.blocks {
            r.add_saved(&block.mixer, &block.ffn);
        }
        if let Some((_, head)) = &arena.head {
            r.target_head = pair(head.output_w, head.output_w_scale);
        }
        r
    }

    /// [`Self::saved`] of one block.
    pub(super) fn add_saved(&mut self, mixer: &MixerWeightsPlan, ffn: &FfnWeightsPlan) {
        match mixer {
            MixerWeightsPlan::Gdp(g) => {
                self.recurrent += pair(g.wqkv, g.wqkv_scale) + pair(g.wo_gate, g.wo_gate_scale) + pair(g.wo, g.wo_scale);
            }
            MixerWeightsPlan::SparseMqa(a) => {
                self.attention += pair(a.wq, a.wq_scale) + pair(a.wk, a.wk_scale) + pair(a.wv, a.wv_scale) + pair(a.wo, a.wo_scale);
            }
        }
        match ffn {
            FfnWeightsPlan::None => {}
            FfnWeightsPlan::Dense(d) => self.dense_ffn += pair(d.w1, d.w1_scale) + pair(d.w2, d.w2_scale),
            FfnWeightsPlan::ShortcutMoe(m) => {
                self.shared_expert += pair(m.shared_w1, m.shared_w1_scale) + pair(m.shared_w2, m.shared_w2_scale);
                self.expert_frame += pair(m.down_proj_w, m.down_proj_scale) + pair(m.up_proj_w, m.up_proj_scale);
            }
        }
    }

    pub(super) fn add_block(&mut self, mixer: &MixerWeightsPlan, ffn: &FfnWeightsPlan) {
        match mixer {
            MixerWeightsPlan::Gdp(g) => {
                self.recurrent += sum(&[Some(g.wqkv), g.wqkv_scale, Some(g.wo_gate), g.wo_gate_scale, Some(g.wo), g.wo_scale, Some(g.w_decay_pad), Some(g.w_beta_pad)]);
            }
            MixerWeightsPlan::SparseMqa(a) => self.attention += attention(a),
        }
        match ffn {
            FfnWeightsPlan::None => {}
            FfnWeightsPlan::Dense(d) => self.dense_ffn += sum(&[Some(d.w1), d.w1_scale, Some(d.w2), d.w2_scale]),
            FfnWeightsPlan::ShortcutMoe(m) => {
                self.shared_expert += sum(&[Some(m.shared_w1), m.shared_w1_scale, Some(m.shared_w2), m.shared_w2_scale]);
                self.expert_frame += sum(&[Some(m.gate_w), Some(m.down_proj_w), m.down_proj_scale, Some(m.up_proj_w), m.up_proj_scale]);
                let expert = |x: &crate::engine::w4::W4TiledExtents| x.expert_code_bytes() + x.expert_scale_bytes();
                self.routed_per_row += u64::from(m.top_k) * (expert(&m.w1_extents) + expert(&m.w2_extents));
            }
        }
    }

    /// The bytes every step reads, whatever its rows pick.
    pub const fn fixed(&self) -> u64 {
        self.recurrent + self.attention + self.dense_ffn + self.shared_expert + self.expert_frame + self.target_head
    }

    /// The most a step of `rows` rows reads: no two rows pick the same expert.
    pub const fn at_most(&self, rows: u64) -> u64 {
        self.fixed() + self.routed_per_row * rows
    }
}

/// Weight bytes one depth of the drafter reads on the stage that holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftReads {
    /// The projection of the embedding and the hidden state into the drafter.
    pub input: u64,
    /// The drafter's attention: q, k, v, o and the indexer's projections.
    pub attention: u64,
    /// Router and latent projections of the drafter's experts.
    pub expert_frame: u64,
    /// The drafter's shared expert.
    pub shared_expert: u64,
    /// The routed experts of the one row a depth drafts.
    pub routed: u64,
    /// The head in the load's formats: the target's BF16 matrix, the full FP8 copy with its scales,
    /// or the shortlist's rows of that copy. `None` for the grouped head, whose rows depend on the text.
    pub head: Option<u64>,
}

impl DraftReads {
    /// The drafter's own layers: one residual stream, whose FP8 products each quantize their input.
    pub const fn layers(&self) -> u64 {
        self.input + self.attention + self.expert_frame + self.shared_expert
    }

    // TODO(rusty-bends-overhaul): every byte counted lies in a weight slice of `arena`, each slice
    // is counted at most once, and every FP8 scale slice is counted beside its matrix.
    pub fn of(arena: &StageArenaPlan) -> Option<Self> {
        let (_, mtp) = arena.mtp.as_ref()?;
        let head = arena.head.as_ref().map(|(_, h)| match arena.packed.as_ref().filter(|_| arena.formats.lbf16_head) {
            Some(p) => p.head,
            None => sum(&[Some(h.output_w), h.output_w_scale]),
        });
        let mut r = Self::from_plan(mtp, head);
        if let Some(p) = arena.packed.as_ref().filter(|_| arena.formats.lbf16_drafter) {
            r.input = p.input;
            r.attention = p.attention
                + mtp
                    .layers
                    .iter()
                    .filter_map(|(_, l)| l.attn.indexer.as_ref())
                    .map(|i| i.weights_proj_pad.bytes)
                    .sum::<u64>();
            r.shared_expert = p.shared;
            r.expert_frame = p.latent + mtp.layers.iter().map(|(_, l)| l.moe.gate_w.bytes).sum::<u64>();
        }
        Some(r)
    }

    /// The reads of a drafter laid out as `mtp`, whose drafts read `target_head` when it has no head of its own.
    pub(super) fn from_plan(mtp: &super::MtpWeightsPlan, target_head: Option<u64>) -> Self {
        let (input, mut attn, mut expert_frame, mut shared_expert, mut routed) =
            (sum(&[Some(mtp.linear), mtp.linear_scale]), 0u64, 0u64, 0u64, 0u64);
        for (_, layer) in &mtp.layers {
            let m = &layer.moe;
            attn += attention(&layer.attn);
            expert_frame += sum(&[Some(m.gate_w), Some(m.down_proj_w), m.down_proj_scale, Some(m.up_proj_w), m.up_proj_scale]);
            shared_expert += sum(&[Some(m.shared_w1), m.shared_w1_scale, Some(m.shared_w2), m.shared_w2_scale]);
            let expert = |x: &crate::engine::w4::W4TiledExtents| x.expert_code_bytes() + x.expert_scale_bytes();
            routed += u64::from(m.top_k) * (expert(&m.w1_extents) + expert(&m.w2_extents));
        }
        let head = match (&mtp.draft_groups, &mtp.draft_shortlist) {
            (Some(_), _) => None,
            (None, Some((_, fp8))) => {
                // (a shortlist scores its first rows of the FP8 copy; the full head all of them)
                let rows = u64::from(fp8.shortlist_vocab);
                Some(rows * u64::from(fp8.dim) + rows * 2)
            }
            (None, None) => target_head,
        };
        Self { input, attention: attn, expert_frame, shared_expert, routed, head }
    }

    /// Drafter-layer weight bytes saved per draft depth relative to a BF16 drafter-layers baseline.
    pub const fn saved_layers_vs(&self, bf16: &Self) -> u64 {
        bf16.layers().saturating_sub(self.layers())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::formats::{FormatVars, StageFormats};
    use super::*;
    use crate::engine::nemochonk::cards::pci::PciAddr;
    use crate::engine::nemochonk::cards::placement::{plan_placement, CardBudget, PlacementPlan, PlacementRequest, SpecPlacementOpts};
    use crate::engine::nemochonk::experts::weights::DensePrecision;
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
    use crate::engine::nemochonk::spec::{NemoChonkSpec, StatePlanOpts};

    /// A model with its drafter, one user at 8,192 tokens, placed for a load in `formats`: Flash on
    /// four cards is the served load of the last timed runs.
    pub(in crate::engine::nemochonk::cards) fn placed(
        spec: &NemoChonkSpec,
        cards: usize,
        lanes: u64,
        formats: &StageFormats,
    ) -> (PlacementPlan, StatePlanOpts) {
        placed_rows(spec, cards, lanes, formats, 1024)
    }

    pub(in crate::engine::nemochonk::cards) fn placed_rows(
        spec: &NemoChonkSpec,
        cards: usize,
        lanes: u64,
        formats: &StageFormats,
        tile_rows: u32,
    ) -> (PlacementPlan, StatePlanOpts) {
        place_state(spec, cards, spec.default_state_opts(8192, lanes), formats, tile_rows).unwrap()
    }

    pub(in crate::engine::nemochonk::cards) fn place_state(
        spec: &NemoChonkSpec,
        cards: usize,
        state: StatePlanOpts,
        formats: &StageFormats,
        tile_rows: u32,
    ) -> Result<(PlacementPlan, StatePlanOpts), String> {
        let budgets: Vec<CardBudget> = (0..cards)
            .map(|r| CardBudget::from_dram_bytes(PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(), 96 << 30, false))
            .collect();
        let opts = SpecPlacementOpts {
            state,
            max_step_rows: 8,
            tile_rows,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        };
        let request = PlacementRequest::from_spec_with_formats(spec, opts, budgets, formats)?;
        Ok((plan_placement(&request)?, state))
    }

    fn arenas(spec: &NemoChonkSpec, formats: &StageFormats) -> Vec<StageArenaPlan> {
        let (placement, state) = placed(spec, 4, 1, formats);
        placement
            .stages
            .iter()
            .map(|stage| StageArenaPlan::plan_with_formats(spec, &placement, stage, state, 1024, 2, 8, formats).unwrap())
            .collect()
    }

    fn formats(spec: &NemoChonkSpec, fp8: Option<&str>, dense: Option<&str>, draft_head: Option<&str>) -> StageFormats {
        StageFormats::resolve(spec, FormatVars { fp8, dense, draft_head, ..FormatVars::default() }).unwrap()
    }

    #[test]
    fn fp8_formats_change_the_bytes_of_their_parts_and_of_nothing_else() {
        let spec = flash_spec_for_tests();
        let (d, sh, h, v) = (spec.dim, spec.moe.shared_hidden_dim().unwrap(), spec.hidden_dim, spec.vocab_size);
        let bf16 = arenas(&spec, &StageFormats::BF16);
        let dense = arenas(&spec, &formats(&spec, None, Some("fp8"), None));
        let mode = arenas(&spec, &formats(&spec, Some("1"), None, Some("full-fp8")));
        let (mut dense_blocks, mut expert_blocks) = (0u64, 0u64);
        for ((b, f), m) in bf16.iter().zip(&dense).zip(&mode) {
            let (rb, rf) = (StepReads::of(b), StepReads::of(f));
            let n_dense = b.blocks.iter().filter(|x| matches!(x.ffn, FfnWeightsPlan::Dense(_))).count() as u64;
            let n_moe = b.blocks.iter().filter(|x| matches!(x.ffn, FfnWeightsPlan::ShortcutMoe(_))).count() as u64;
            dense_blocks += n_dense;
            expert_blocks += n_moe;
            // BF16: two matrices of two bytes a weight. FP8: one byte a weight and a BF16 scale per output row.
            assert_eq!(rb.dense_ffn, n_dense * 4 * h * d);
            assert_eq!(rf.dense_ffn, n_dense * (2 * h * d + 2 * h + 2 * d));
            assert_eq!(rb.shared_expert, n_moe * 4 * sh * d);
            assert_eq!(rf.shared_expert, n_moe * (2 * sh * d + 2 * sh + 2 * d));
            assert_eq!(StepReads { dense_ffn: rb.dense_ffn, shared_expert: rb.shared_expert, ..rf }, rb);
            // The card holds less by what its dense weights shrank, to the cache line of each slice.
            let saved = (rb.dense_ffn + rb.shared_expert) - (rf.dense_ffn + rf.shared_expert);
            let shrank = b.weight_bytes - f.weight_bytes;
            assert!(shrank <= saved && saved - shrank <= (n_dense + n_moe) * 4 * 128, "stage {}: {shrank} of {saved}", b.rank);
            assert!(f.total_hbm_bytes <= b.total_hbm_bytes);
            assert_eq!((f.state_bytes, f.border_bytes, f.scratch_bytes), (b.state_bytes, b.border_bytes, b.scratch_bytes));
            assert_eq!((f.formats.dense, b.formats.dense), (DensePrecision::Fp8, DensePrecision::Bf16));

            // The mode and an FP8 draft head move no trunk weight: its experts are packed at upload inside the planned slice.
            assert_eq!(StepReads::of(m), rb);
            let (db, dm) = (DraftReads::of(b), DraftReads::of(m));
            assert_eq!(db.is_some(), b.mtp.is_some());
            let (Some(db), Some(dm)) = (db, dm) else {
                assert_eq!(m.weight_bytes, b.weight_bytes);
                continue;
            };
            assert_eq!(db.head, Some(2 * v * d));
            assert_eq!(db.head, Some(rb.target_head));
            assert_eq!(dm.head, Some(v * d + 2 * v));
            assert_eq!(DraftReads { head: None, ..dm }, DraftReads { head: None, ..db });
            // The FP8 head is a second copy beside the target's: codes, scales and the map of its rows.
            let grew = m.weight_bytes - b.weight_bytes;
            assert!(grew >= v * d + 6 * v && grew - (v * d + 6 * v) <= 4 * 128, "{grew}");
            // The parent reserved at least that for it.
            assert!(m.formats.draft_head.weight_bytes(d, v as usize).unwrap() >= grew);
        }
        assert_eq!((dense_blocks, expert_blocks), (4, 36));
        // The shortlist reads its rows only; the grouped head has no fixed size.
        let short = arenas(&spec, &formats(&spec, None, None, Some("65536")));
        assert_eq!(DraftReads::of(&short[3]).unwrap().head, Some(65_536 * d + 2 * 65_536));
        let grouped = arenas(&spec, &formats(&spec, None, None, Some("groups")));
        assert_eq!(DraftReads::of(&grouped[3]).unwrap().head, None);
        assert!(DraftReads::of(&grouped[0]).is_none());
    }

    #[test]
    fn the_placement_holds_the_stage_in_every_format() {
        // The parent places each block by the bytes it has in the load's formats and adds the head
        // of those formats; a worker's arena in any format must fit what the parent reserved for
        // its card, and a part in FP8 is reserved for as FP8.
        for (spec, cards) in [(nano_spec_for_tests(), 1), (flash_spec_for_tests(), 4)] {
            let (bf16, bf16_state) = placed(&spec, cards, 4, &StageFormats::BF16);
            let bf16_arenas: Vec<StageArenaPlan> = bf16
                .stages
                .iter()
                .map(|s| StageArenaPlan::plan_with_formats(&spec, &bf16, s, bf16_state, 1024, 2, 8, &StageFormats::BF16).unwrap())
                .collect();
            for (dense, head) in [(None, None), (Some("fp8"), None), (Some("fp8"), Some("0")), (None, Some("groups"))] {
                // (the FP8 recurrent mixers with the loads that ask for the FP8 mode)
                let mode = FormatVars { dense, draft_head: head, fp8: Some("1"), mixers: Some("fp8"), ..FormatVars::default() };
                let full = FormatVars { dense, draft_head: head, full_fp8: Some("1"), ..FormatVars::default() };
                let all_but = FormatVars { mixers_bf16: Some("0,3,20,39"), ..full };
                // (the drafter's experts in FP8 fit the place of the file's)
                let drafter = FormatVars { mtp_moe_v2: Some("1"), drafter_layers: Some("fp8"), target_head: Some("fp8"), ..full };
                let experts = FormatVars { dense, draft_head: head, mtp_moe_v2: Some("1"), ..FormatVars::default() };
                for vars in [FormatVars { dense, draft_head: head, ..FormatVars::default() }, mode, full, all_but, drafter, experts] {
                    let f = StageFormats::resolve(&spec, vars).unwrap();
                    let (placement, state) = placed(&spec, cards, 4, &f);
                    // The same blocks on the same cards in every format, but where the last card's own
                    // parts are smaller: it may then take a block more.
                    let cut = |p: &PlacementPlan| p.stages.iter().map(|s| (s.block_start, s.block_end)).collect::<Vec<_>>();
                    let same = cut(&placement) == cut(&bf16);
                    let less_at_the_end = [f.target_head, f.drafter_layers].contains(&DensePrecision::Fp8);
                    assert!(same || less_at_the_end, "{}: {:?}", f.describe(spec.vocab_size), cut(&placement));
                    let (mut all_added, mut all_reserved) = (0i128, 0i128);
                    for stage in &placement.stages {
                        let arena = StageArenaPlan::plan_with_formats(&spec, &placement, stage, state, 1024, 2, 8, &f)
                            .unwrap_or_else(|e| panic!("{cards} cards, {}: {e}", f.describe(spec.vocab_size)));
                        assert_eq!(arena.formats, f);
                        assert!(arena.total_hbm_bytes <= stage.usable_hbm_bytes - stage.session_reserve_bytes);
                        // What the formats add to the card's weights, the parent added to its count ...
                        let (was, counted) = (&bf16_arenas[stage.rank], &bf16.stages[stage.rank]);
                        let added = arena.weight_bytes as i128 - was.weight_bytes as i128;
                        let reserved = stage.weights_bytes as i128 - counted.weights_bytes as i128;
                        (all_added, all_reserved) = (all_added + added, all_reserved + reserved);
                        if !same {
                            continue;
                        }
                        assert!(added <= reserved, "stage {}, {}: {added} of {reserved}", stage.rank, f.describe(spec.vocab_size));
                        assert!(stage.total_hbm_bytes as i128 - counted.total_hbm_bytes as i128 >= added, "stage {}", stage.rank);
                        // ... and what they free, it frees, to a megabyte of rounding.
                        assert!(reserved - added < 1 << 20, "stage {}, {}: {added} of {reserved}", stage.rank, f.describe(spec.vocab_size));
                    }
                    assert!((0..(cards as i128) << 20).contains(&(all_reserved - all_added)), "{all_added} of {all_reserved}");
                }
            }
        }
    }

    /// Under the cut that evens out the decode cycle the first cards hold more blocks than they
    /// used to. Their arenas, in BF16 and with every FP8 part, fit what the placement counted, for
    /// one to eight users, and the stages still hold every block once.
    #[test]
    fn the_decode_cut_holds_its_stages_too() {
        let spec = flash_spec_for_tests();
        for lanes in [1u64, 3, 8] {
            for vars in [
                FormatVars { stage_balance: Some("decode"), ..FormatVars::default() },
                FormatVars { stage_balance: Some("decode"), fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), mixers: Some("fp8"), ..FormatVars::default() },
                FormatVars { stage_balance: Some("decode"), full_fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() },
                FormatVars { stage_balance: Some("decode"), full_fp8: Some("1"), draft_head: Some("full-fp8"), drafter_layers: Some("fp8"), target_head: Some("fp8"), mtp_moe_v2: Some("1"), ..FormatVars::default() },
            ] {
                let f = StageFormats::resolve(&spec, vars).unwrap();
                let (placement, state) = placed(&spec, 4, lanes, &f);
                let (usual, _) = placed(&spec, 4, lanes, &StageFormats { balance: StageFormats::BF16.balance, ..f });
                assert!(placement.stages[3].block_count() < usual.stages[3].block_count());
                let mut next = 0;
                for stage in &placement.stages {
                    let arena = StageArenaPlan::plan_with_formats(&spec, &placement, stage, state, 1024, 2, 8, &f)
                        .unwrap_or_else(|e| panic!("{lanes} lanes, stage {}, {}: {e}", stage.rank, f.describe(spec.vocab_size)));
                    assert_eq!((arena.block_start, arena.blocks.len()), (next, stage.block_count()));
                    next = arena.block_end;
                    assert!(arena.total_hbm_bytes <= stage.usable_hbm_bytes - stage.session_reserve_bytes, "{lanes} lanes, stage {}", stage.rank);
                }
                assert_eq!(next, spec.blocks.len());
            }
        }
    }

    #[test]
    fn fp8_mixers_halve_their_wide_products_and_change_nothing_else() {
        let spec = flash_spec_for_tests();
        let d = spec.dim;
        let (wide, gate) = (spec.gdp.conv_dim().unwrap(), spec.gdp.output_dim().unwrap());
        let mixers = StageFormats::resolve(&spec, FormatVars { mixers: Some("fp8"), ..FormatVars::default() }).unwrap();
        let (bf16, fp8) = (arenas(&spec, &StageFormats::BF16), arenas(&spec, &mixers));
        let mut blocks = 0;
        for (b, f) in bf16.iter().zip(&fp8) {
            let (rb, rf) = (StepReads::of(b), StepReads::of(f));
            let n = b.blocks.iter().filter(|x| matches!(x.mixer, MixerWeightsPlan::Gdp(_))).count() as u64;
            blocks += n;
            // One byte a weight instead of two, and two bytes of scale for each output row.
            assert_eq!(rb.recurrent - rf.recurrent, n * ((wide + 2 * gate) * d - (wide + gate + d) * 2), "stage {}", b.rank);
            assert_eq!(StepReads { recurrent: 0, ..rb }, StepReads { recurrent: 0, ..rf });
            assert_eq!(DraftReads::of(b), DraftReads::of(f));
            for x in &f.blocks {
                if let MixerWeightsPlan::Gdp(g) = &x.mixer {
                    let [q, o, u] = [g.wqkv_scale, g.wo_gate_scale, g.wo_scale].map(|s| s.unwrap().bytes);
                    assert_eq!((g.proj_precision, q, o, u), (DensePrecision::Fp8, wide * 2, gate * 2, d * 2));
                    assert_eq!((g.wqkv.bytes, g.wo_gate.bytes, g.wo.bytes), (wide * d, gate * d, gate * d));
                }
            }
            assert!(f.weight_bytes < b.weight_bytes && f.total_hbm_bytes <= b.total_hbm_bytes, "stage {}", b.rank);
        }
        assert_eq!(blocks, 40);
        // A block kept in BF16 has the BF16 plan.
        let kept = bf16[0].blocks.iter().find(|x| matches!(x.mixer, MixerWeightsPlan::Gdp(_))).unwrap().block_idx;
        let but = StageFormats::resolve(&spec, FormatVars { mixers: Some("fp8"), mixers_bf16: Some(&kept.to_string()), ..FormatVars::default() }).unwrap();
        let one = arenas(&spec, &but);
        let plan = |a: &[StageArenaPlan]| a[0].blocks.iter().find(|x| x.block_idx == kept).unwrap().mixer.clone();
        assert_eq!(plan(&one), plan(&bf16));
    }

    /// The table of the audit: `cargo test --lib flash_reads_per_step -- --nocapture`.
    #[test]
    fn flash_reads_per_step_by_part_stage_and_format() {
        let spec = flash_spec_for_tests();
        let gb = |b: u64| b as f64 / 1e9;
        let mut totals = Vec::new();
        for (name, f) in [
            ("bf16", StageFormats::BF16),
            ("fp8 mode", formats(&spec, Some("1"), None, Some("full-fp8"))),
            ("fp8 mode + dense", formats(&spec, Some("1"), Some("fp8"), Some("full-fp8"))),
            (
                "fp8 mode + dense + mixers",
                StageFormats::resolve(&spec, FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), mixers: Some("fp8"), ..FormatVars::default() }).unwrap(),
            ),
            ("full fp8", StageFormats::resolve(&spec, FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() }).unwrap()),
            (
                "full fp8 + drafter",
                StageFormats::resolve(
                    &spec,
                    FormatVars {
                        full_fp8: Some("1"),
                        draft_head: Some("full-fp8"),
                        drafter_layers: Some("fp8"),
                        ..FormatVars::default()
                    },
                )
                .unwrap(),
            ),
            (
                "full fp8 + stage3",
                StageFormats::resolve(
                    &spec,
                    FormatVars {
                        full_fp8: Some("1"),
                        draft_head: Some("full-fp8"),
                        drafter_layers: Some("fp8"),
                        target_head: Some("fp8"),
                        ..FormatVars::default()
                    },
                )
                .unwrap(),
            ),
            (
                "full fp8 + stage3 (shared head)",
                StageFormats::resolve(
                    &spec,
                    FormatVars {
                        full_fp8: Some("1"),
                        drafter_layers: Some("fp8"),
                        target_head: Some("fp8"),
                        draft_head: Some("0"),
                        ..FormatVars::default()
                    },
                )
                .unwrap(),
            ),
        ] {
            println!("\n{name}: {}", f.describe(spec.vocab_size));
            if name == "bf16" {
                // (the state of a lane is the same in every format of the weights)
                for a in arenas(&spec, &f) {
                    let s = a.lane_state.summary;
                    println!(
                        "state of a lane, stage {}: recurrent {:.1} MB live, attention keys+values {} B a token, index {} B a token ({:?}, {:?})",
                        a.rank, s.gdp_live_bytes_per_lane as f64 / 1e6, s.trunk_kv_bytes_per_token, s.trunk_indexer_bytes_per_token,
                        a.lane_state.kv_format, a.lane_state.indexer_format,
                    );
                }
            }
            println!("stage blocks   recurrent attention dense-ffn shared frame  head   fixed  routed/row | draft: layers routed head   (GB)");
            let (mut all, mut draft) = (StepReads::default(), None);
            for a in arenas(&spec, &f) {
                let r = StepReads::of(&a);
                let d = DraftReads::of(&a);
                println!(
                    "{:>5} {:>2}..{:<2} {:>10.3} {:>9.3} {:>9.3} {:>6.3} {:>5.3} {:>5.3} {:>7.3} {:>10.3} | {}",
                    a.rank, a.block_start, a.block_end, gb(r.recurrent), gb(r.attention), gb(r.dense_ffn), gb(r.shared_expert),
                    gb(r.expert_frame), gb(r.target_head), gb(r.fixed()), gb(r.routed_per_row),
                    d.map_or(String::new(), |d| format!("{:.3} {:.3} {:.3}", gb(d.layers()), gb(d.routed), gb(d.head.unwrap()))),
                );
                all = StepReads {
                    recurrent: all.recurrent + r.recurrent,
                    attention: all.attention + r.attention,
                    dense_ffn: all.dense_ffn + r.dense_ffn,
                    shared_expert: all.shared_expert + r.shared_expert,
                    expert_frame: all.expert_frame + r.expert_frame,
                    routed_per_row: all.routed_per_row + r.routed_per_row,
                    target_head: all.target_head + r.target_head,
                };
                draft = draft.or(d);
            }
            let d = draft.unwrap();
            println!(
                "  all        {:>10.3} {:>9.3} {:>9.3} {:>6.3} {:>5.3} {:>5.3} {:>7.3} {:>10.3} | {:.3} {:.3} {:.3}",
                gb(all.recurrent), gb(all.attention), gb(all.dense_ffn), gb(all.shared_expert), gb(all.expert_frame),
                gb(all.target_head), gb(all.fixed()), gb(all.routed_per_row), gb(d.layers()), gb(d.routed), gb(d.head.unwrap()),
            );
            println!(
                "  a draft's layers: input {:.3}, attention {:.3}, router+latent {:.3}, shared {:.3} (GB)",
                gb(d.input), gb(d.attention), gb(d.expert_frame), gb(d.shared_expert),
            );
            totals.push((all, d));
        }
        let (bf16, mode, dense) = (totals[0], totals[1], totals[2]);
        // Checked against the earlier byte study of the same checkpoint: 29.76 GB of fixed weights a step.
        assert!((29.5e9..30.0e9).contains(&(bf16.0.fixed() as f64)), "{}", bf16.0.fixed());
        assert_eq!(mode.0, bf16.0);
        assert_eq!(bf16.1.head.unwrap() - mode.1.head.unwrap(), spec.vocab_size * spec.dim - 2 * spec.vocab_size);
        let saved = bf16.0.fixed() - dense.0.fixed();
        assert!((3.9e9..3.93e9).contains(&(saved as f64)), "{saved}");
        // The recurrent mixers' wide products are nearly all of the 15.1 GB of their weights.
        let mixers = dense.0.recurrent - totals[3].0.recurrent;
        assert!((7.4e9..7.6e9).contains(&(mixers as f64)), "{mixers}");
        assert_eq!(StepReads { recurrent: 0, ..dense.0 }, StepReads { recurrent: 0, ..totals[3].0 });
        // Every large product of the blocks in FP8.
        let (full, full_draft) = totals[4];
        let full_saved = bf16.0.fixed() - full.fixed();
        assert!((13.1e9..13.3e9).contains(&(full_saved as f64)), "{full_saved}");
        assert_eq!((full.target_head, full.routed_per_row, full_draft), (bf16.0.target_head, bf16.0.routed_per_row, mode.1));
        // The drafter's layers are a seventh of a draft with the BF16 head and under a third with
        // the FP8 head; its shared expert, the one matrix pair with an FP8 form in the trunk, is
        // 0.16 GB of them.
        let (draft, fp8_draft) = (bf16.1, mode.1);
        assert_eq!(DraftReads { head: None, ..draft }, DraftReads { head: None, ..fp8_draft });
        let body = (draft.layers() + draft.routed) as f64;
        assert!((0.64e9..0.66e9).contains(&body), "{body}");
        assert!((0.15..0.19).contains(&(body / (body + draft.head.unwrap() as f64))));
        assert!((0.29..0.32).contains(&(body / (body + fp8_draft.head.unwrap() as f64))));
        assert!((0.155e9..0.165e9).contains(&(draft.shared_expert as f64)), "{}", draft.shared_expert);
        // The drafter's layers save a quarter of a GB a depth and leave the target's step alone; the
        // target's head saves a byte a weight, less a scale a row.
        let [drafter, stage3, shared_head] = [5, 6, 7].map(|i| totals[i]);
        assert_eq!(drafter.0, full);
        assert!((0.24e9..0.26e9).contains(&(drafter.1.saved_layers_vs(&bf16.1) as f64)));
        assert_eq!(full.target_head - stage3.0.target_head, spec.vocab_size * spec.dim - 2 * spec.vocab_size);
        assert_eq!(stage3.1.layers(), drafter.1.layers());
        assert_eq!((shared_head.0, shared_head.1.head), (stage3.0, Some(stage3.0.target_head)));
        // What the stage's log line calls saved is the difference to the BF16 arena, part by part.
        let all = StageFormats::resolve(&spec, FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), target_head: Some("fp8"), ..FormatVars::default() }).unwrap();
        for (b, f) in arenas(&spec, &StageFormats::BF16).iter().zip(&arenas(&spec, &all)) {
            let (was, is, saved) = (StepReads::of(b), StepReads::of(f), StepReads::saved(f));
            assert_eq!(StepReads::saved(b), StepReads::default());
            assert_eq!(
                [was.recurrent - is.recurrent, was.attention - is.attention, was.dense_ffn - is.dense_ffn, was.shared_expert - is.shared_expert, was.expert_frame - is.expert_frame, was.target_head - is.target_head],
                [saved.recurrent, saved.attention, saved.dense_ffn, saved.shared_expert, saved.expert_frame, saved.target_head],
                "stage {}",
                b.rank
            );
            assert_eq!(was.fixed() - is.fixed(), saved.fixed());
        }
    }

    #[test]
    fn full_fp8_projections_and_mixers_bf16_account_every_byte_on_nano_and_flash() {
        for (label, spec, cards, ctxs) in [
            ("Nano", nano_spec_for_tests(), 1usize, &[8_192u64, 131_072][..]),
            ("Flash", flash_spec_for_tests(), 4usize, &[8_192u64, 1_048_576][..]),
        ] {
            let full_fmt = StageFormats::resolve(
                &spec,
                FormatVars { full_fp8: Some("1"), draft_head: Some("full-fp8"), ..FormatVars::default() },
            )
            .unwrap();
            let mixed_fmt = StageFormats::resolve(
                &spec,
                FormatVars {
                    full_fp8: Some("1"),
                    draft_head: Some("full-fp8"),
                    mixers_bf16: Some("0,3,20,39"),
                    ..FormatVars::default()
                },
            )
            .unwrap();
            let d = spec.dim;
            let conv_dim = spec.gdp.conv_dim().unwrap();
            let gdp_out = spec.gdp.n_v_heads * spec.gdp.v_head_dim;
            let q_dim = spec.n_heads * spec.head_dim;
            let kv_dim = spec.n_kv_heads * spec.head_dim;
            let d_lat = spec.moe.expert_latent_dim;
            let gdp_delta = (conv_dim * d + gdp_out * d + d * gdp_out)
                - 2 * (conv_dim + gdp_out + d);
            let attn_delta = (q_dim * d + 2 * kv_dim * d + d * q_dim)
                - 2 * (q_dim + 2 * kv_dim + d);
            let latent_delta = (d_lat * d + d * d_lat) - 2 * (d_lat + d);

            for &ctx in ctxs {
                let make_arenas = |fmt: &StageFormats| -> Vec<(StageArenaPlan, u64)> {
                    let budgets: Vec<CardBudget> = (0..cards)
                        .map(|r| {
                            CardBudget::from_dram_bytes(
                                PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(),
                                96 << 30,
                                false,
                            )
                        })
                        .collect();
                    let state = spec.default_state_opts(ctx, 1);
                    let opts = SpecPlacementOpts {
                        state,
                        max_step_rows: 8,
                        tile_rows: 1024,
                        prefix_slots: 0,
                        include_vision: false,
                        include_mtp: true,
                        kernel_code_bytes_per_card: 16 << 20,
                        border_buffers: 2,
                    };
                    let req = PlacementRequest::from_spec_with_formats(&spec, opts, budgets, fmt).unwrap();
                    let pl = plan_placement(&req).unwrap();
                    pl.stages
                        .iter()
                        .map(|st| {
                            let a = StageArenaPlan::plan_with_formats(&spec, &pl, st, state, 1024, 2, 8, fmt).unwrap();
                            (a, st.usable_hbm_bytes - st.session_reserve_bytes)
                        })
                        .collect()
                };

                let bf16 = make_arenas(&StageFormats::BF16);
                let full = make_arenas(&full_fmt);
                let mixed = make_arenas(&mixed_fmt);
                for stage_idx in 0..cards {
                    let (b, _) = &bf16[stage_idx];
                    let (f, f_cap) = &full[stage_idx];
                    let (m, m_cap) = &mixed[stage_idx];
                    assert!(f.total_hbm_bytes <= *f_cap, "{label} s{stage_idx} ctx={ctx} full exceeds usable HBM");
                    assert!(m.total_hbm_bytes <= *m_cap, "{label} s{stage_idx} ctx={ctx} mixed exceeds usable HBM");
                    assert!(f.weight_bytes < b.weight_bytes, "{label} s{stage_idx}: FP8 weights must shrink vs BF16");
                    assert!(f.total_hbm_bytes < b.total_hbm_bytes, "{label} s{stage_idx}: total HBM must shrink vs BF16");

                    let (rb, rf, rm) = (StepReads::of(b), StepReads::of(f), StepReads::of(m));
                    let mut n_gdp_fp8 = 0u64;
                    let mut n_attn_fp8 = 0u64;
                    let mut n_moe = 0u64;
                    let mut n_gdp_esc = 0u64;
                    let mut n_attn_esc = 0u64;
                    for blk in &f.blocks {
                        let escaped = [0usize, 3, 20, 39].contains(&blk.block_idx);
                        match &blk.mixer {
                            MixerWeightsPlan::Gdp(gp) => {
                                assert_eq!(gp.proj_precision, DensePrecision::Fp8);
                                n_gdp_fp8 += 1;
                                if escaped {
                                    n_gdp_esc += 1;
                                }
                            }
                            MixerWeightsPlan::SparseMqa(sp) => {
                                assert_eq!(sp.proj_precision, DensePrecision::Fp8);
                                n_attn_fp8 += 1;
                                if escaped {
                                    n_attn_esc += 1;
                                }
                            }
                        }
                        if let FfnWeightsPlan::ShortcutMoe(mp) = &blk.ffn {
                            assert_eq!(mp.latent_precision, DensePrecision::Fp8);
                            n_moe += 1;
                        }
                    }
                    assert_eq!(rb.recurrent - rf.recurrent, n_gdp_fp8 * gdp_delta, "{label} s{stage_idx}");
                    assert_eq!(rb.attention - rf.attention, n_attn_fp8 * attn_delta, "{label} s{stage_idx}");
                    assert_eq!(rb.expert_frame - rf.expert_frame, n_moe * latent_delta, "{label} s{stage_idx}");
                    assert_eq!(rf.target_head, rb.target_head);
                    assert_eq!(rf.routed_per_row, rb.routed_per_row);
                    assert_eq!(rm.recurrent - rf.recurrent, n_gdp_esc * gdp_delta, "{label} s{stage_idx}");
                    assert_eq!(rm.attention - rf.attention, n_attn_esc * attn_delta, "{label} s{stage_idx}");
                    assert_eq!(rm.expert_frame, rf.expert_frame);
                    assert_eq!(rm.dense_ffn, rf.dense_ffn);
                    assert_eq!(rm.shared_expert, rf.shared_expert);
                    assert_eq!(StepReads::saved(f).fixed(), rb.fixed() - rf.fixed(), "{label} s{stage_idx}");
                }
            }
        }
    }

    #[test]
    fn stage3_target_head_and_drafter_layers_fp8_account_every_byte_on_nano_and_flash() {
        for (label, spec, cards, ctxs) in [
            ("Nano", nano_spec_for_tests(), 1usize, &[8_192u64, 131_072][..]),
            ("Flash", flash_spec_for_tests(), 4usize, &[8_192u64, 1_048_576][..]),
        ] {
            let d = spec.dim;
            let v = spec.vocab_size;
            let q_dim = spec.n_heads * spec.head_dim;
            let kv_dim = spec.n_kv_heads * spec.head_dim;
            let d_lat = spec.moe.expert_latent_dim;
            let d_sh = spec.moe.shared_hidden_dim().unwrap();
            let n_mtp = spec.mtp_weights.as_ref().unwrap().layers.len() as u64;

            let head_delta = v * d - 2 * v;
            let linear_delta = d * (2 * d) - 2 * d;
            let mtp_attn_delta = (q_dim * d + 2 * kv_dim * d + d * q_dim) - 2 * (q_dim + 2 * kv_dim + d);
            let mtp_moe_delta =
                (d_lat * d + d * d_lat + d_sh * d + d * d_sh) - 2 * (d_lat + d + d_sh + d);
            let drafter_delta = linear_delta + n_mtp * (mtp_attn_delta + mtp_moe_delta);

            let stage3_fmt = StageFormats::resolve(
                &spec,
                FormatVars {
                    full_fp8: Some("1"),
                    drafter_layers: Some("fp8"),
                    target_head: Some("fp8"),
                    draft_head: Some("0"),
                    ..FormatVars::default()
                },
            )
            .unwrap();
            let full_no_s3 = StageFormats::resolve(
                &spec,
                FormatVars {
                    full_fp8: Some("1"),
                    draft_head: Some("0"),
                    ..FormatVars::default()
                },
            )
            .unwrap();

            for &ctx in ctxs {
                // The last card's arena in `fmt` with the blocks it has in a load in `placed`.
                let make_last = |placed: &StageFormats, fmt: &StageFormats| -> (StageArenaPlan, u64) {
                    let budgets: Vec<CardBudget> = (0..cards)
                        .map(|r| {
                            CardBudget::from_dram_bytes(
                                PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap(),
                                96 << 30,
                                false,
                            )
                        })
                        .collect();
                    let state = spec.default_state_opts(ctx, 1);
                    let opts = SpecPlacementOpts {
                        state,
                        max_step_rows: 8,
                        tile_rows: 1024,
                        prefix_slots: 0,
                        include_vision: false,
                        include_mtp: true,
                        kernel_code_bytes_per_card: 16 << 20,
                        border_buffers: 2,
                    };
                    let req = PlacementRequest::from_spec_with_formats(&spec, opts, budgets, placed).unwrap();
                    let pl = plan_placement(&req).unwrap();
                    let last = pl.stages.last().unwrap();
                    let a = StageArenaPlan::plan_with_formats(&spec, &pl, last, state, 1024, 2, 8, fmt).unwrap();
                    (a, last.usable_hbm_bytes - last.session_reserve_bytes)
                };

                let (own, own_cap) = make_last(&stage3_fmt, &stage3_fmt);
                assert!(own.total_hbm_bytes <= own_cap, "{label} ctx={ctx} exceeds usable HBM");
                // The same blocks in both, for the smaller parts may leave room for one block more.
                let (base, _) = make_last(&full_no_s3, &full_no_s3);
                let (s3, s3_cap) = make_last(&full_no_s3, &stage3_fmt);
                assert!(s3.total_hbm_bytes <= s3_cap, "{label} ctx={ctx} exceeds usable HBM");
                assert!(s3.kept_scores.is_some(), "{label} FP8 target head must keep scores");
                let (rb, rs) = (StepReads::of(&base), StepReads::of(&s3));
                let (db, ds) = (DraftReads::of(&base).unwrap(), DraftReads::of(&s3).unwrap());
                assert_eq!(rb.target_head - rs.target_head, head_delta, "{label}");
                assert_eq!(rb.fixed() - rs.fixed(), head_delta, "{label}");
                assert_eq!(ds.saved_layers_vs(&db), drafter_delta, "{label}");
                assert_eq!(ds.head, Some(rs.target_head), "{label}: shared FP8 target/draft head");
                let shrank = base.weight_bytes - s3.weight_bytes;
                let expected = head_delta + drafter_delta;
                assert!(
                    shrank <= expected + 256 && expected <= shrank + 16 * 128,
                    "{label} ctx={ctx}: shrank {shrank} vs expected {expected}"
                );
            }
        }
    }
}
