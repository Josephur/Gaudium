//! The pieces a schedule is made of: tile counts, banks, compact trains, and the order of the programs.

use super::BankStorage;
use super::paired_v2::PairedPart;
use super::plan::WidePlan;
use super::programs_v2::V2ChunkPart;
use super::sram::{ExpertSramMap, ExpertSramUser, SramPhase};
use crate::engine::direct_dense;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{CompactTrain, Operation};
use g2cf_mme_desc::{BLayout, Input};

/// Safe ceiling on total `CompactTrain` runs across one wide MoE block pass.
pub(super) const MAX_COMPACT_TRAINS_TOTAL: u32 = 480;

/// Maximum per-core histogram blocks for 3-pass wide grouping (`T > 64`).
pub(super) const WIDE_GROUP_CORES: u32 = 24;

/// Counts exact plain MME descriptors emitted by `direct_dense::bf16_nk_by` across `row_blocks(m)`.
pub(super) fn count_bf16_nk_tiles(m: u32, k: u32, n: u32) -> Result<u32, String> {
    let mut total = 0u32;
    let fake_a = 0x1001_6008_0000_0000u64;
    let fake_b = fake_a + 0x2000_0000;
    let fake_c = fake_b + 0x2000_0000;
    let b_bytes = u64::from(n) * u64::from(k) * 2;
    let sb = g2cf_exec::arena::Arena::hbm(fake_b, b_bytes)
        .map_err(|e| format!("{e:?}"))?
        .backing();
    for (_first, rows) in direct_dense::row_blocks(m) {
        let sa = g2cf_exec::arena::Arena::hbm(fake_a, u64::from(rows) * u64::from(k) * 2)
            .map_err(|e| format!("{e:?}"))?
            .backing();
        let sc = g2cf_exec::arena::Arena::hbm(fake_c, u64::from(rows) * u64::from(n) * 2)
            .map_err(|e| format!("{e:?}"))?
            .backing();
        let g = direct_dense::bf16_nk_by(direct_dense::ROUTED_COLUMNS, rows, k, n, [sa, sb, sc])
            .map_err(|e| format!("{e:?}"))?;
        total += g.tile_count();
    }
    Ok(total)
}

/// Counts exact plain MME descriptors emitted by `direct_dense::fp8_nk_by` across `row_blocks(m)`.
pub(super) fn count_fp8_nk_tiles(m: u32, k: u32, n: u32) -> Result<u32, String> {
    let mut total = 0u32;
    let fake_a = 0x1001_6008_0000_0000u64;
    let fake_b = fake_a + 0x2000_0000;
    let fake_c = fake_b + 0x2000_0000;
    let b_bytes = u64::from(n) * u64::from(k);
    let sb = g2cf_exec::arena::Arena::hbm(fake_b, b_bytes)
        .map_err(|e| format!("{e:?}"))?
        .backing();
    for (_first, rows) in direct_dense::row_blocks(m) {
        let sa = g2cf_exec::arena::Arena::hbm(fake_a, u64::from(rows) * u64::from(k))
            .map_err(|e| format!("{e:?}"))?
            .backing();
        let sc = g2cf_exec::arena::Arena::hbm(fake_c, u64::from(rows) * u64::from(n) * 2)
            .map_err(|e| format!("{e:?}"))?
            .backing();
        let g = direct_dense::fp8_nk_by(direct_dense::ROUTED_COLUMNS, rows, k, n, [sa, sb, sc])
            .map_err(|e| format!("{e:?}"))?;
        total += g.tile_count();
    }
    Ok(total)
}

/// Counts exact plain MME descriptors emitted by `direct_dense::f32_rows` (`BLayout::Nk`).
pub(super) fn count_f32_nk_tiles(m: u32, k: u32, n: u32) -> Result<u32, String> {
    let fake_a = 0x1001_6008_0000_0000u64;
    let fake_b = fake_a + 0x2000_0000;
    let fake_c = fake_b + 0x2000_0000;
    let sa = g2cf_exec::arena::Arena::hbm(fake_a, u64::from(m) * u64::from(k) * 2)
        .map_err(|e| format!("{e:?}"))?
        .backing();
    let sb = g2cf_exec::arena::Arena::hbm(fake_b, u64::from(n) * u64::from(k) * 2)
        .map_err(|e| format!("{e:?}"))?
        .backing();
    let sc = g2cf_exec::arena::Arena::hbm(fake_c, u64::from(m) * u64::from(n) * 4)
        .map_err(|e| format!("{e:?}"))?
        .backing();
    let ops = direct_dense::f32_rows(m, k, n, BLayout::Nk, [sa, sb, sc])
        .map_err(|e| format!("{e:?}"))?;
    Ok(ops
        .iter()
        .map(|op| match op {
            Operation::Fp32(g) => g.tile_count(),
            Operation::Gemm(g) => g.tile_count(),
            _ => 0,
        })
        .sum())
}

pub(super) fn resolve_sram_pair(
    storage: BankStorage,
    bank_bytes: u64,
    bank_in_sram: bool,
    hbm_slab: Option<Span>,
    users: [ExpertSramUser; 2],
) -> Result<[Span; 2], String> {
    if bank_in_sram {
        let BankStorage::SramBDoubleBuffer { sram_arena } = storage else {
            return Err("internal: bank_in_sram requires SramBDoubleBuffer".into());
        };
        let mut map = ExpertSramMap::new(sram_arena)?;
        let b0 = map.reserve(users[0], SramPhase::ExpertMoe, 0, bank_bytes)?;
        let b1 = map.reserve(users[1], SramPhase::ExpertMoe, bank_bytes, bank_bytes)?;
        Ok([b0, b1])
    } else {
        let slab = hbm_slab.ok_or("internal: missing HBM bank slab")?;
        let b0 = slab.subspan(0, bank_bytes).map_err(|e| format!("hbm bank0: {e}"))?;
        let b1 = slab.subspan(bank_bytes, bank_bytes).map_err(|e| format!("hbm bank1: {e}"))?;
        Ok([b0, b1])
    }
}

pub(super) fn resolve_banks(
    storage: BankStorage,
    plan: &WidePlan,
    hbm_slab: Option<Span>,
) -> Result<Vec<Span>, String> {
    if plan.bank_in_sram {
        let pair = resolve_sram_pair(
            storage,
            plan.bank_bytes,
            true,
            None,
            [ExpertSramUser::Bf16Bank0, ExpertSramUser::Bf16Bank1],
        )?;
        Ok(pair.to_vec())
    } else {
        let slab = hbm_slab.ok_or("internal: missing HBM bank slab")?;
        let mut out = Vec::with_capacity(plan.bank_count as usize);
        for i in 0..plan.bank_count {
            let off = u64::from(i) * plan.bank_bytes;
            out.push(
                slab.subspan(off, plan.bank_bytes)
                    .map_err(|e| format!("hbm bank {i}: {e}"))?,
            );
        }
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_compact_train(
    k: u32,
    n: u32,
    slot_rows: u32,
    s_wave: u32,
    a: Span,
    bank: Span,
    w_exp: u32,
    stride_bytes: u32,
    c: Span,
    route_slice: Span,
    bank_in_sram: bool,
) -> Result<CompactTrain, String> {
    let runs = [(s_wave, Input::Bf16)];
    if bank_in_sram {
        CompactTrain::with_layout(
            k,
            n,
            slot_rows,
            s_wave,
            &runs,
            a,
            bank,
            w_exp,
            stride_bytes,
            c,
            route_slice,
            BLayout::Kn,
            [k, n, n],
        )
        .map_err(|e| format!("CompactTrain::with_layout(SRAM k={k} n={n} h={slot_rows} s={s_wave}): {e:?}"))
    } else {
        CompactTrain::new(k, n, slot_rows, s_wave, &runs, a, bank, w_exp, stride_bytes, c, route_slice)
            .map_err(|e| format!("CompactTrain::new(HBM k={k} n={n} h={slot_rows} s={s_wave}): {e:?}"))
    }
}

/// One routed weight-piece operation (`mxfp4_deq_sel` -> `CompactTrain`) inside a sub-program.
#[derive(Clone, Copy, Debug)]
pub(super) struct TrainOp {
    pub(super) is_w2: bool,
    pub(super) wave: u32,
    pub(super) piece: u32,
    /// Word offset inside `routed_span` (`* 4` bytes).
    pub(super) route_word_off: u32,
}

/// Specification of one sub-program within a [`WideMoeSchedule`].
#[derive(Clone, Debug)]
pub(super) enum SubProg {
    /// Complete prompt waves with explicit weight and activation reuse.
    Chain { first: u32, end: u32, reuse: [Span; 3] },
    /// Mode 0 (`T <= 16`): fused SSA sub-program holding optional `pre` (first sub-program),
    /// optional `NcRelu2[_P2]` BEFORE `w2_ops` (when `w1` spanned >1 sub-program so `h_full` is
    /// already 100% populated), `<= bank_count` disjoint `w1` trains, optional `NcRelu2[_P2]`
    /// AFTER `w1_ops` (when all `w1` waves fit inside this single sub-program), `<= bank_count`
    /// disjoint `w2` trains, and optional `post` (when all `w2` waves fit inside this single
    /// sub-program).
    Mode0 {
        with_pre: bool,
        with_relu_before_w2: bool,
        w1_ops: Vec<TrainOp>,
        with_relu_after_w1: bool,
        w2_ops: Vec<TrainOp>,
        with_post: bool,
    },
    /// Mode 1 (`T > 16`) plain pre-routing sub-program (0 CompactTrains):
    /// `h_shortcut + router + down_proj + nc_route + nc_wave_{plan|count+sum+place} + moe_mgather`.
    Mode1Pre,
    /// Mode 1 Nano (`p_w1 == 1 && p_w2 == 1`): 1 full wave (`w1` on bank0 -> `NcRelu2` -> `w2` on bank1).
    Mode1WaveFull { w1: TrainOp, w2: TrainOp },
    /// Mode 1 Flash (`p_w1 == 2`): `w1` pieces `q=0,1` on banks `0,1` -> `NcRelu2P2`.
    Mode1WaveW1 { ops: Vec<TrainOp> },
    /// Mode 1 Flash (`p_w2 == 2`): `w2` pieces `q=0,1` on banks `0,1`.
    Mode1WaveW2 { ops: Vec<TrainOp> },
    /// Mode 1 plain post sub-program (0 CompactTrains): all post ops in 1 DAG (`T <= 256`).
    Mode1PostAll,
    /// Mode 1 wide (`T > 256`) plain post split into 3 `< 128`-increment DAGs:
    /// routed (`combine + norm + up_proj`), shared-1 (`sh_rn + sh_w1`), shared-2 (`sh_act + sh_w2 + write`).
    Mode1PostRouted,
    Mode1PostShared1,
    Mode1PostShared2,
    /// Standalone plain pre-routing + `V2Split2Row` sub-program before staged multi-chunk V2 waves,
    /// keeping `V2Chunk` sub-programs passthrough-free so full chunks share one Compact run table.
    V2Pre,
    /// Single-node 128-byte-aligned compute eDMA copy staging one chunk's route words from the
    /// planner's staging slab into the shared active route window before `V2Chunk`.
    V2RouteCopy { word_off: u32, copy_bytes: u32 },
    /// V2 FP8-143 living-row chunk sub-program (`prepare_tiled_windows_reusing` over 2 banks):
    /// `T = 1..=8` runs in 1 single sub-program (`with_pre = true, with_post = true`);
    /// wide prompts (`T = 16..=1,024`) split cleanly into `<= 2,048`-row chunks so `s_h`/`s_a2`
    /// stay strictly SSA inside every sub-program while banks `0, 1` alternate with explicit WAR edges.
    V2Chunk(V2ChunkPart),
    /// Final plain post sub-program for multi-chunk V2 (`n_chunks > 1`):
    /// `V2Comb2Row + GaRmsNorm + up_proj + shared expert + NcWresWrite2[_S]` (0 bank reuse).
    V2Post,
    /// Two runs of waves of a wide prompt with one activation laid over the other's products (2 banks).
    V2Paired(PairedPart),
    /// Final program behind paired chunks: what [`Self::V2Post`] holds without the shared expert.
    V2PairedPost,
}

pub(super) fn build_subprogs(plan: &WidePlan) -> Vec<SubProg> {
    let mut out = Vec::new();
    let mut cursor = 0u32;
    if plan.layout_mode == 0 {
        // Mode 0 (`T <= 16`): nc_wave_plan emits all w1 waves first, then all w2 waves.
        let mut all_w1 = Vec::with_capacity((plan.n_waves * plan.p_w1) as usize);
        for wave in 0..plan.n_waves {
            for piece in 0..plan.p_w1 {
                all_w1.push(TrainOp { is_w2: false, wave, piece, route_word_off: cursor });
                cursor += plan.s_wave;
            }
        }
        let mut all_w2 = Vec::with_capacity((plan.n_waves * plan.p_w2) as usize);
        for wave in 0..plan.n_waves {
            for piece in 0..plan.p_w2 {
                all_w2.push(TrainOp { is_w2: true, wave, piece, route_word_off: cursor });
                cursor += plan.s_wave;
            }
        }
        let nb = plan.bank_count as usize;
        if all_w1.len() + all_w2.len() <= nb {
            // Everything fits in ONE single SSA PreparedDag (T=1 B1 on Nano & Flash)!
            // All w1 waves cover h_full 100%, and all w2 waves cover yb 100%.
            out.push(SubProg::Mode0 {
                with_pre: true,
                with_relu_before_w2: false,
                w1_ops: all_w1,
                with_relu_after_w1: true,
                w2_ops: all_w2,
                with_post: true,
            });
        } else {
            // Keep w1 and w2 sub-programs cleanly separated whenever either phase spans >1
            // sub-program so whole-buffer readers (`NcRelu2` on `h_full`, `DirectMcombPieces` on
            // `yb`) NEVER overhang a partial sub-buffer writer inside the same PreparedDag!
            let w1_single = all_w1.len() <= nb;
            let w2_single = all_w2.len() <= nb;

            let mut i1 = 0usize;
            let mut first = true;
            while i1 < all_w1.len() {
                let take1 = (all_w1.len() - i1).min(nb);
                let w1_slice = all_w1[i1..i1 + take1].to_vec();
                i1 += take1;
                out.push(SubProg::Mode0 {
                    with_pre: first,
                    with_relu_before_w2: false,
                    w1_ops: w1_slice,
                    with_relu_after_w1: w1_single,
                    w2_ops: Vec::new(),
                    with_post: false,
                });
                first = false;
            }

            let mut i2 = 0usize;
            let mut first_w2 = true;
            while i2 < all_w2.len() {
                let take2 = (all_w2.len() - i2).min(nb);
                let w2_slice = all_w2[i2..i2 + take2].to_vec();
                i2 += take2;
                out.push(SubProg::Mode0 {
                    with_pre: false,
                    with_relu_before_w2: !w1_single && first_w2,
                    w1_ops: Vec::new(),
                    with_relu_after_w1: false,
                    w2_ops: w2_slice,
                    with_post: w2_single,
                });
                first_w2 = false;
            }

            if !w2_single {
                out.push(SubProg::Mode1PostAll);
            }
        }
    } else {
        // Mode 1 (`T > 16`): nc_wave_plan/place emits interleaved [w1 pieces, w2 pieces] per wave!
        out.push(SubProg::Mode1Pre);
        for wave in 0..plan.n_waves {
            let mut w1_ops = Vec::with_capacity(plan.p_w1 as usize);
            for piece in 0..plan.p_w1 {
                w1_ops.push(TrainOp { is_w2: false, wave, piece, route_word_off: cursor });
                cursor += plan.s_wave;
            }
            let mut w2_ops = Vec::with_capacity(plan.p_w2 as usize);
            for piece in 0..plan.p_w2 {
                w2_ops.push(TrainOp { is_w2: true, wave, piece, route_word_off: cursor });
                cursor += plan.s_wave;
            }
            if plan.p_w1 == 1 && plan.p_w2 == 1 {
                out.push(SubProg::Mode1WaveFull { w1: w1_ops[0], w2: w2_ops[0] });
            } else {
                out.push(SubProg::Mode1WaveW1 { ops: w1_ops });
                out.push(SubProg::Mode1WaveW2 { ops: w2_ops });
            }
        }
        if plan.rows <= 256 {
            out.push(SubProg::Mode1PostAll);
        } else {
            out.push(SubProg::Mode1PostRouted);
            out.push(SubProg::Mode1PostShared1);
            out.push(SubProg::Mode1PostShared2);
        }
    }
    debug_assert_eq!(cursor, plan.total_route_words());
    out
}
