//! The steps every FP8 program is put together from: routing, the plan of the slots, and the waves.

use super::pieces::WIDE_GROUP_CORES;
use super::plan_v2::{V2ScratchLayout, V2WidePlan};
use super::schedule::{V2CompactPlan, WideMoeSchedule};
use crate::engine::direct_dense;
use crate::engine::nemochonk::cards::fp8_linear::emit_fp8_linear_bf16;
use crate::engine::nemochonk::experts::direct_kernels::{
    space_1d, space_3d_balanced, space_interleaved_24, KernelLauncher, K,
};
use crate::engine::nemochonk::experts::moe::{emit_bf16_nk_rows, MoeBlockConfig};
use crate::engine::nemochonk::experts::weights::{DensePrecision, MoeWeightSpans, SpanSlice, V2Fp8WeightSpans, V2Matrices};
use crate::engine::w4::v2_w2_chunks_shift;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{CompactTrain, Node, Operation};
use g2cf_exec::tpc::Launch;
use g2cf_mme_desc::{BLayout, Fp32Gemm, Fp32Matrix, Fp8Matrix, Input};

/// What the steps of one FP8 program share.
pub(super) struct V2Steps<'a> {
    pub(super) launcher: &'a dyn KernelLauncher,
    pub(super) cfg: &'a MoeBlockConfig,
    pub(super) w: &'a MoeWeightSpans,
    pub(super) vp: V2WidePlan,
    pub(super) sc: V2ScratchLayout,
    pub(super) v2: V2Fp8WeightSpans,
    scratch: Span,
    /// The first and second FP8 split of the routed experts and the activation of the shared one,
    /// where they lie in SRAM instead of `scratch`.
    routed: [Option<Span>; 2],
    shared: Option<Span>,
    v2_compact: Option<(V2CompactPlan, Span)>,
}

/// The two weight banks of a program. They are written in turn, each only after the products that
/// read it last.
// TODO(proof #1217): a bank is written again only after every product that read it, and
// first only after the plan that says what belongs in it.
pub(super) struct BankTurns<'r> {
    banks: [Span; 2],
    readers: &'r mut [Vec<usize>; 2],
    plan: Option<usize>,
    used: [bool; 2],
    turn: usize,
}

impl<'r> BankTurns<'r> {
    pub(super) fn new(banks: [Span; 2], readers: &'r mut [Vec<usize>; 2], plan: Option<usize>) -> Self {
        Self { banks, readers, plan, used: [false; 2], turn: 0 }
    }

    /// The next bank, and what its unpack waits for.
    fn next(&mut self) -> (usize, Span, Vec<usize>) {
        let at = self.turn & 1;
        self.turn += 1;
        let mut after = std::mem::take(&mut self.readers[at]);
        if !std::mem::replace(&mut self.used[at], true) {
            if let Some(plan) = self.plan.filter(|p| !after.contains(p)) {
                after.push(plan);
            }
        }
        (at, self.banks[at], after)
    }

    /// Whoever waits for these waits for every product of the program so far.
    pub(super) fn last_readers(&self) -> Vec<usize> {
        self.readers.concat()
    }
}

/// How far the plan of the slots is.
pub(super) enum SlotPlan {
    Placed(usize),
    /// Rows are counted and summed; [`V2Steps::place`] is left.
    Summed(usize),
}

pub(super) fn part(s: Span, at: u64, bytes: u64) -> Result<Span, String> {
    s.subspan(at, bytes).map_err(|e| format!("V2 experts: {bytes} B at {at}: {e}"))
}

pub(super) fn push(nodes: &mut Vec<Node>, launch: Launch, after: Vec<usize>) -> usize {
    nodes.push(Node { op: Operation::Tpc(launch), after });
    nodes.len() - 1
}

impl<'a> V2Steps<'a> {
    pub(super) fn of(
        sched: &WideMoeSchedule,
        launcher: &'a dyn KernelLauncher,
        cfg: &'a MoeBlockConfig,
        w: &'a MoeWeightSpans,
    ) -> Result<Self, String> {
        let (_, sc, v2) = sched.v2.ok_or("internal: V2 steps of a schedule without V2 experts")?;
        let (routed, shared) = (sched.routed_activation, sched.shared_activation);
        let v2_compact = sched.v2_compact.map(|vc| (vc, sched.routed_span));
        Ok(Self { routed, shared, v2_compact, ..Self::new(launcher, cfg, w, sc, v2, sched.scratch) })
    }

    pub(super) fn new(
        launcher: &'a dyn KernelLauncher,
        cfg: &'a MoeBlockConfig,
        w: &'a MoeWeightSpans,
        sc: V2ScratchLayout,
        v2: V2Fp8WeightSpans,
        scratch: Span,
    ) -> Self {
        Self {
            launcher,
            cfg,
            w,
            vp: sc.plan,
            sc,
            v2,
            scratch,
            routed: [None; 2],
            shared: None,
            v2_compact: None,
        }
    }

    /// What the first products of the experts read.
    pub(super) fn first_split(&self) -> Result<Span, String> {
        self.routed[0].map_or_else(|| self.bind(self.sc.a1_fp8), Ok)
    }

    /// What the second products of the experts read.
    pub(super) fn second_split(&self) -> Result<Span, String> {
        self.routed[1].map_or_else(|| self.bind(self.sc.s_a2), Ok)
    }

    /// What the second product of the shared expert reads.
    pub(super) fn shared_activation(&self) -> Result<Span, String> {
        super::super::activation::panel(self.shared, self.vp.rows, self.scratch, self.sc.sh_a)
    }

    pub(super) fn bind(&self, slice: SpanSlice) -> Result<Span, String> {
        slice.bind(self.scratch)
    }

    /// Reads the residuals and norms them for the router and the experts.
    pub(super) fn read_shortcut(&self, r_block_in: Span, after: Vec<usize>, nodes: &mut Vec<Node>) -> Result<(Span, Vec<usize>), String> {
        let (cfg, w, rows) = (self.cfg, self.w, self.vp.rows);
        let h_shortcut = self.bind(self.sc.h_shortcut)?;
        let l = self.launcher.launch(
            K::NcWresReadNorm,
            &[
                (r_block_in, &[cfg.dim, cfg.num_streams, rows]),
                (w.shortcut_read_logit, &[cfg.num_streams]),
                (w.shortcut_norm_w, &[cfg.dim]),
                (h_shortcut, &[cfg.dim, rows]),
            ],
            &[cfg.norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        Ok((h_shortcut, vec![push(nodes, l, after)]))
    }

    /// The products of the router and of the projection into the experts' width.
    pub(super) fn router_and_down(&self, h_shortcut: Span, after: &[usize], nodes: &mut Vec<Node>) -> Result<[Vec<usize>; 2], String> {
        let (cfg, rows) = (self.cfg, self.vp.rows);
        let logits = self.bind(self.sc.logits)?;
        let ops = direct_dense::f32_rows(rows, cfg.dim, cfg.num_experts, BLayout::Nk, [h_shortcut, self.w.gate_w, logits])
            .map_err(|e| format!("v2 router f32_rows({rows}, {}, {}): {e:?}", cfg.dim, cfg.num_experts))?;
        let first = nodes.len();
        nodes.extend(ops.into_iter().map(|op| Node { op, after: after.to_vec() }));
        let router = (first..nodes.len()).collect();
        Ok([router, self.down_only(h_shortcut, after, nodes)?])
    }

    /// Projection into the experts' latent width without running the router GEMM.
    pub(super) fn down_only(&self, h_shortcut: Span, after: &[usize], nodes: &mut Vec<Node>) -> Result<Vec<usize>, String> {
        let (cfg, sc, w) = (self.cfg, &self.sc, self.w);
        let work = [sc.down_fp8, sc.down_sx, sc.down_raw];
        let to = [h_shortcut, w.down_proj_w, self.bind(sc.z_lat)?];
        self.latent_product([cfg.dim, cfg.latent_dim], to, w.down_proj_scale, work, after, nodes)
    }

    /// A product between the model's width and the experts', in the format of its weights.
    // TODO(proof #1217): FP8 weights are never multiplied without their scales.
    pub(super) fn latent_product(
        &self,
        [k, n]: [u32; 2],
        [x, weights, out]: [Span; 3],
        scale: Option<Span>,
        [fp8, sx, raw]: [Option<SpanSlice>; 3],
        after: &[usize],
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let rows = self.vp.rows;
        match self.cfg.latent_precision {
            DensePrecision::Bf16 => emit_bf16_nk_rows(rows, k, n, [x, weights, out], after, nodes),
            DensePrecision::Fp8 => {
                let missing = "FP8 V2 MoE: a latent projection without its scale or scratch";
                let work = |s: Option<SpanSlice>| self.bind(s.ok_or(missing)?);
                let (fp8, sx, raw) = (work(fp8)?, work(sx)?, work(raw)?);
                emit_fp8_linear_bf16(
                    self.launcher, rows, k, n, x, weights, scale.ok_or(missing)?, fp8, sx, raw, out, after, nodes,
                )
            }
        }
    }

    /// Output span where `V2RoutePlanR` / `V2PlanPlaceR` publishes all `vc.total_route_words`
    /// (`staging` when multi-chunk route staging is active, otherwise `routed_span` directly).
    fn route_plan_output(&self) -> Option<(V2CompactPlan, Span)> {
        self.v2_compact
            .map(|(vc, active)| (vc, vc.staged_routes.unwrap_or(active)))
    }

    /// Picks the experts of every row and plans the slots, up to the last pass where there are three.
    pub(super) fn route(&self, router: Vec<usize>, nodes: &mut Vec<Node>) -> Result<SlotPlan, String> {
        let (cfg, vp, sc) = (self.cfg, &self.vp, &self.sc);
        let (rows, e, kr) = (vp.rows, cfg.num_experts, cfg.top_k);
        let [logits, ids, rw_in] = [self.bind(sc.logits)?, self.bind(sc.ids)?, self.bind(sc.rw_in)?];
        let l = self.launcher.launch(
            K::NcRoute,
            &[(logits, &[e, rows]), (self.w.router_biases, &[e]), (ids, &[kr, rows]), (rw_in, &[kr, rows])],
            &[kr, cfg.routed_scale.to_bits(), cfg.router_flags()],
            space_1d(rows)?,
        )?;
        let routed = push(nodes, l, router);
        self.plan_slots(vec![routed], nodes)
    }

    /// Plans slots from `ids` and `rw_in` (after `NcRoute`, or from uploaded forced routes in diagnostics).
    pub(super) fn plan_slots(&self, after: Vec<usize>, nodes: &mut Vec<Node>) -> Result<SlotPlan, String> {
        let (cfg, vp, sc) = (self.cfg, &self.vp, &self.sc);
        let (rows, e, kr) = (vp.rows, cfg.num_experts, cfg.top_k);
        let [ids, rw_in, rw_sorted] = [self.bind(sc.ids)?, self.bind(sc.rw_in)?, self.bind(sc.rw_sorted)?];
        if !vp.use_3pass_plan {
            let l = if let Some((vc, route_out)) = self.route_plan_output() {
                self.launcher.launch(
                    K::V2RoutePlanR,
                    &[
                        (ids, &[kr, rows]),
                        (rw_in, &[kr, rows]),
                        (self.v2.exp_meta, &[4, e]),
                        (self.bind(sc.row_map)?, &[vp.m_total()]),
                        (self.bind(sc.slot_map)?, &[4, kr, rows]),
                        (rw_sorted, &[kr, rows]),
                        (self.bind(sc.slot_meta)?, &[4, vp.n_slots]),
                        (route_out, &[vc.total_route_words]),
                    ],
                    &[vp.h_shift | (vp.d_lat << 16), vp.n_slots, vc.pack_wc(vp.w_exp)],
                    space_1d(1)?,
                )?
            } else {
                self.launcher.launch(
                    K::V2RoutePlan,
                    &[
                        (ids, &[kr, rows]),
                        (rw_in, &[kr, rows]),
                        (self.v2.exp_meta, &[4, e]),
                        (self.bind(sc.row_map)?, &[vp.m_total()]),
                        (self.bind(sc.slot_map)?, &[4, kr, rows]),
                        (rw_sorted, &[kr, rows]),
                        (self.bind(sc.slot_meta)?, &[4, vp.n_slots]),
                    ],
                    &[vp.h_shift | (vp.d_lat << 16), vp.n_slots],
                    space_1d(1)?,
                )?
            };
            return Ok(SlotPlan::Placed(push(nodes, l, after)));
        }
        let g = WIDE_GROUP_CORES.min(rows);
        let (hist, before) = self.group_sums()?;
        let l = self.launcher.launch(
            K::V2PlanCount,
            &[(ids, &[kr, rows]), (rw_in, &[kr, rows]), (hist, &[e, g]), (rw_sorted, &[kr, rows])],
            &[rows.div_ceil(g)],
            space_1d(g)?,
        )?;
        let counted = push(nodes, l, after);
        let l = self.launcher.launch(K::NcWaveSum, &[(hist, &[e, g]), (before, &[e, g + 1])], &[], space_1d(1)?)?;
        Ok(SlotPlan::Summed(push(nodes, l, vec![counted])))
    }

    fn group_sums(&self) -> Result<(Span, Span), String> {
        let missing = "internal: 3-pass V2 plan without its sums";
        Ok((self.bind(self.sc.hist.ok_or(missing)?)?, self.bind(self.sc.before.ok_or(missing)?)?))
    }

    /// The last pass of the plan. Gives the node after which the slots are known.
    pub(super) fn place(&self, plan: SlotPlan, nodes: &mut Vec<Node>) -> Result<usize, String> {
        let summed = match plan {
            SlotPlan::Placed(done) => return Ok(done),
            SlotPlan::Summed(summed) => summed,
        };
        let (cfg, vp, sc) = (self.cfg, &self.vp, &self.sc);
        let (rows, e, kr) = (vp.rows, cfg.num_experts, cfg.top_k);
        let g = WIDE_GROUP_CORES.min(rows);
        let pack_hd = vp.h_shift | (vp.d_lat << 16);
        let pack_ts = rows.div_ceil(g) | (vp.n_slots.div_ceil(g) << 16);
        let l = if let Some((vc, route_out)) = self.route_plan_output() {
            self.launcher.launch(
                K::V2PlanPlaceR,
                &[
                    (self.bind(sc.ids)?, &[kr, rows]),
                    (self.v2.exp_meta, &[4, e]),
                    (self.group_sums()?.1, &[e, g + 1]),
                    (self.bind(sc.row_map)?, &[vp.m_total()]),
                    (self.bind(sc.slot_map)?, &[4, kr, rows]),
                    (self.bind(sc.slot_meta)?, &[4, vp.n_slots]),
                    (route_out, &[vc.total_route_words]),
                ],
                &[pack_hd, vp.n_slots, pack_ts, vc.pack_wc(vp.w_exp)],
                space_1d(g)?,
            )?
        } else {
            self.launcher.launch(
                K::V2PlanPlace,
                &[
                    (self.bind(sc.ids)?, &[kr, rows]),
                    (self.v2.exp_meta, &[4, e]),
                    (self.group_sums()?.1, &[e, g + 1]),
                    (self.bind(sc.row_map)?, &[vp.m_total()]),
                    (self.bind(sc.slot_map)?, &[4, kr, rows]),
                    (self.bind(sc.slot_meta)?, &[4, vp.n_slots]),
                ],
                &[pack_hd, vp.n_slots, pack_ts],
                space_1d(g)?,
            )?
        };
        Ok(push(nodes, l, vec![summed]))
    }

    /// Gathers the rows of every slot as two FP8 rows each.
    pub(super) fn split(&self, after: Vec<usize>, nodes: &mut Vec<Node>) -> Result<usize, String> {
        let (vp, sc) = (&self.vp, &self.sc);
        let m_tot = vp.m_total();
        let (g, space) = space_interleaved_24(m_tot)?;
        let l = self.launcher.launch(
            K::V2Split2Row,
            &[
                (self.bind(sc.z_lat)?, &[vp.d_lat, vp.rows]),
                (self.bind(sc.row_map)?, &[m_tot]),
                (self.bind(sc.slot_meta)?, &[4, vp.n_slots]),
                (self.first_split()?, &[vp.d_lat, 2 * m_tot]),
                (self.bind(sc.s_x)?, &[64, m_tot]),
            ],
            &[vp.h_shift | (g << 8)],
            space,
        )?;
        Ok(push(nodes, l, after))
    }

    /// Bytes of one slot in what the first products write.
    fn hidden_slot(&self) -> u64 {
        u64::from(2 * self.vp.slot_rows) * u64::from(self.vp.d_exp_live) * 4
    }

    /// `count` slots from slot `from` of the memory a chunk's first products write.
    pub(super) fn hidden(&self, from: u32, count: u32) -> Result<Span, String> {
        part(self.bind(self.sc.s_h)?, u64::from(from) * self.hidden_slot(), u64::from(count) * self.hidden_slot())
    }

    /// Unpacks the first matrices of the experts of `wave` and multiplies their rows into slots
    /// `place * w_exp ..` of `hidden`. Gives the products.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn w1_wave(
        &self,
        wave: u32,
        hidden: Span,
        place: u32,
        banks: &mut BankTurns<'_>,
        split: Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let (vp, v2) = (&self.vp, &self.v2);
        let (d_lat, d_el, first) = (vp.d_lat, vp.d_exp_live, wave * vp.w_exp);
        let (nblk1, tiles) = (d_lat / 32, d_el / 256);
        let (at, bank, after) = banks.next();
        let bank_lines = (bank.bytes() / 256) as u32;
        let slot_meta = self.bind(self.sc.slot_meta)?;
        let l = match v2.matrices {
            V2Matrices::Packed { w1_codes_lo, w1_codes_hi, w1_dshifts, .. } => self.launcher.launch(
                K::V2DeqFp8W1,
                &[
                    (w1_codes_lo, &[256, d_lat / 2, v2.w1_tiles_lo]),
                    (w1_codes_hi, &[256, d_lat / 2, v2.w1_tiles_hi]),
                    (w1_dshifts, &[256, nblk1, v2.w1_total_tiles]),
                    (slot_meta, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, tiles],
                space_3d_balanced(tiles, vp.w_exp, nblk1)?,
            )?,
            V2Matrices::Expanded { w1, .. } => self.launcher.launch(
                K::V2CopyFp8W1,
                &[
                    (w1, &[64, d_lat.checked_mul(v2.w1_total_tiles).ok_or("V2 matrix lines")?]),
                    (slot_meta, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, tiles | (d_lat << 16), v2.w1_total_tiles],
                space_3d_balanced(nblk1, vp.w_exp, 1)?,
            )?,
        };
        let mut after_product = vec![push(nodes, l, after)];
        after_product.extend(split);
        let input = self.first_split()?;
        let output = part(hidden, u64::from(place * vp.w_exp) * self.hidden_slot(), u64::from(vp.w_exp) * self.hidden_slot())?;
        let products = self.products(first, [d_lat, d_el], [input, bank, output], None, &after_product, nodes)?;
        banks.readers[at].clone_from(&products);
        Ok(products)
    }

    #[allow(clippy::too_many_arguments)]
    fn w1_wave_routed(
        &self,
        [w0, dw, w_cnt]: [u32; 3],
        hidden: Span,
        banks: &mut BankTurns<'_>,
        split: Option<usize>,
        prev_compact_mme: &mut Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let wave = w0 + dw;
        let (vp, v2) = (&self.vp, &self.v2);
        let (d_lat, d_el, first) = (vp.d_lat, vp.d_exp_live, wave * vp.w_exp);
        let (nblk1, tiles) = (d_lat / 32, d_el / 256);
        let (at, bank, after) = banks.next();
        let bank_lines = (bank.bytes() / 256) as u32;
        let slot_meta = self.bind(self.sc.slot_meta)?;
        let l = match v2.matrices {
            V2Matrices::Packed { w1_codes_lo, w1_codes_hi, w1_dshifts, .. } => self.launcher.launch(
                K::V2DeqFp8W1,
                &[
                    (w1_codes_lo, &[256, d_lat / 2, v2.w1_tiles_lo]),
                    (w1_codes_hi, &[256, d_lat / 2, v2.w1_tiles_hi]),
                    (w1_dshifts, &[256, nblk1, v2.w1_total_tiles]),
                    (slot_meta, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, tiles],
                space_3d_balanced(tiles, vp.w_exp, nblk1)?,
            )?,
            V2Matrices::Expanded { w1, .. } => self.launcher.launch(
                K::V2CopyFp8W1,
                &[
                    (w1, &[64, d_lat.checked_mul(v2.w1_total_tiles).ok_or("V2 matrix lines")?]),
                    (slot_meta, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, tiles | (d_lat << 16), v2.w1_total_tiles],
                space_3d_balanced(nblk1, vp.w_exp, 1)?,
            )?,
        };
        let mut after_product = vec![push(nodes, l, after)];
        after_product.extend(split);
        let input = self.first_split()?;
        let output = part(hidden, u64::from(dw * vp.w_exp) * self.hidden_slot(), u64::from(vp.w_exp) * self.hidden_slot())?;
        let route_info = self.wave_route_slice([w0, dw, w_cnt], false)?.map(|s| (s, prev_compact_mme));
        let products = self.products(first, [d_lat, d_el], [input, bank, output], route_info, &after_product, nodes)?;
        banks.readers[at].clone_from(&products);
        Ok(products)
    }

    /// The same for the second matrices, from the activation to the memory of all slots.
    pub(super) fn w2_wave(
        &self,
        wave: u32,
        banks: &mut BankTurns<'_>,
        activated: usize,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let (cfg, vp, v2) = (self.cfg, &self.vp, &self.v2);
        let (d_lat, d_el, first) = (vp.d_lat, vp.d_exp_live, wave * vp.w_exp);
        let (nblk2, tiles, tiles2) = (cfg.expert_hidden_dim / 32, d_el / 256, d_lat / 256);
        let ch_shift = v2_w2_chunks_shift(cfg.expert_hidden_dim);
        let n_chunks = 1u32 << ch_shift;
        let (at, bank, after) = banks.next();
        let bank_lines = (bank.bytes() / 256) as u32;
        let slot_meta = self.bind(self.sc.slot_meta)?;
        let l = match v2.matrices {
            V2Matrices::Packed { w2_codes_lo, w2_codes_hi, w2_dshifts, w2_blk_meta, .. } => self.launcher.launch(
                K::V2DeqFp8W2,
                &[
                    (w2_codes_lo, &[256, v2.w2_pairs_lo, tiles2]),
                    (w2_codes_hi, &[256, v2.w2_pairs_hi, tiles2]),
                    (w2_dshifts, &[256, nblk2, tiles2, cfg.num_experts]),
                    (w2_blk_meta, &[nblk2 / 4 + n_chunks, cfg.num_experts]),
                    (slot_meta, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, d_el | (ch_shift << 16)],
                space_3d_balanced(tiles2, vp.w_exp, n_chunks)?,
            )?,
            V2Matrices::Expanded { w2, .. } => self.launcher.launch(
                K::V2CopyFp8W2,
                &[
                    (w2, &[64, d_lat.checked_mul(v2.w1_total_tiles).ok_or("V2 matrix lines")?]),
                    (slot_meta, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, tiles2 | (tiles << 16), v2.w1_total_tiles],
                space_3d_balanced(tiles, vp.w_exp, 8)?,
            )?,
        };
        let after_product = [push(nodes, l, after), activated];
        let out_slot = u64::from(2 * vp.slot_rows) * u64::from(d_lat) * 4;
        let output = part(self.bind(self.sc.s_y)?, u64::from(first) * out_slot, u64::from(vp.w_exp) * out_slot)?;
        let products = self.products(first, [d_el, d_lat], [self.second_split()?, bank, output], None, &after_product, nodes)?;
        banks.readers[at].clone_from(&products);
        Ok(products)
    }

    #[allow(clippy::too_many_arguments)]
    fn w2_wave_routed(
        &self,
        [w0, dw, w_cnt]: [u32; 3],
        banks: &mut BankTurns<'_>,
        activated: usize,
        prev_compact_mme: &mut Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let wave = w0 + dw;
        let (cfg, vp, v2) = (self.cfg, &self.vp, &self.v2);
        let (d_lat, d_el, first) = (vp.d_lat, vp.d_exp_live, wave * vp.w_exp);
        let (nblk2, tiles, tiles2) = (cfg.expert_hidden_dim / 32, d_el / 256, d_lat / 256);
        let ch_shift = v2_w2_chunks_shift(cfg.expert_hidden_dim);
        let n_chunks = 1u32 << ch_shift;
        let (at, bank, after) = banks.next();
        let bank_lines = (bank.bytes() / 256) as u32;
        let slot_meta = self.bind(self.sc.slot_meta)?;
        let l = match v2.matrices {
            V2Matrices::Packed { w2_codes_lo, w2_codes_hi, w2_dshifts, w2_blk_meta, .. } => self.launcher.launch(
                K::V2DeqFp8W2,
                &[
                    (w2_codes_lo, &[256, v2.w2_pairs_lo, tiles2]),
                    (w2_codes_hi, &[256, v2.w2_pairs_hi, tiles2]),
                    (w2_dshifts, &[256, nblk2, tiles2, cfg.num_experts]),
                    (w2_blk_meta, &[nblk2 / 4 + n_chunks, cfg.num_experts]),
                    (slot_meta, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, d_el | (ch_shift << 16)],
                space_3d_balanced(tiles2, vp.w_exp, n_chunks)?,
            )?,
            V2Matrices::Expanded { w2, .. } => self.launcher.launch(
                K::V2CopyFp8W2,
                &[
                    (w2, &[64, d_lat.checked_mul(v2.w1_total_tiles).ok_or("V2 matrix lines")?]),
                    (slot_meta, &[4, vp.n_slots]),
                    (bank, &[256, bank_lines]),
                ],
                &[first, tiles2 | (tiles << 16), v2.w1_total_tiles],
                space_3d_balanced(tiles, vp.w_exp, 8)?,
            )?,
        };
        let after_product = [push(nodes, l, after), activated];
        let out_slot = u64::from(2 * vp.slot_rows) * u64::from(d_lat) * 4;
        let output = part(self.bind(self.sc.s_y)?, u64::from(first) * out_slot, u64::from(vp.w_exp) * out_slot)?;
        let route_info = self.wave_route_slice([w0, dw, w_cnt], true)?.map(|s| (s, prev_compact_mme));
        let products = self.products(first, [d_el, d_lat], [self.second_split()?, bank, output], route_info, &after_product, nodes)?;
        banks.readers[at].clone_from(&products);
        Ok(products)
    }

    fn wave_route_slice(&self, [w0, dw, w_cnt]: [u32; 3], is_w2: bool) -> Result<Option<Span>, String> {
        let Some((vc, routed_span)) = self.v2_compact else {
            return Ok(None);
        };
        let chunk_word_base = if vc.staged_routes.is_some() {
            0
        } else {
            crate::decisions::v2_moe_chunk_route_words(
                w0,
                self.vp.w_exp,
                vc.w1_cols,
                vc.w2_cols,
            )
            .ok_or("V2 chunk route base overflow")?
        };
        let wave_word_off = crate::decisions::v2_moe_wave_route_off(
            chunk_word_base,
            dw,
            w_cnt,
            self.vp.w_exp,
            vc.w1_cols,
            vc.w2_cols,
            is_w2,
        )
        .ok_or("V2 wave route offset overflow")?;
        let cols = if is_w2 { vc.w2_cols } else { vc.w1_cols };
        let words = self.vp.w_exp * cols;
        Ok(Some(part(routed_span, 4 * u64::from(wave_word_off), 4 * u64::from(words))?))
    }

    /// Every product of `s_cnt` slots from `s0` in `w_cnt` waves from `w0`: the first matrices, the
    /// activation, the second matrices. Gives the last products.
    pub(super) fn waves(
        &self,
        [s0, s_cnt, w0, w_cnt]: [u32; 4],
        banks: &mut BankTurns<'_>,
        split: Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        self.waves_with_prev([s0, s_cnt, w0, w_cnt], banks, split, &mut None, nodes)
    }

    pub(super) fn waves_with_prev(
        &self,
        [s0, s_cnt, w0, w_cnt]: [u32; 4],
        banks: &mut BankTurns<'_>,
        split: Option<usize>,
        prev_compact_mme: &mut Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let hidden = self.hidden(0, s_cnt)?;
        // The products of the last two waves wait for all before them, one on each bank.
        let mut tail = [Vec::new(), Vec::new()];
        for dw in 0..w_cnt {
            tail[(dw & 1) as usize] =
                self.w1_wave_routed([w0, dw, w_cnt], hidden, banks, split, prev_compact_mme, nodes)?;
        }
        let activated = self.activate(hidden, s0, s_cnt, tail.concat(), nodes)?;
        let mut tail = [Vec::new(), Vec::new()];
        for dw in 0..w_cnt {
            tail[(dw & 1) as usize] =
                self.w2_wave_routed([w0, dw, w_cnt], banks, activated, prev_compact_mme, nodes)?;
        }
        Ok(tail.concat())
    }

    /// One `k` by `n` product for each slot of a wave: slots `first ..` of `input`, matrix `i` of
    /// `bank`, place `i` of `output`. Uses `CompactTrain::fp32_with_layout` when `route_info` is `Some`.
    fn products(
        &self,
        first: u32,
        [k, n]: [u32; 2],
        [input, bank, output]: [Span; 3],
        route_info: Option<(Span, &mut Option<usize>)>,
        after: &[usize],
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let vp = &self.vp;
        let m = 2 * vp.slot_rows;
        let (a_bytes, c_bytes) = (u64::from(m) * u64::from(k), u64::from(m) * u64::from(n) * 4);
        if let Some((route_slice, prev_compact_mme)) = route_info {
            let a_wave = part(input, u64::from(first) * a_bytes, u64::from(vp.w_exp) * a_bytes)?;
            let stride_bytes = u32::try_from(vp.slot_bank_bytes)
                .map_err(|_| "V2 slot_bank_bytes exceeds u32".to_string())?;
            let train = CompactTrain::fp32_with_layout(
                k,
                n,
                m,
                vp.w_exp,
                Input::Fp8_143 { bias_a: 7, bias_b: 7 },
                a_wave,
                bank,
                vp.w_exp,
                stride_bytes,
                output,
                route_slice,
                BLayout::Kn,
                [k, n, n],
            )
            .map_err(|e| format!("v2 CompactTrain::fp32_with_layout({m},{k},{n}): {e:?}"))?;
            let mut mme_after = after.to_vec();
            if let Some(prev) = *prev_compact_mme {
                if !mme_after.contains(&prev) {
                    mme_after.push(prev);
                }
            }
            nodes.push(Node { op: Operation::CompactMme(train), after: mme_after });
            let idx = nodes.len() - 1;
            *prev_compact_mme = Some(idx);
            return Ok(vec![idx]);
        }
        let from = nodes.len();
        for i in 0..vp.w_exp {
            let a = part(input, u64::from(first + i) * a_bytes, a_bytes)?;
            let b = part(bank, u64::from(i) * vp.slot_bank_bytes, vp.slot_bank_bytes)?;
            let c = part(output, u64::from(i) * c_bytes, c_bytes)?;
            let g = Fp32Gemm::fp8_143(
                m,
                k,
                n,
                BLayout::Kn,
                Fp8Matrix::new(a.address(), a.bytes(), k, 7),
                Fp8Matrix::new(b.address(), b.bytes(), n, 7),
                Fp32Matrix::new(c.address(), c.bytes(), n),
            )
            .map_err(|e| format!("v2 Fp32Gemm({m},{k},{n}): {e:?}"))?;
            let g = crate::engine::direct_dense::preserve_qualified_short_rows(g);
            nodes.push(Node { op: Operation::Fp32(g), after: after.to_vec() });
        }
        Ok((from..nodes.len()).collect())
    }

    /// Activates slots `first .. first + count`, which the first products left in `hidden`, and
    /// splits them into two FP8 rows each. Empty rows are skipped.
    pub(super) fn activate(&self, hidden: Span, first: u32, count: u32, after: Vec<usize>, nodes: &mut Vec<Node>) -> Result<usize, String> {
        let (vp, sc, v2) = (&self.vp, &self.sc, &self.v2);
        let (h, d_el) = (vp.slot_rows, vp.d_exp_live);
        let rows = count * h;
        let line = |s: SpanSlice| part(self.bind(s)?, u64::from(first * h) * 256, u64::from(rows) * 256);
        let out_slot = u64::from(2 * h) * u64::from(d_el);
        let out = part(self.second_split()?, u64::from(first) * out_slot, u64::from(count) * out_slot)?;
        let (g, space) = space_interleaved_24(rows)?;
        let l = self.launcher.launch(
            K::V2Relu2Split,
            &[
                (hidden, &[64, (hidden.bytes() / 256) as u32]),
                (v2.w1_r1_scale, &[256, v2.w1_total_tiles]),
                (line(sc.s_x)?, &[64, rows]),
                (self.bind(sc.slot_meta)?, &[4, vp.n_slots]),
                (out, &[256, (out.bytes() / 256) as u32]),
                (line(sc.s_a)?, &[64, rows]),
            ],
            &[self.cfg.clamp_scale.to_bits(), first, vp.h_shift | (g << 8) | (d_el << 16)],
            space,
        )?;
        Ok(push(nodes, l, after))
    }
}
