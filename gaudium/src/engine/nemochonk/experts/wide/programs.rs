//! The nodes of each program: which stages it joins, and the router and wave plan ahead of the experts.

use super::pieces::{SubProg, WIDE_GROUP_CORES};
use super::schedule::WideMoeSchedule;
use super::steps_v2::V2Steps;
use crate::engine::direct_dense;
use crate::engine::nemochonk::cards::fp8_linear::emit_fp8_linear_bf16;
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, KernelLauncher, K};
use crate::engine::nemochonk::experts::moe::{emit_bf16_nk_rows, MoeBlockConfig};
use crate::engine::nemochonk::experts::weights::{DensePrecision, MoeWeightSpans, SpanSlice};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_mme_desc::BLayout;

impl WideMoeSchedule {
    /// Emits the strictly SSA DAG `Vec<Node>` for sub-program `prog_idx` (`0..self.program_count()`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_program(
        &self,
        prog_idx: usize,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
    ) -> Result<Vec<Node>, String> {
        self.emit_program_as(prog_idx, launcher, cfg, w, r_block_in, r_post_mixer, r_out, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_program_as(
        &self,
        prog_idx: usize,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        forced_routes: bool,
    ) -> Result<Vec<Node>, String> {
        if r_post_mixer.overlaps(r_out) {
            return Err("WideMoeSchedule requires disjoint r_post_mixer and r_out".into());
        }
        let sub = self
            .subprogs
            .get(prog_idx)
            .ok_or_else(|| format!("prog_idx {prog_idx} >= {}", self.subprogs.len()))?;
        if forced_routes
            && !matches!(
                sub,
                SubProg::V2Pre | SubProg::V2RouteCopy { .. } | SubProg::V2Chunk(_) | SubProg::V2Post
            )
        {
            return Err(format!(
                "forced V2 replay does not support sub-program variant at index {prog_idx}"
            ));
        }
        let mut nodes = Vec::new();
        match sub {
            SubProg::Chain { first, end, .. } => {
                if self.whole_chain() {
                    self.emit_pre(launcher, cfg, w, r_block_in, &mut nodes)?;
                }
                self.emit_chain(launcher, cfg, w, *first, *end, &mut nodes)?;
                if self.whole_chain() {
                    let last = nodes.len() - 1;
                    self.emit_post_all(launcher, cfg, w, r_post_mixer, r_out, &[last], Some(last), &mut nodes)?;
                    self.check_margins(&nodes)?;
                }
            }
            SubProg::Mode0 {
                with_pre,
                with_relu_before_w2,
                w1_ops,
                with_relu_after_w1,
                w2_ops,
                with_post,
            } => {
                let mut init_deps = Vec::new();
                if *with_pre {
                    let (n_plan, n_gather) =
                        self.emit_pre(launcher, cfg, w, r_block_in, &mut nodes)?;
                    init_deps.push(n_plan);
                    init_deps.push(n_gather);
                }
                let mut bank_cursor = 0usize;
                let mut prev_mme: Option<usize> = None;
                let mut w1_mme = Vec::with_capacity(w1_ops.len());
                for &op in w1_ops {
                    let bank = self.banks[bank_cursor];
                    bank_cursor += 1;
                    let nm = self.emit_train_op(
                        launcher,
                        cfg,
                        w,
                        op,
                        bank,
                        &init_deps,
                        &init_deps,
                        prev_mme,
                        &mut nodes,
                    )?;
                    prev_mme = Some(nm);
                    w1_mme.push(nm);
                }
                let relu_dep = if *with_relu_after_w1 {
                    Some(self.emit_relu(launcher, cfg, &w1_mme, &mut nodes)?)
                } else if *with_relu_before_w2 {
                    Some(self.emit_relu(launcher, cfg, &[], &mut nodes)?)
                } else {
                    None
                };
                let mut w2_mme = Vec::with_capacity(w2_ops.len());
                for &op in w2_ops {
                    let bank = self.banks[bank_cursor];
                    bank_cursor += 1;
                    let mut mme_extra = Vec::new();
                    if let Some(nr) = relu_dep {
                        mme_extra.push(nr);
                    }
                    let nm = self.emit_train_op(
                        launcher,
                        cfg,
                        w,
                        op,
                        bank,
                        &init_deps,
                        &mme_extra,
                        prev_mme,
                        &mut nodes,
                    )?;
                    prev_mme = Some(nm);
                    w2_mme.push(nm);
                }
                if *with_post {
                    let last_mme = prev_mme.ok_or("internal: Mode0 with_post missing CompactMme")?;
                    self.emit_post_all(
                        launcher,
                        cfg,
                        w,
                        r_post_mixer,
                        r_out,
                        &w2_mme,
                        Some(last_mme),
                        &mut nodes,
                    )?;
                }
            }
            SubProg::Mode1Pre => {
                let _ = self.emit_pre(launcher, cfg, w, r_block_in, &mut nodes)?;
            }
            SubProg::Mode1WaveFull { w1, w2 } => {
                // Nano mode 1: w1 on bank[0] -> NcRelu2 -> w2 on bank[1] (deq(w2) overlaps w1 MME + NcRelu2!).
                let nm1 = self.emit_train_op(
                    launcher,
                    cfg,
                    w,
                    *w1,
                    self.banks[0],
                    &[],
                    &[],
                    None,
                    &mut nodes,
                )?;
                let nr = self.emit_relu(launcher, cfg, &[nm1], &mut nodes)?;
                let _ = self.emit_train_op(
                    launcher,
                    cfg,
                    w,
                    *w2,
                    self.banks[1],
                    &[],
                    &[nr],
                    Some(nm1),
                    &mut nodes,
                )?;
            }
            SubProg::Mode1WaveW1 { ops } => {
                let mut prev_mme = None;
                let mut w1_mme = Vec::with_capacity(ops.len());
                for (i, &op) in ops.iter().enumerate() {
                    let nm = self.emit_train_op(
                        launcher,
                        cfg,
                        w,
                        op,
                        self.banks[i],
                        &[],
                        &[],
                        prev_mme,
                        &mut nodes,
                    )?;
                    prev_mme = Some(nm);
                    w1_mme.push(nm);
                }
                let _ = self.emit_relu(launcher, cfg, &w1_mme, &mut nodes)?;
            }
            SubProg::Mode1WaveW2 { ops } => {
                let mut prev_mme = None;
                for (i, &op) in ops.iter().enumerate() {
                    let nm = self.emit_train_op(
                        launcher,
                        cfg,
                        w,
                        op,
                        self.banks[i],
                        &[],
                        &[],
                        prev_mme,
                        &mut nodes,
                    )?;
                    prev_mme = Some(nm);
                }
            }
            SubProg::Mode1PostAll => {
                self.emit_post_all(launcher, cfg, w, r_post_mixer, r_out, &[], None, &mut nodes)?;
            }
            SubProg::Mode1PostRouted => {
                self.emit_post_routed(launcher, cfg, w, &[], &mut nodes)?;
            }
            SubProg::Mode1PostShared1 => {
                self.emit_shared_first(launcher, cfg, w, r_post_mixer, None, &mut nodes)?;
            }
            SubProg::Mode1PostShared2 => {
                let done = self.emit_shared_second(launcher, cfg, w, Vec::new(), &mut nodes)?;
                self.emit_residual(launcher, cfg, w, r_post_mixer, r_out, done, &mut nodes)?;
            }
            SubProg::V2Pre => {
                self.emit_v2_pre_only(launcher, cfg, w, r_block_in, forced_routes, &mut nodes)?;
            }
            SubProg::V2RouteCopy { word_off, copy_bytes } => {
                self.emit_v2_route_copy(*word_off, *copy_bytes, &mut nodes)?;
            }
            SubProg::V2Chunk(chunk) => {
                let residuals = [r_block_in, r_post_mixer, r_out];
                self.emit_v2_chunk_with_prev_as(
                    launcher,
                    cfg,
                    w,
                    residuals,
                    *chunk,
                    None,
                    &mut Default::default(),
                    &mut None,
                    forced_routes,
                    &mut nodes,
                )?;
            }
            SubProg::V2Post => {
                let steps = V2Steps::of(self, launcher, cfg, w)?;
                self.emit_v2_post(&steps, r_post_mixer, r_out, &[], None, &mut nodes)?;
            }
            SubProg::V2Paired(chunk) => {
                self.emit_v2_paired(launcher, cfg, w, r_block_in, r_post_mixer, *chunk, &mut nodes)?;
            }
            SubProg::V2PairedPost => {
                self.emit_v2_routed_post(launcher, cfg, w, r_post_mixer, r_out, &mut nodes)?;
            }
        }
        Ok(nodes)
    }
}

impl WideMoeSchedule {
    pub(super) fn emit_pre(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        nodes: &mut Vec<Node>,
    ) -> Result<(usize, usize), String> {
        let sc = &self.scratch_layout;
        let plan = &self.plan;
        let bind = |sl: SpanSlice| sl.bind(self.scratch);
        let (rows, d, s, e, kr, d_lat) =
            (plan.rows, cfg.dim, cfg.num_streams, cfg.num_experts, cfg.top_k, cfg.latent_dim);

        let h_shortcut = bind(sc.h_shortcut)?;
        let logits = bind(sc.logits)?;
        let ids = bind(sc.ids)?;
        let rw = bind(sc.rw)?;
        let pos = bind(sc.pos)?;
        let who = bind(sc.who)?;
        let z_lat = bind(sc.z_lat)?;
        let xg = bind(sc.xg)?;

        let l_sc_rn = launcher.launch(
            K::NcWresReadNorm,
            &[
                (r_block_in, &[d, s, rows]),
                (w.shortcut_read_logit, &[s]),
                (w.shortcut_norm_w, &[d]),
                (h_shortcut, &[d, rows]),
            ],
            &[cfg.norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        let n_sc_rn = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_sc_rn), after: vec![] });

        let router_ops = direct_dense::f32_rows(rows, d, e, BLayout::Nk, [h_shortcut, w.gate_w, logits])
            .map_err(|err| format!("router f32_rows({rows}, {d}, {e}): {err:?}"))?;
        let mut n_router = Vec::with_capacity(router_ops.len());
        for op in router_ops {
            let idx = nodes.len();
            nodes.push(Node { op, after: vec![n_sc_rn] });
            n_router.push(idx);
        }
        let n_down = match cfg.latent_precision {
            DensePrecision::Bf16 => {
                emit_bf16_nk_rows(rows, d, d_lat, [h_shortcut, w.down_proj_w, z_lat], &[n_sc_rn], nodes)?
            }
            DensePrecision::Fp8 => emit_fp8_linear_bf16(
                launcher,
                rows,
                d,
                d_lat,
                h_shortcut,
                w.down_proj_w,
                w.down_proj_scale.ok_or("FP8 wide MoE missing down_proj_scale")?,
                bind(sc.down_fp8.ok_or("FP8 wide scratch missing down_fp8")?)?,
                bind(sc.down_sx.ok_or("FP8 wide scratch missing down_sx")?)?,
                bind(sc.down_raw.ok_or("FP8 wide scratch missing down_raw")?)?,
                z_lat,
                &[n_sc_rn],
                nodes,
            )?,
        };

        let l_rt = launcher.launch(
            K::NcRoute,
            &[(logits, &[e, rows]), (w.router_biases, &[e]), (ids, &[kr, rows]), (rw, &[kr, rows])],
            &[kr, cfg.routed_scale.to_bits(), cfg.router_flags()],
            space_1d(rows)?,
        )?;
        let n_route = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_rt), after: n_router });

        let pack_wh = plan.w_exp | (plan.s_wave << 8) | (plan.slot_rows << 16);
        let pack_p = plan.p_w1 | (plan.p_w2 << 8) | (plan.layout_mode << 16);
        let routed_words = plan.total_route_words();
        let n_plan = if !plan.use_3pass_plan {
            let l_pl = launcher.launch(
                K::NcWavePlan,
                &[
                    (ids, &[kr, rows]),
                    (pos, &[kr, rows]),
                    (who, &[32, plan.n_waves]),
                    (self.routed_span, &[routed_words]),
                ],
                &[e, pack_wh, pack_p],
                space_1d(1)?,
            )?;
            let idx = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_pl), after: vec![n_route] });
            idx
        } else {
            let g_cores = WIDE_GROUP_CORES.min(rows);
            let hist = bind(sc.hist.ok_or("missing hist scratch")?)?;
            let before_sp = bind(sc.before.ok_or("missing before scratch")?)?;
            let l_cnt = launcher.launch(
                K::NcWaveCount,
                &[(ids, &[kr, rows]), (hist, &[e, g_cores])],
                &[],
                space_1d(g_cores)?,
            )?;
            let n_cnt = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_cnt), after: vec![n_route] });

            let l_sum = launcher.launch(
                K::NcWaveSum,
                &[(hist, &[e, g_cores]), (before_sp, &[e, g_cores + 1])],
                &[],
                space_1d(1)?,
            )?;
            let n_sum = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_sum), after: vec![n_cnt] });

            let l_plc = launcher.launch(
                K::NcWavePlace,
                &[
                    (ids, &[kr, rows]),
                    (before_sp, &[e, g_cores + 1]),
                    (pos, &[kr, rows]),
                    (who, &[32, plan.n_waves]),
                    (self.routed_span, &[routed_words]),
                ],
                &[e, pack_wh, pack_p],
                space_1d(g_cores)?,
            )?;
            let idx = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_plc), after: vec![n_sum] });
            idx
        };

        let pooled = plan.pooled_rows();
        let mut g_deps = n_down;
        g_deps.push(n_plan);
        let l_gather = launcher.launch(
            K::MoeMgather,
            &[(z_lat, &[d_lat, rows]), (pos, &[kr, rows]), (xg, &[d_lat, pooled])],
            &[kr],
            space_1d(rows)?,
        )?;
        let n_gather = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_gather), after: g_deps });
        Ok((n_plan, n_gather))
    }
}
