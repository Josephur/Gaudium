//! The exact BF16 experts of a written step as plain nodes of a whole-stage program.
//!
//! The kernels, their numbers and the shape of every product are those of the routed programs of
//! [`WideMoeSchedule::for_batched_writing`]. What differs is where the unpacked matrices lie (two
//! banks in SRAM, in turn) and that no product is routed by the matrix engine: a step of so few
//! rows gives every expert one slot of its own, so slot `i` of a wave always takes matrix `i`.
//! The words of the wave plan stay behind for the host, which checks exactly that ([`JoinedWords`]).

use super::pieces::{resolve_banks, TrainOp};
use super::plan::{WideMoeScratchLayout, WidePlan};
use super::schedule::WideMoeSchedule;
use super::{BankStorage, MoeExecClass, WideMoeOptions};
use crate::engine::nemochonk::experts::direct_kernels::{K, KernelLauncher, space_2d};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::MoeWeightSpans;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_mme_desc::{Bf16Matrix, Gemm};

/// The most rows of a step whose exact experts join the program of the stage. With more rows most
/// slots stay empty, and a plain product computes an empty slot in full.
pub const JOINED_BF16_MAX_ROWS: u32 = 8;

/// The waves of a joined step of `rows` rows.
// TODO(rusty-bends-overhaul): rows <= slot_rows and s_wave == w_exp, so an expert never needs a second slot.
pub fn joined_bf16_plan(cfg: &MoeBlockConfig, rows: u32) -> Result<WidePlan, String> {
    let plan = WidePlan::derive(cfg.latent_dim, cfg.expert_hidden_dim, cfg.num_experts, cfg.top_k, rows, true)?;
    if rows > JOINED_BF16_MAX_ROWS
        || rows > plan.slot_rows
        || !plan.bank_in_sram
        || plan.s_wave != plan.w_exp
        || plan.layout_mode != 0
        || plan.w1_piece_bytes_per_expert() != plan.w2_piece_bytes_per_expert()
    {
        return Err(format!("the exact experts of {rows} rows cannot join a stage: {plan:?}"));
    }
    Ok(plan)
}

/// The words the wave plans of a stage leave for the host, one table after the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinedWords {
    pub plan: WidePlan,
    pub blocks: u32,
    pub span: Span,
}

impl JoinedWords {
    fn table_bytes(plan: &WidePlan) -> u64 {
        (4 * u64::from(plan.total_route_words())).next_multiple_of(CACHE_LINE)
    }

    pub fn bytes(plan: &WidePlan, blocks: u32) -> u64 {
        u64::from(blocks) * Self::table_bytes(plan)
    }

    /// The table of the stage's expert block `at`.
    // TODO(rusty-bends-overhaul): the tables of two blocks of a stage never share a byte.
    pub fn table(&self, at: u32) -> Result<Span, String> {
        if at >= self.blocks {
            return Err(format!("expert block {at} of {}", self.blocks));
        }
        self.span
            .subspan(u64::from(at) * Self::table_bytes(&self.plan), 4 * u64::from(self.plan.total_route_words()))
            .map_err(|e| format!("words of expert block {at}: {e}"))
    }

    /// Refuses a step whose plans did not put every row where the plain products took it from. A
    /// routed product stops the card on a refused plan. A plain one does not look, so this does.
    // TODO(rusty-bends-overhaul): a table passes only if slot i of every wave holds local expert i
    // or nothing, all pieces agree, and the rows of all slots add up to top_k * rows.
    pub fn check(&self, raw: &[u8]) -> Result<(), String> {
        let p = &self.plan;
        if raw.len() as u64 != Self::bytes(p, self.blocks) {
            return Err(format!("{} bytes of route words, not {}", raw.len(), Self::bytes(p, self.blocks)));
        }
        let (slots, waves) = (p.s_wave as usize, p.n_waves as usize);
        let pieces = [(0, p.p_w1 as usize), (waves * p.p_w1 as usize, p.p_w2 as usize)];
        for (at, table) in raw.chunks_exact(Self::table_bytes(p) as usize).enumerate() {
            let word = |i: usize| u32::from_le_bytes([table[4 * i], table[4 * i + 1], table[4 * i + 2], table[4 * i + 3]]);
            let mut placed = 0;
            for wave in 0..waves {
                for slot in 0..slots {
                    let first = word(wave * pieces[0].1 * slots + slot);
                    let (rows, expert) = (first >> 16, first & 0xffff);
                    let agree = pieces.iter().all(|&(base, n)| {
                        (0..n).all(|q| word((base + wave * n + q) * slots + slot) == first)
                    });
                    if !agree || rows > p.rows || expert != if rows == 0 { 0 } else { slot as u32 } {
                        return Err(format!("expert block {at} of the stage: wave {wave} slot {slot} has route word {first:#010x}"));
                    }
                    placed += rows;
                }
            }
            if placed != p.top_k * p.rows {
                return Err(format!("expert block {at} of the stage: {placed} rows placed, not {}", p.top_k * p.rows));
            }
        }
        Ok(())
    }
}

impl WidePlan {
    // TODO(rusty-bends-overhaul): each paired product has the original full K and two columns per original column.
    pub(crate) fn pair_bytes(&self) -> u64 {
        if self.rows == 4 && self.slot_rows == 4 && self.w_exp == 2 && self.s_wave == 2
            && self.p_w1 == 1 && self.p_w2 == 1 && self.bank_in_sram
        {
            4 * u64::from(self.pooled_rows()) * (u64::from(self.d_exp) + u64::from(self.d_lat))
        } else {
            0
        }
    }
}

impl WideMoeSchedule {
    /// The exact experts of 1 to [`JOINED_BF16_MAX_ROWS`] written rows, unpacked into the two banks
    /// at the start of `sram_arena`. `words` takes the plan's words and nothing on the card reads it.
    pub(crate) fn for_joined_writing(
        cfg: &MoeBlockConfig,
        alloc: impl FnOnce(u64) -> Result<Span, String>,
        words: Span,
        sram_arena: Span,
        rows: u32,
        scales_normal: [bool; 2],
    ) -> Result<Self, String> {
        let plan = joined_bf16_plan(cfg, rows)?;
        let layout = WideMoeScratchLayout::from_plan(cfg, plan)?;
        let scratch = alloc(layout.total_bytes)?;
        if scratch.bytes() < layout.total_bytes {
            return Err(format!("joined experts need {} B of scratch, got {}", layout.total_bytes, scratch.bytes()));
        }
        if words.bytes() != 4 * u64::from(plan.total_route_words()) || words.overlaps(scratch) {
            return Err(format!("joined experts need their own {} route words, got {words:?}", plan.total_route_words()));
        }
        let opts = WideMoeOptions { storage: BankStorage::SramBDoubleBuffer { sram_arena }, scales_normal };
        Ok(Self {
            plan,
            scratch_layout: layout,
            scratch,
            opts,
            exec_class: MoeExecClass::Writing,
            live: None,
            v2: None,
            route_table_offset: 0,
            routed_span: words,
            banks: resolve_banks(opts.storage, &plan, None)?,
            shared_activation: None,
            routed_activation: [None; 2],
            // Its nodes go into the program of the stage, it has none of its own.
            subprogs: Vec::new(),
        })
    }

    pub(crate) fn share_unpack_banks(&mut self, arena: Span, banks: [Span; 2]) -> Result<(), String> {
        let p = self.plan;
        self.banks = super::banks::shared_banks(
            arena, banks, [p.d_exp / p.p_w1, p.d_lat / p.p_w2], p.w_exp, p.bank_bytes,
        )?.to_vec();
        Ok(())
    }

    /// The two banks every joined block of a stage writes again and again.
    pub(crate) fn joined_banks(&self) -> &[Span] {
        &self.banks
    }

    /// Appends the whole block to `nodes` and gives the node that writes `r_out`.
    // TODO(rusty-bends-overhaul): a bank is written again only after every product that read it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_bf16_into_stage(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        paired: Option<Span>,
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        if r_post_mixer.overlaps(r_out) {
            return Err("joined experts need disjoint r_post_mixer and r_out".into());
        }
        let &[bank0, bank1] = self.banks.as_slice() else {
            return Err("joined experts need two banks".into());
        };
        let plan = &self.plan;
        if let Some(tmp) = paired {
            if self.live.is_some() || tmp.bytes() != plan.pair_bytes() || tmp.overlaps(self.scratch) {
                return Err("invalid joined pair scratch".into());
            }
        }
        let (n_plan, n_gather) = self.emit_pre(launcher, cfg, w, r_block_in, nodes)?;
        // Who read each bank last. The plan comes after every product of the block before, and
        // whoever waits for the last readers of a bank waits for all its earlier ones.
        let mut readers = [vec![n_plan], vec![n_plan]];
        let mut turn = 0;
        // Issue the shared products in the two unpack phases. Each can run on MME
        // while TPC fills the first bank of that phase. Neither reads a routed result.
        let mut shared = self.emit_shared_first(launcher, cfg, w, r_post_mixer, None, nodes)?;
        let mut input = n_gather;
        let mut results = vec![];
        for (is_w2, pieces) in [(false, plan.p_w1), (true, plan.p_w2)] {
            let n = if is_w2 { plan.d_lat } else { plan.d_exp };
            let rows = plan.pooled_rows();
            let tmp = paired.map(|s| {
                let off = if is_w2 { 4 * u64::from(rows) * u64::from(plan.d_exp) } else { 0 };
                s.subspan(off, 4 * u64::from(rows) * u64::from(n)).map_err(|e| e.to_string())
            }).transpose()?;
            for wave in 0..plan.n_waves {
                for piece in 0..pieces {
                    let op = TrainOp { is_w2, wave, piece, route_word_off: 0 };
                    let after = std::mem::take(&mut readers[turn]);
                    readers[turn] =
                        self.emit_plain_op(launcher, cfg, w, op, [bank0, bank1][turn], after, input, tmp, nodes)?;
                    turn ^= 1;
                }
            }
            if let Some(src) = tmp {
                let sc = &self.scratch_layout;
                let dst = if is_w2 { sc.yb } else { sc.h_bufs[0].ok_or("missing pair H")? }.bind(self.scratch)?;
                let copy = launcher.launch(K::NcRelu2, &[(src, &[2 * n, rows]), (dst, &[n, rows])],
                    &[plan.slot_rows], space_2d(n / 128, rows)?)?;
                let after = readers.concat();
                results = vec![nodes.len()];
                nodes.push(Node { op: Operation::Tpc(copy), after });
            } else {
                results = readers.concat();
            }
            if !is_w2 {
                shared = self.emit_shared_second(launcher, cfg, w, shared, nodes)?;
                input = self.emit_relu(launcher, cfg, &results, nodes)?;
            }
        }
        let mut done = self.emit_post_routed(launcher, cfg, w, &results, nodes)?;
        done.extend(shared);
        self.emit_residual(launcher, cfg, w, r_post_mixer, r_out, done, nodes)?;
        Ok(nodes.len() - 1)
    }

    /// Unpacks the matrices of `op` into `bank` and multiplies each with the rows of its slot. Gives
    /// the products, after which the bank is free again.
    // TODO(rusty-bends-overhaul): slot i reads exactly the matrix the unpack put at place i of the bank.
    #[allow(clippy::too_many_arguments)]
    fn emit_plain_op(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        op: TrainOp,
        bank: Span,
        unpack_after: Vec<usize>,
        input_after: usize,
        paired: Option<Span>,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let (sc, plan) = (&self.scratch_layout, &self.plan);
        let part = |s: Span, off: u64, bytes: u64| s.subspan(off, bytes).map_err(|e| format!("joined experts: {e}"));
        let who = part(sc.who.bind(self.scratch)?, u64::from(op.wave) * 128, u64::from(plan.w_exp) * 4)?;
        let (k, n, matrix) = if op.is_w2 {
            (plan.d_exp, plan.d_lat / plan.p_w2, plan.w2_piece_bytes_per_expert())
        } else {
            (plan.d_lat, plan.d_exp / plan.p_w1, plan.w1_piece_bytes_per_expert())
        };
        let stride = 2 * u64::from(n) * u64::from(super::banks::pitch(bank, n, k, plan.w_exp)?);
        let (unpack, input, output, first) = if op.is_w2 {
            let first = u64::from(op.piece) * u64::from(plan.pooled_rows()) * u64::from(n) * 2;
            let at = self.emit_unpack_w2(launcher, cfg, w, op, bank, who, paired.is_some(), unpack_after, nodes)?;
            (at, sc.act_buf, sc.yb, first)
        } else {
            let out = sc.h_bufs[op.piece as usize].ok_or("missing h_buf")?;
            (self.emit_unpack_w1(launcher, cfg, w, op, bank, who, paired.is_some(), unpack_after, nodes)?, sc.xg, out, 0)
        };
        let (input, output) = (input.bind(self.scratch)?, output.bind(self.scratch)?);
        let h = plan.slot_rows;
        let [a_bytes, c_bytes] = [k, n].map(|row| u64::from(h) * u64::from(row) * 2);
        let view = |s: Span, row: u32| Bf16Matrix::new(s.address(), s.bytes(), row);
        // Only the diagonal blocks are consumed. A remains in slot order,
        // B concatenates the two column ranges at each K, C has double pitch.
        // TODO(rusty-bends-overhaul): row r consumes only columns of slot (r / 4) % 2 before any activation or combine.
        if let Some(dst) = paired {
            let wave = u64::from(op.wave);
            let a = part(input, wave * 2 * a_bytes, 2 * a_bytes)?;
            let b = part(bank, 0, 2 * matrix)?;
            let c = part(dst, wave * 4 * c_bytes, 4 * c_bytes)?;
            let g = Gemm::bf16(2 * h, k, 2 * n, view(a, k), view(b, 2 * n), view(c, 2 * n))
                .map_err(|e| format!("paired expert product: {e:?}"))?;
            let id = nodes.len();
            nodes.push(Node { op: Operation::Gemm(g), after: vec![unpack, input_after] });
            return Ok(vec![id]);
        }
        let mut products = Vec::with_capacity(plan.w_exp as usize);
        for i in 0..plan.w_exp {
            let slot = u64::from(op.wave * plan.s_wave + i);
            let a = part(input, slot * a_bytes, a_bytes)?;
            let b = part(bank, u64::from(i) * stride, matrix)?;
            let c = part(output, first + slot * c_bytes, c_bytes)?;
            // The template a routed product has for this slot, so the arithmetic is the same.
            let g = Gemm::bf16(h, k, n, view(a, k), view(b, n), view(c, n))
                .map_err(|e| format!("joined product {h}x{k}x{n}: {e:?}"))?;
            products.push(nodes.len());
            nodes.push(Node { op: Operation::Gemm(g), after: vec![unpack, input_after] });
        }
        Ok(products)
    }
}
