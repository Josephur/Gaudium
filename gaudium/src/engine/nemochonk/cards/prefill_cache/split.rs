//! Mixers of a tile wider than 1,024 rows whose programs run once for each piece of it
//! ([`MixerSplit`](super::MixerSplit)). A loop copies a piece to fixed buffers, runs its body and
//! copies the result back; with direct offsets every piece has programs of its own and no copies.
use super::compile::{append_dsa_steps, emit_mixer_write_boundary};
use super::layout::{
    push_compute, FullSparseScanSite, NextReadSpec, PlannedPrefillDag, PlannedSplitLoop, PrefillCtrlLayout,
    PrefillDagKind, PrefillProgramKey, SplitCopySpec,
};
use super::options::PrefillOptions;
use super::plan_dsa::{emit_index_scan, emit_sparse_mqa_mixer_chunk, index_prep, AttnRows, AttnWork};
use super::plan_gdp::{emit_gdp_mixer_chunk, lower_wave, Wave, WaveRows};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{MixerInput, PinnedLauncher};
use crate::engine::nemochonk::cards::direct_stage::{ScratchBump, PREFILL_MIXER_CHUNK_ROWS as PIECE_ROWS};
use crate::engine::nemochonk::cards::stage_loader::{GdpWeightsPlan, SparseMqaWeightsPlan, StageBlockPlan};
use crate::engine::nemochonk::experts::moe::emit_bf16_nk_rows;
use crate::engine::nemochonk::recurrent::{
    gdp_dag_predecessors, lower_gate_strided, split_span_halves, GdpGeometry, GdpStep, GdpTile, GDP_CHUNK_TOKENS,
    GDP_DK, GDP_DV, GDP_HOUSEHOLDER,
};
use crate::engine::nemochonk::sparse::{DsaGeometry, DSA_ATTN_WAVE_Q, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM};
use crate::engine::nemochonk::spec::DsaSharing;
use crate::engine::nemochonk::state::{BoundGdpBlock, BoundSparseBlock};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    tpc::Element,
};

type OnPinned<'a> = &'a mut dyn FnMut(&Pinned) -> Result<(), String>;

/// The tile a mixer runs on, in whole pieces of 1,024 rows.
#[derive(Clone, Copy)]
pub(super) struct Tile<'a> {
    pub ctrl: &'a PrefillCtrlLayout,
    pub key: PrefillProgramKey,
    pub options: PrefillOptions,
    pub d: u32,
    pub s: u32,
    pub pieces: u32,
    pub norm_eps: f32,
    pub max_forget: f32,
    pub arena_base: Span,
    pub sram: Option<Span>,
    pub block_in: Span,
    pub post_mixer: Span,
}

impl Tile<'_> {
    fn rows(&self) -> u32 {
        self.pieces * PIECE_ROWS
    }

    fn stream_row_bytes(&self) -> u64 {
        u64::from(self.d) * u64::from(self.s) * 2
    }

    // TODO(rusty-bends-overhaul): the pieces of a buffer are equal, disjoint and cover it.
    fn piece(&self, full: Span, i: u32) -> Result<Span, String> {
        let (n, bytes) = (u64::from(self.pieces), full.bytes());
        if i >= self.pieces || !bytes.is_multiple_of(n) {
            return Err(format!("internal: no piece {i} of {n} in {bytes} bytes"));
        }
        full.subspan(u64::from(i) * (bytes / n), bytes / n).map_err(|e| e.to_string())
    }
}

/// A buffer of the whole tile and the one that holds a piece of it inside the loop.
#[derive(Clone, Copy)]
struct Staged {
    full: Span,
    piece: Span,
    kind: Element,
}

const fn staged(full: Span, piece: Span, kind: Element) -> Staged {
    Staged { full, piece, kind }
}

/// `body` once for each piece. With `cursor` the position the kernels read moves with the pieces and
/// is back at the start of the tile afterwards.
// TODO(rusty-bends-overhaul): pass i reads piece i of every input, writes piece i of every output and
// sees position cursor + i * 1024; after the last pass the cursor is the one the tile started with.
fn split_loop(tile: &Tile, into: &[Staged], out: &[Staged], cursor: bool, body: Vec<PlannedPrefillDag>) -> Result<PlannedPrefillDag, String> {
    let line = |i: u32| SplitCopySpec { src: tile.ctrl.s_chunk_cur_lines[i as usize], dst: tile.ctrl.s_cur_line, kind: Element::F32 };
    let (mut before, mut after) = (Vec::new(), Vec::new());
    for i in 0..tile.pieces {
        let load = |s: &Staged| Ok(SplitCopySpec { src: tile.piece(s.full, i)?, dst: s.piece, kind: s.kind });
        let store = |s: &Staged| Ok(SplitCopySpec { src: s.piece, dst: tile.piece(s.full, i)?, kind: s.kind });
        let mut loads = into.iter().map(load).collect::<Result<Vec<_>, String>>()?;
        let mut stores = out.iter().map(store).collect::<Result<Vec<_>, String>>()?;
        if cursor {
            loads.push(line(i));
            stores.extend((i + 1 == tile.pieces).then(|| line(0)));
        }
        for copy in loads.iter().chain(&stores) {
            copy.to_node()?;
        }
        before.push(loads);
        after.push(stores);
    }
    let l = PlannedSplitLoop { chunks: tile.pieces, per_chunk_in_copies: before, body, per_chunk_out_copies: after };
    Ok(PlannedPrefillDag::of(PrefillDagKind::SplitLoop(l), Vec::new(), Vec::new()))
}

/// Where a loop over whole mixers and dense layers keeps the piece it works on.
#[derive(Clone, Copy)]
pub(super) struct Staging {
    streams_in: Span,
    streams_out: Span,
    positions: Span,
    pub work: Span,
}

impl Staging {
    // TODO(rusty-bends-overhaul): the parts are disjoint and inside `block_work`.
    pub(super) fn take(block_work: Span, d: u32, s: u32, topk: u32) -> Result<Self, String> {
        let mut sc = ScratchBump::new(block_work);
        Ok(Self {
            streams_in: sc.take(d * s, PIECE_ROWS, 2)?,
            streams_out: sc.take(d * s, PIECE_ROWS, 2)?,
            positions: sc.take(topk, PIECE_ROWS, 4)?,
            work: sc.remaining_span()?,
        })
    }

    /// A layer that reads the streams `from` and writes them `to`. `body` gets the buffers of a piece.
    pub(super) fn stream_loop(
        &self,
        tile: &Tile,
        [from, to]: [Span; 2],
        body: impl FnOnce([Span; 2], Span) -> Result<Vec<PlannedPrefillDag>, String>,
    ) -> Result<PlannedPrefillDag, String> {
        let body = body([self.streams_in, self.streams_out], self.work)?;
        let (load, store) = (staged(from, self.streams_in, Element::Bf16), staged(to, self.streams_out, Element::Bf16));
        split_loop(tile, &[load], &[store], false, body)
    }
}

/// A recurrent mixer as a loop. `input` are buffers for the rows of a piece.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gdp_loop(
    launcher: &dyn PinnedLauncher,
    tile: &Tile,
    block: &StageBlockPlan,
    gp: &GdpWeightsPlan,
    state: BoundGdpBlock,
    geom: GdpGeometry,
    staging: &Staging,
    input: MixerInput,
    dags: &mut Vec<PlannedPrefillDag>,
    mut on_pinned: OnPinned,
) -> Result<(), String> {
    let gw = gp.bind(tile.arena_base.subspan(block.mixer_slice.offset, gp.total_bytes).map_err(|e| e.to_string())?)?;
    let key = tile.key;
    let done = staging.stream_loop(tile, [tile.block_in, tile.post_mixer], |[from, to], work| {
        let mut body = Vec::new();
        let (parity, conv) = emit_gdp_mixer_chunk(
            launcher, gp, &gw, state, geom, tile.ctrl, tile.d, tile.s, geom.heads, geom.conv_channels,
            geom.heads * GDP_DV, PIECE_ROWS, key.state_parity, key.conv_slot_in, tile.norm_eps, tile.max_forget, from,
            to, work, input, false, NextReadSpec::None, tile.options.head_pingpong, &mut body, &mut on_pinned,
        )?;
        same_state(block, state, key, parity.into(), conv)?;
        Ok(body)
    })?;
    dags.push(done);
    Ok(())
}

/// A pass must leave the recurrent state where the next one, with the same addresses, looks for it.
// TODO(rusty-bends-overhaul): 1,024 rows advance the state by a multiple of its slots, and an even
// number of waves ends in the convolution slot the first one read.
fn same_state(block: &StageBlockPlan, state: BoundGdpBlock, key: PrefillProgramKey, parity: u32, conv: u32) -> Result<(), String> {
    let first = u32::from(key.state_parity) % state.slots;
    if parity % state.slots != first || (state.conv_side() > 0 && conv != key.conv_slot_in) {
        return Err(format!(
            "block {} cannot run in a loop: 1,024 rows move its state from slot {first} to {parity} of {} and its convolution from {} to {conv}",
            block.block_idx, state.slots, key.conv_slot_in
        ));
    }
    Ok(())
}

/// A sparse attention mixer as a loop. `input` are buffers for the rows of a piece.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sparse_loop(
    launcher: &dyn PinnedLauncher,
    tile: &Tile,
    block: &StageBlockPlan,
    sp: &SparseMqaWeightsPlan,
    state: BoundSparseBlock,
    geom: DsaGeometry,
    staging: &Staging,
    positions: Span,
    input: MixerInput,
    dags: &mut Vec<PlannedPrefillDag>,
    mut on_pinned: OnPinned,
) -> Result<(), String> {
    let sw = sp.bind(tile.arena_base.subspan(block.mixer_slice.offset, sp.total_bytes).map_err(|e| e.to_string())?)?;
    let shared = matches!(state.sharing, DsaSharing::Shared);
    let mut body = Vec::new();
    emit_sparse_mqa_mixer_chunk(
        launcher, sp, &sw, tile.sram, state.cache, shared, tile.key.ctx_bucket.min(state.cache.max_len), geom,
        tile.options, tile.ctrl, tile.d, tile.s, geom.q_heads, geom.idx_heads, PIECE_ROWS, 0, tile.norm_eps,
        tile.max_forget, u64::from(tile.d) * 2, tile.stream_row_bytes(),
        sw.mixer_read_logit.ok_or("trunk Sparse MQA missing mixer_read_logit")?,
        sw.mixer_write_logit.ok_or("trunk Sparse MQA missing mixer_write_logit")?,
        sw.mixer_retention_logit.ok_or("trunk Sparse MQA missing mixer_retention_logit")?,
        staging.streams_in, staging.streams_out, staging.work, staging.positions, input, false, NextReadSpec::None,
        &mut body, &mut on_pinned,
    )?;
    let mut into = vec![staged(tile.block_in, staging.streams_in, Element::Bf16)];
    let mut out = vec![staged(tile.post_mixer, staging.streams_out, Element::Bf16)];
    if shared { &mut into } else { &mut out }.push(staged(positions, staging.positions, Element::F32));
    dags.push(split_loop(tile, &into, &out, true, body)?);
    Ok(())
}

/// The input of a hoisted mixer: what the write before left, or else a launch that reads it.
fn hoisted_input(
    launcher: &dyn PinnedLauncher,
    on_pinned: OnPinned,
    tile: &Tile,
    ready: Option<Span>,
    buffer: Span,
    [read_logit, norm_w]: [Span; 2],
    nodes: &mut Vec<Node>,
) -> Result<(Span, Vec<usize>), String> {
    if let Some(h) = ready {
        return Ok((h, Vec::new()));
    }
    let input = MixerInput { bf16: Some(buffer), fp8: None, deps: Vec::new() };
    let from = [tile.block_in, read_logit, norm_w];
    let done = input.fill(launcher, on_pinned, [tile.d, tile.s, tile.rows()], tile.norm_eps, from, &[], nodes)?;
    Ok((buffer, done.deps))
}

/// The output product of a hoisted mixer over the whole tile and the write of its streams.
#[allow(clippy::too_many_arguments)]
fn hoisted_write(
    launcher: &dyn PinnedLauncher,
    on_pinned: OnPinned,
    tile: &Tile,
    (width, from, wo): (u32, Span, Span),
    [write_logit, retention_logit]: [Span; 2],
    next: NextReadSpec,
    work: Span,
    dags: &mut Vec<PlannedPrefillDag>,
) -> Result<(), String> {
    let (d, rows) = (tile.d, tile.rows());
    let update = ScratchBump::new(work).take(d, rows, 2)?;
    let mut nodes = Vec::new();
    let done = emit_bf16_nk_rows(rows, width, d, [from, wo, update], &[], &mut nodes)?;
    emit_mixer_write_boundary(
        launcher, on_pinned, d, tile.s, rows, tile.max_forget, tile.norm_eps, tile.block_in, update, None, write_logit,
        retention_logit, tile.post_mixer, next, &done, &mut nodes,
    )?;
    push_compute(dags, nodes, Vec::new());
    Ok(())
}

fn gdp_nodes(launcher: &dyn PinnedLauncher, on_pinned: OnPinned, steps: &[GdpStep], after: &[Vec<usize>]) -> Result<Vec<Node>, String> {
    let node = |(step, after): (&GdpStep, &Vec<usize>)| {
        let op = match step {
            GdpStep::Product(op) => op.clone(),
            GdpStep::Kernel(p, tensors, scalars) => {
                on_pinned(p)?;
                Operation::Tpc(launcher.launch_pinned(p, tensors, scalars)?)
            }
        };
        Ok(Node { op, after: after.clone() })
    };
    steps.iter().zip(after).map(node).collect()
}

/// A recurrent mixer whose products run over the whole tile. Only the recurrence runs piece after
/// piece. The products give each row the same bits at any tile width.
// TODO(rusty-bends-overhaul): the tile's buffers, a piece's buffers and the work space are disjoint.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gdp_hoisted(
    launcher: &dyn PinnedLauncher,
    tile: &Tile,
    block: &StageBlockPlan,
    gp: &GdpWeightsPlan,
    state: BoundGdpBlock,
    geom: GdpGeometry,
    block_work: Span,
    direct: bool,
    (ready, buffer): (Option<Span>, Span),
    next: NextReadSpec,
    dags: &mut Vec<PlannedPrefillDag>,
    on_pinned: OnPinned,
) -> Result<(), String> {
    let gw = gp.bind(tile.arena_base.subspan(block.mixer_slice.offset, gp.total_bytes).map_err(|e| e.to_string())?)?;
    let (d, rows, out_dim) = (tile.d, tile.rows(), geom.heads * GDP_DV);
    let take = |sc: &mut ScratchBump, rows: u32| -> Result<[Span; 5], String> {
        Ok([
            sc.take(geom.conv_channels, rows, 2)?,
            sc.take(out_dim, rows, 2)?,
            sc.take(64, rows, 4)?,
            sc.take(64, GDP_HOUSEHOLDER * rows, 4)?,
            sc.take(out_dim, rows, 2)?,
        ])
    };
    let mut sc = ScratchBump::new(block_work);
    let full = take(&mut sc, rows)?;
    let [qkv, z, eg, beta, core] = full;
    let work = sc.remaining_span()?;

    let mut pre = ScratchBump::new(work);
    let (dec, beta_in) = (pre.take(gp.decay_pad_rows, rows, 2)?, pre.take(gp.beta_pad_rows, rows, 2)?);
    let mut nodes = Vec::new();
    let read = [gw.mixer_read_logit, gw.mixer_norm_w];
    let (h, after) = hoisted_input(launcher, on_pinned, tile, ready, buffer, read, &mut nodes)?;
    emit_bf16_nk_rows(rows, d, geom.conv_channels, [h, gw.wqkv, qkv], &after, &mut nodes)?;
    emit_bf16_nk_rows(rows, d, out_dim, [h, gw.wo_gate, z], &after, &mut nodes)?;
    let mut gates = emit_bf16_nk_rows(rows, d, gp.decay_pad_rows, [h, gw.w_decay_pad, dec], &after, &mut nodes)?;
    gates.extend(emit_bf16_nk_rows(rows, d, gp.beta_pad_rows, [h, gw.w_beta_pad, beta_in], &after, &mut nodes)?);
    let gate = lower_gate_strided(
        geom, rows, gp.decay_pad_rows, gp.beta_pad_rows, dec, beta_in, gw.a_log, gw.dt_bias, tile.ctrl.s_slot_full, eg, beta,
    )
    .map_err(|e| e.to_string())?;
    nodes.extend(gdp_nodes(launcher, on_pinned, &[gate], &[gates])?);
    push_compute(dags, nodes, Vec::new());

    let piece = Recurrence { tile, block, gw: &gw, state, geom };
    if direct {
        let mut after = None;
        for i in 0..tile.pieces {
            let mut part = full;
            for span in &mut part {
                *span = tile.piece(*span, i)?;
            }
            dags.push(piece.plan(launcher, on_pinned, part, work, &mut after)?);
        }
    } else {
        let mut sc = ScratchBump::new(work);
        let part = take(&mut sc, PIECE_ROWS)?;
        let body = vec![piece.plan(launcher, on_pinned, part, sc.remaining_span()?, &mut None)?];
        let kinds = [Element::Bf16, Element::Bf16, Element::F32, Element::F32, Element::Bf16];
        let copies: Vec<_> = full.into_iter().zip(part).zip(kinds).map(|((f, p), k)| staged(f, p, k)).collect();
        dags.push(split_loop(tile, &copies[..4], &copies[4..], false, body)?);
    }
    hoisted_write(
        launcher, on_pinned, tile, (out_dim, core, gw.wo), [gw.mixer_write_logit, gw.mixer_retention_logit], next, work, dags,
    )
}

/// The recurrence of a piece without the products before and after it.
struct Recurrence<'a> {
    tile: &'a Tile<'a>,
    block: &'a StageBlockPlan,
    gw: &'a crate::engine::nemochonk::cards::stage_loader::GdpWeightSpans,
    state: BoundGdpBlock,
    geom: GdpGeometry,
}

impl Recurrence<'_> {
    /// `after` keeps the edges of the first piece. The others have the same steps on other rows.
    // TODO(rusty-bends-overhaul): the waves cover the piece in order and each one starts from the
    // state and the convolution rows the one before it left.
    fn plan(
        &self,
        launcher: &dyn PinnedLauncher,
        on_pinned: OnPinned,
        [qkv, z, eg, beta, core]: [Span; 5],
        work: Span,
        after: &mut Option<Vec<Vec<usize>>>,
    ) -> Result<PlannedPrefillDag, String> {
        let Self { tile, block, gw, state, geom } = *self;
        let (h, key) = (geom.heads, tile.key);
        let chunks = PIECE_ROWS / GDP_CHUNK_TOKENS;
        let wave_rows = geom.wave_rows(chunks);
        let waves = PIECE_ROWS / wave_rows;
        if !PIECE_ROWS.is_multiple_of(wave_rows) || !waves.is_multiple_of(2) {
            return Err(format!("block {} cannot run in a loop: {PIECE_ROWS} rows in waves of {wave_rows}", block.block_idx));
        }
        let slot = |i: u32| state.state_slot(i).map_err(|e| e.to_string());
        let conv = |i: u32| state.conv_slot(i).map_err(|e| e.to_string());
        let first = u32::from(key.state_parity) % state.slots;
        same_state(block, state, key, first + chunks, key.conv_slot_in)?;

        let mut sc = ScratchBump::new(work);
        let rows = WaveRows { qkv, z, eg, beta, o: sc.take(GDP_DV, h * PIECE_ROWS, 4)?, core };
        let convs = match state.conv_side() {
            0 => [conv(0)?, sc.alloc(conv(0)?.bytes())?],
            side => [conv(key.conv_slot_in)?, conv(if key.conv_slot_in < side { side } else { 0 })?],
        };
        let states = [slot(first)?, sc.alloc(slot(0)?.bytes())?];
        let gdp = GdpTile::new(geom, wave_rows).map_err(|e| e.to_string())?.head_pingpong(tile.options.head_pingpong);
        let wave_chunks = wave_rows / GDP_CHUNK_TOKENS;
        let shared = [
            sc.take(GDP_DK, wave_rows * 4 * h, 4)?,
            sc.take(GDP_DK, 64 * h * wave_chunks, 4)?,
            sc.take(GDP_DV, 64 * h * wave_chunks, 4)?,
        ];
        let base = gdp.work(sc.alloc(gdp.work_bytes())?).map_err(|e| e.to_string())?;

        let mut steps = Vec::new();
        for i in 0..waves {
            let mut own = base;
            if i > 0 {
                own.ab = sc.take(64, 64 * h * wave_chunks, 4)?;
                own.d = sc.take(GDP_DV, 64 * h * wave_chunks, 4)?;
            }
            let turn = |[a, b]: [Span; 2]| if i % 2 == 0 { [a, b] } else { [b, a] };
            let wave = Wave {
                off: i * wave_rows,
                rows: wave_rows,
                conv: turn(convs),
                state: turn(states),
                slot: tile.ctrl.s_slot_full,
                end: None,
            };
            steps.extend(lower_wave(geom, &gdp, gw, &rows, shared, &own, &wave)?);
        }
        let mut reuse: Vec<Span> = shared.into_iter().chain(convs).collect();
        for state in states {
            // (the two groups of heads each cover a half exactly)
            if gdp.uses_head_pingpong() {
                reuse.extend(split_span_halves(state).map_err(|e| e.to_string())?);
            } else {
                reuse.push(state);
            }
        }
        reuse.extend(gdp.shared_reuse_spans(&base, true).map_err(|e| e.to_string())?);
        let mut seen = std::collections::BTreeSet::new();
        reuse.retain(|s| seen.insert((s.address(), s.bytes())));
        let after = match after {
            Some(edges) => edges,
            None => after.insert(gdp_dag_predecessors(&steps, &[]).map_err(|e| e.to_string())?),
        };
        Ok(PlannedPrefillDag::compute(gdp_nodes(launcher, on_pinned, &steps, after)?, reuse))
    }
}

/// A sparse attention mixer whose products and index queries are computed over the whole tile. The
/// index scan and the attention run piece after piece.
// TODO(rusty-bends-overhaul): the tile's buffers, a piece's buffers and the work space are disjoint,
// and the scan of piece i masks the keys of later pieces, which the tile has already stored.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sparse_hoisted(
    launcher: &dyn PinnedLauncher,
    tile: &Tile,
    block: &StageBlockPlan,
    sp: &SparseMqaWeightsPlan,
    state: BoundSparseBlock,
    geom: DsaGeometry,
    block_work: Span,
    positions: Span,
    direct: bool,
    (ready, buffer): (Option<Span>, Span),
    next: NextReadSpec,
    dags: &mut Vec<PlannedPrefillDag>,
    mut on_pinned: OnPinned,
) -> Result<(), String> {
    let sw = sp.bind(tile.arena_base.subspan(block.mixer_slice.offset, sp.total_bytes).map_err(|e| e.to_string())?)?;
    let (d, rows, q_dim, cache) = (tile.d, tile.rows(), geom.q_heads * DSA_HEAD_DIM, state.cache);
    let shared = matches!(state.sharing, DsaSharing::Shared);
    let (index_bytes, index_kind) = if geom.is_fp8_indexer() { (1, Element::U32) } else { (2, Element::Bf16) };
    // queries, keys, values, output, then the queries and weights of the index scan
    let take = |sc: &mut ScratchBump, rows: u32| -> Result<([Span; 4], Option<[Span; 2]>), String> {
        let four = [
            sc.take(q_dim, rows, 2)?,
            sc.take(DSA_HEAD_DIM, rows, 2)?,
            sc.take(DSA_HEAD_DIM, rows, 2)?,
            sc.take(q_dim, rows, 2)?,
        ];
        let index = if shared {
            None
        } else {
            Some([sc.take(DSA_IDX_HEAD_DIM, geom.idx_heads * rows, index_bytes)?, sc.take(64, rows, 4)?])
        };
        Ok((four, index))
    };
    let mut sc = ScratchBump::new(block_work);
    let (full, index) = take(&mut sc, rows)?;
    let work = sc.remaining_span()?;

    let mut nodes = Vec::new();
    let read = [sw.mixer_read_logit.ok_or("trunk Sparse MQA missing mixer_read_logit")?, sw.mixer_norm_w];
    let (h, after) = hoisted_input(launcher, on_pinned, tile, ready, buffer, read, &mut nodes)?;
    emit_bf16_nk_rows(rows, d, q_dim, [h, sw.wq, full[0]], &after, &mut nodes)?;
    emit_bf16_nk_rows(rows, d, DSA_HEAD_DIM, [h, sw.wk, full[1]], &after, &mut nodes)?;
    emit_bf16_nk_rows(rows, d, DSA_HEAD_DIM, [h, sw.wv, full[2]], &after, &mut nodes)?;
    if index.is_some() {
        let plan = sp.indexer.as_ref().ok_or("Full Sparse MQA missing IndexerWeightsPlan")?;
        let w = sw.indexer.ok_or("Full Sparse MQA missing IndexerWeightSpans")?;
        let mut pre = ScratchBump::new(work);
        let (_, _, mut steps, last) =
            index_prep(geom, plan, &w, rows, h, 0, &cache, tile.ctrl.s_cur_4, index, &mut pre)?;
        steps.push(last);
        append_dsa_steps(launcher, on_pinned, &steps, &after, &mut nodes)?;
    }
    push_compute(dags, nodes, Vec::new());

    let mut attend = |dags: &mut Vec<PlannedPrefillDag>, from, [q, k, v, out]: [Span; 4], index: Option<[Span; 2]>, out_pos, work| {
        let keys = tile.key.ctx_bucket.min(cache.max_len);
        if let Some([in_iq, in_weff]) = index.filter(|_| !geom.use_dense_short(keys)) {
            let site = FullSparseScanSite {
                chunk_rows: PIECE_ROWS,
                chunk_row_offset: from,
                in_iq,
                in_weff,
                opos_sp: out_pos,
                work_span: work,
                cache,
                ctrl_s_cur_4: tile.ctrl.s_cur_4,
            };
            emit_index_scan(launcher, on_pinned, geom, tile.sram, tile.options, site, tile.key.ctx_bucket, dags)?;
        }
        let attn = AttnWork::plan(geom, keys, PIECE_ROWS, false, &mut ScratchBump::new(work))?;
        let a = AttnRows { rows: PIECE_ROWS, from, qkv: [q, k, v], cache, cursor: tile.ctrl.s_cur_4, out_pos, out };
        for off in (0..PIECE_ROWS).step_by(DSA_ATTN_WAVE_Q as usize) {
            let (first, wave) = (off == 0, (PIECE_ROWS - off).min(DSA_ATTN_WAVE_Q));
            let mut nodes = Vec::new();
            append_dsa_steps(launcher, on_pinned, &attn.wave(geom, &a, off, wave, first)?, &[], &mut nodes)?;
            dags.push(PlannedPrefillDag::of(PrefillDagKind::AttentionWave, nodes, attn.reuse_spans(&cache, first)));
        }
        Ok::<_, String>(())
    };
    if direct {
        for i in 0..tile.pieces {
            let mut part = full;
            for span in &mut part {
                *span = tile.piece(*span, i)?;
            }
            let index = match index {
                Some([iq, weff]) => Some([tile.piece(iq, i)?, tile.piece(weff, i)?]),
                None => None,
            };
            attend(dags, i * PIECE_ROWS, part, index, tile.piece(positions, i)?, work)?;
        }
    } else {
        let mut sc = ScratchBump::new(work);
        let (part, part_index) = take(&mut sc, PIECE_ROWS)?;
        let part_positions = sc.take(geom.topk, PIECE_ROWS, 4)?;
        let mut body = Vec::new();
        attend(&mut body, 0, part, part_index, part_positions, sc.remaining_span()?)?;
        let copies: Vec<_> = full.into_iter().zip(part).map(|(f, p)| staged(f, p, Element::Bf16)).collect();
        let (mut into, mut out) = (copies[..3].to_vec(), copies[3..].to_vec());
        if let (Some([iq, weff]), Some([part_iq, part_weff])) = (index, part_index) {
            into.extend([staged(iq, part_iq, index_kind), staged(weff, part_weff, Element::F32)]);
        }
        if shared { &mut into } else { &mut out }.push(staged(positions, part_positions, Element::F32));
        dags.push(split_loop(tile, &into, &out, true, body)?);
    }
    let write = [
        sw.mixer_write_logit.ok_or("trunk Sparse MQA missing mixer_write_logit")?,
        sw.mixer_retention_logit.ok_or("trunk Sparse MQA missing mixer_retention_logit")?,
    ];
    hoisted_write(launcher, &mut on_pinned, tile, (q_dim, full[3], sw.wo), write, next, work, dags)
}
