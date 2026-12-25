//! The routed experts of the lanes' steps: their weights and rows, and how a pass of them
//! (`direct_experts`) goes into a program of a layer.
//!
//! All lanes go through one pass, a row each or, where a step verifies their drafts, a few. A lane
//! without output takes the routes of one that has some, so it reads no expert's matrices of its own
//! ([`Rows::lines`]).
use super::{contract, Bf16, Dims, Input, Output, Program, Result, F32, I32};
use crate::engine::direct_experts::{self, rows::Rows as Width, Buffers, Layer, Pass, SlotShape, ROW_LINE};
use g2cf_exec::arena::Span;

/// The experts of a layer and those a row goes to, and channels inside one.
pub(super) const BANK: u32 = 256;
pub(super) const ROUTES: u32 = 8;
const INTER: u32 = 512;

/// The numbers of lanes that a pass has programs for: it groups the rows of a step whose slot words one
/// program writes. In `fp8` the rows of three lanes do not divide the boxes of a row's hidden values.
// TODO(rusty-bends-overhaul): a pass of the lanes is never wider than the words one program publishes, and
// every program of an admitted pass has whole boxes.
pub(in super::super) fn lanes(n: u64, fp8: bool) -> std::result::Result<(), String> {
    let fits = u32::try_from(n).is_ok_and(|n| Width::new(n).is_ok());
    match (fits, fp8 && n == 3) {
        (false, _) => Err(format!("Direct Qwen3.6 with routed experts runs 1 to 4 lanes or 8, not {n}")),
        (_, true) => Err("Direct Qwen3.6 with routed experts in FP8 runs 1, 2, 4 or 8 lanes, not 3 yet".into()),
        _ => Ok(()),
    }
}

/// The numbers of lanes whose drafts one pass verifies: rows of its programs, which more than eight
/// share the lists of.
// TODO(rusty-bends-overhaul): a step that verifies drafts has a pass for exactly its rows.
pub(in super::super) fn drafting(n: u64) -> std::result::Result<(), String> {
    if matches!(n, 2 | 4 | 8) { Ok(()) } else { Err(format!("Direct Qwen3.6 with routed experts drafts on 1, 2, 4 or 8 lanes, not {n}")) }
}

/// The pass of a step of `rows` rows, those of all its lanes.
pub(super) fn pass(rows: u32) -> Pass {
    let rows = rows.into();
    Pass { rows, routes: ROUTES.into(), experts: BANK.into(), slots: SlotShape::of_rows(rows) }
}

/// The router's choice of experts and the gated product of the shared one, over the rows of a step.
pub(super) fn programs(d: &Dims, t: u32) -> Result<[Program; 2]> {
    let n = d.inter;
    Ok([
        contract("gaudium_moe_route", &[1], &[
            (Input(F32), &[BANK, t]), (Input(Bf16), &[1, t]), (Output(I32), &[ROUTES, t]), (Output(F32), &[ROUTES, t]),
            (Output(Bf16), &[BANK, t]), (Output(F32), &[TABLE, 2, t]), (Output(Bf16), &[ROUTES, t]),
        ])?,
        contract("gaudium_moe_act", &[INTER, BANK], &[
            (Input(Bf16), &[n, t]), (Input(Bf16), &[n, t]), (Input(F32), &[TABLE, 2, t]), (Output(Bf16), &[n, t]),
        ])?,
    ])
}

/// Channels of a half of the router's table: a weight for every second expert, and the shared one's.
const TABLE: u32 = BANK / 2 + 64;

/// The weights of a layer beside those of its shared expert.
#[derive(Clone)]
pub(super) struct Weights {
    pub router: Span,
    /// The gate of the shared expert.
    pub shared: Span,
    w12: Span,
    w3: Span,
    scales: Option<[Span; 2]>,
}

impl Weights {
    /// Those `field` finds by name and bytes, for experts in FP8 or in BF16.
    pub fn of(fp8: bool, field: impl Fn(&str, u64) -> Result<Span>) -> Result<Self> {
        let (h, n, bank, code) = (2048, u64::from(INTER), u64::from(BANK), if fp8 { 1 } else { 2 });
        Ok(Self {
            router: field("W_router", h * bank * 2)?,
            shared: field("W_sgate", h * 2)?,
            w12: field("EW12", h * 2 * n * bank * code)?,
            w3: field("EW3", n * h * bank * code)?,
            scales: if fp8 { Some([field("EW12_scale", 2 * n * bank * 4)?, field("EW3_scale", h * bank * 4)?]) } else { None },
        })
    }
}

/// What a step keeps between the calls of a layer, for each of its rows.
#[derive(Clone)]
pub(super) struct Rows {
    /// The gate and up products of the shared expert before their scales (nothing of a BF16 load).
    pub raw: [Span; 2],
    /// The router's scores in f32, and the shared expert's in BF16.
    pub logits: Span,
    pub shared: Span,
    /// The experts of a row and their weights, and the other forms its kernel gives them in.
    pub ids: Span,
    pub weights: Span,
    pub dense: Span,
    pub table: Span,
    pub short: Span,
    /// The experts' sum with the shared one.
    pub sum: Span,
    /// The rows' lines, of whose words the second says whose routes a row takes
    /// (`direct_experts::routes_from`).
    pub lines: Span,
    scratch: Span,
}

impl Rows {
    /// `all`: the lines of the widest step.
    pub fn take(d: &Dims, t: u32, all: Span, mut take: impl FnMut(u64) -> Result<Span>) -> Result<Self> {
        let (b, pass) = (u64::from(t), pass(t));
        let mut rows = |channels: u32, bytes: u64| take(b * u64::from(channels) * bytes);
        let raw = if d.fp8 { d.inter } else { 1 };
        Ok(Self {
            raw: [rows(raw, 2)?, rows(raw, 2)?],
            logits: rows(BANK, 4)?,
            shared: rows(1, 2)?,
            ids: rows(ROUTES, 4)?,
            weights: rows(ROUTES, 4)?,
            dense: rows(BANK, 2)?,
            table: rows(2 * TABLE, 4)?,
            short: rows(ROUTES, 2)?,
            sum: rows(d.hidden, 2)?,
            lines: all.subspan(0, b * u64::from(ROW_LINE) * 4)?,
            scratch: take(pass.scratch(d.fp8) + pass.line_bytes())?,
        })
    }

    /// The pass over the normed rows `x`, which adds the shared expert's `add`.
    pub fn routed(&self, rows: u32, w: &Weights, x: Span, add: Span) -> Result<(Pass, Layer)> {
        let (pass, fp8) = (pass(rows), w.scales.is_some());
        let (own, lines) = (pass.scratch(fp8), pass.line_bytes());
        let layer = Layer {
            rid: self.ids,
            rw: self.weights,
            x,
            add,
            out: self.sum,
            w12: w.w12,
            w3: w.w3,
            scales: w.scales,
            real_rows: None,
            rows_from: Some(self.lines),
            own: Buffers::cut(pass, fp8, self.scratch.subspan(0, own)?)?,
            lines: if lines > 0 { Some(self.scratch.subspan(own, lines)?) } else { None },
        };
        Ok((pass, layer))
    }
}

/// The room of [`Rows::lines`] for steps of up to `rows` rows, which every layer reads.
pub(super) fn lines_of(rows: u32, mut take: impl FnMut(u64) -> Result<Span>) -> Result<Span> {
    take(u64::from(rows) * u64::from(ROW_LINE) * 4)
}

/// The first `rows` lines of `lines`.
pub(super) fn first_lines(lines: Span, rows: u32) -> Result<Span> {
    Ok(lines.subspan(0, u64::from(rows) * u64::from(ROW_LINE) * 4)?)
}

/// The words of [`Rows::lines`] for rows that have output where `live` says so.
pub(super) fn lines(live: &[bool]) -> Vec<u8> {
    let line = |from: u32| (0..ROW_LINE).flat_map(move |i| if i == 1 { from } else { 0 }.to_le_bytes());
    direct_experts::routes_from(live).into_iter().flat_map(line).collect()
}
