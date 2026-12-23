//! Pack the full prompt pass into expert slots before splitting the physical
//! descriptor lists. Slot counts and assignment order are shared by both products.
use super::*;
use super::super::replay::{row_box, split, CORES};
use super::super::wide_prompt::{is_wide_rows, wide_build};
use crate::engine::direct_experts::{Pass, SlotShape};
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{I32, U32},
        IndexSpace, KernelSpec,
        Operand::{Input, Output},
        U32Slice,
    },
};

pub(super) const GROUP: &str = "direct_rows_group_gaudi2.o";
/// The grouping program of every wide prompt tile: it reads the width from its tensors.
pub(super) const GROUP_WIDE: &str = "direct_rows_group_wide_gaudi2.o";
pub(super) const GROUP_TRIM: &str = "direct_rows_group_trim_gaudi2.o";
pub(super) const COMB_PAD: &str = "direct_mcomb_pad_gaudi2.o";
pub(super) const COPY: &str = "direct_rows_copy_gaudi2.o";
const GROUP_WIDE_TEXT_SHA384: [u8; 48] = abi::pin("4d06a5d5da65f52f4e9d71007e93723f086a6dc18675e40a3ad19b48fae8ad1394a4930fa9828aac70d982221035f4fd");
const GROUP_TRIM_TEXT_SHA384: [u8; 48] = abi::pin("f71a58715e3c5be913e7817423546a770451081a75b7e3aef86fa609c6e617e6d24480248910a700ea6c4faaaf67c0d1");
const COMB_PAD_TEXT_SHA384: [u8; 48] = abi::pin("15bc912dd3935ea4ba1dac6e67ed05f50e1aaeb3009ec3688c6b3da998c51ae31b3aa4810839abc327541ae33a6a433f");

/// Single-user T=64 padded-row route trimming: on whenever the T=64 GDN prefill
/// commit is active on a non-batched single-user replay plan.
// TODO(rusty-bends-overhaul): T=64 route trimming never enables on batched, wide-prompt,
// non-commit, or non-64-row steps.
pub(super) const fn t64_route_trim(
    rows: u64,
    prefill_commit: bool,
    batched: bool,
    prompt_only: bool,
) -> bool {
    prefill_commit
        && rows == 64
        && !batched
        && !prompt_only
}

pub(super) const SLICE: U32Slice = U32Slice {
    output: 1,
    offset_scalar: 0,
    words: 64,
};
// TODO(rusty-bends-overhaul): bind 16, 32 and 64 to the base publisher and
// every wide prompt width to the authenticated wide object.
fn width(t: u32) -> std::result::Result<(), PacketError> {
    if !matches!(t, 16 | 32 | 64) && !is_wide_rows(u64::from(t)) {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_group(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [id, pos, words, count] = a else {
        return Err(PacketError::Job);
    };
    let t = id.size[1];
    width(t)?;
    if s.len() != usize::from(t > 64) || *g != experts::ONE {
        return Err(PacketError::Job);
    }
    rows::dense(id, &[8, t], 4)?;
    rows::dense(pos, &[8, t], 4)?;
    // (the wide program takes the rows of a slot as its scalar)
    let pass = pass_of(t, s.first().map_or(8, |&rows| rows)).ok_or(PacketError::Job)?;
    let slots = (pass.lists() * pass.slots.per_list()) as u32;
    rows::dense(words, &[slots], 4)?;
    rows::dense(count, &[slots], 4)
}
/// A pass of `t` rows with slots of `height`: eight up to 64 rows, a taller one above.
fn pass_of(t: u32, height: u32) -> Option<Pass> {
    let shape = SlotShape::new(height.into(), SLICE.words.into())?;
    ((t > 64) == (shape != SlotShape::SMALL)).then_some(step_experts(t.into(), shape))
}
/// Whether `pooled` slot rows are the lists of a pass of `t` rows, whatever the height of its slots.
// TODO(rusty-bends-overhaul): no two shapes of one width have the same number of slot rows.
fn is_pool(t: u32, pooled: u32) -> bool {
    [8, 32, 64].into_iter().filter_map(|height| pass_of(t, height)).any(|p| p.pooled_rows() == u64::from(pooled))
}
fn validate_group_trim(
    a: &[Tensor],
    s: &[u32],
    g: &IndexSpace,
) -> std::result::Result<(), PacketError> {
    let [id, cur0, pos, words, count] = a else {
        return Err(PacketError::Job);
    };
    if id.size[1] != 64 || !s.is_empty() || *g != experts::ONE {
        return Err(PacketError::Job);
    }
    rows::dense(id, &[8, 64], 4)?;
    rows::dense(cur0, &[1], 4)?;
    rows::dense(pos, &[8, 64], 4)?;
    rows::dense(words, &[320], 4)?;
    rows::dense(count, &[320], 4)
}
fn validate_comb_pad(
    a: &[Tensor],
    s: &[u32],
    g: &IndexSpace,
) -> std::result::Result<(), PacketError> {
    if g.grid[0] != 64 {
        return Err(PacketError::Job);
    }
    check(a, s, g, true)
}
fn validate_copy(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([words, dst], [offset]) = (a, s) else {
        return Err(PacketError::Job);
    };
    if *offset >= 32 || *g != experts::ONE {
        return Err(PacketError::Job);
    }
    rows::dense(words, &[64], 4)?;
    rows::dense(dst, &[64 + offset], 4)
}
// TODO(rusty-bends-overhaul): complete gate, up and activation planes of one 64-slot list, and
// one bounded count per slot. The kernel reads the slot height from its tensors.
fn validate_swiglu(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([gu, count, act], []) = (a, s) else {
        return Err(PacketError::Job);
    };
    if !matches!(gu.size[1], 8 | 32 | 64) || *g != slot_grid(gu.size[1]) {
        return Err(PacketError::Job);
    }
    rows::dense(gu, &[1024, gu.size[1], 64], 2)?;
    rows::dense(count, &[64], 4)?;
    rows::dense(act, &[512, gu.size[1], 64], 2)
}
fn row_grid(t: u32) -> IndexSpace {
    split([t, 1], [row_box(t), 1])
}
/// The slots of one list over every core where a slot is taller than in the steps of up to 64
/// rows, else over 16.
fn slot_grid(height: u32) -> IndexSpace {
    let tall = u64::from(height) > SlotShape::SMALL.rows();
    split([64, 1], [64u32.div_ceil(if tall { CORES } else { 16 }), 1])
}
fn check(
    a: &[Tensor],
    s: &[u32],
    g: &IndexSpace,
    combine: bool,
) -> std::result::Result<(), PacketError> {
    let t = g.grid[0];
    width(t)?;
    if s != [8] || *g != row_grid(t) {
        return Err(PacketError::Job);
    }
    let row = |v: &Tensor| rows::dense(v, &[2048, t], 2);
    let pool = |v: &Tensor| {
        let pooled = v.size[1];
        if !is_pool(t, pooled) {
            return Err(PacketError::Job);
        }
        rows::dense(v, &[2048, pooled], 2)
    };
    let positions = |v: &Tensor| rows::dense(v, &[8, t], 4);
    match (a, combine) {
        ([x, pos, xg], false) => {
            row(x)?;
            positions(pos)?;
            pool(xg)
        }
        ([yb, pos, rw, add, out], true) => {
            pool(yb)?;
            positions(pos)?;
            positions(rw)?;
            row(add)?;
            row(out)
        }
        _ => Err(PacketError::Job),
    }
}
#[cfg_attr(not(test), allow(dead_code))]
fn programs(t: u32) -> Result<[Program; 5]> {
    programs_with_mode(step_experts(t.into(), SlotShape::of_rows(t.into())), false)
}

fn programs_with_mode(pass: Pass, trim: bool) -> Result<[Program; 5]> {
    let (t, slots) = (u32::try_from(pass.rows)?, pass.slots);
    width(t)?;
    if pass_of(t, slots.rows() as u32) != Some(pass) {
        return Err(format!("no grouping program for {pass:?}").into());
    }
    if trim && t != 64 {
        return Err(format!("T64 route trim requested for T={t}").into());
    }
    let w = rows::Rows::new(8)?;
    let [mut gather, mut swiglu, mut reduce] = rows::programs(w)?;
    gather.space = row_grid(t);
    reduce.space = gather.space;
    gather.spec.validate = |a, s, g| check(a, s, g, false);
    swiglu.space = slot_grid(slots.rows() as u32);
    swiglu.spec.validate = validate_swiglu;
    if trim {
        reduce.file = COMB_PAD;
        reduce.spec.text_sha384 = COMB_PAD_TEXT_SHA384;
        reduce.spec.validate = validate_comb_pad;
    } else {
        reduce.spec.validate = |a, s, g| check(a, s, g, true);
    }
    let group_prog = if trim {
        Program {
            file: GROUP_TRIM,
            scalars: &[],
            space: experts::ONE,
            spec: KernelSpec {
                text_sha384: GROUP_TRIM_TEXT_SHA384,
                operands: &[Input(I32), Input(I32), Output(I32), Output(U32), Output(I32)],
                scalar_words: 0,
                validate: validate_group_trim,
            },
        }
    } else {
        let (group_file, group_sha, scalars): (_, _, &[u32]) = match (t, slots.rows()) {
            (65.., 64) => (GROUP_WIDE, GROUP_WIDE_TEXT_SHA384, &[64]),
            (65.., _) => (GROUP_WIDE, GROUP_WIDE_TEXT_SHA384, &[32]),
            _ => (
                GROUP,
                abi::pin("0a7eb4b5788b4bb6a2a093107782b8c2034672c80ecef505cfd20defa7c0b1ef01f64ce26fbadf8e16b65a80383516bd"),
                &[],
            ),
        };
        Program {
            file: group_file,
            scalars,
            space: experts::ONE,
            spec: KernelSpec {
                text_sha384: group_sha,
                operands: &[Input(I32), Output(I32), Output(U32), Output(I32)],
                scalar_words: scalars.len(),
                validate: validate_group,
            },
        }
    };
    let swiglu = wide_build(swiglu, t.into());
    Ok([
        group_prog,
        Program {file:COPY,scalars:&[0],space:experts::ONE,
            spec:KernelSpec{text_sha384:abi::pin("940f85da1049a7e8f8096450054a1d0e43a83e2b8322ac49fab8d89dc7b28ee73d352e60f1bde343b0f217ed9c6175c8"),
              operands:&[Input(U32),Output(U32)],scalar_words:1,validate:validate_copy}},
        gather,swiglu,reduce
    ])
}

// One point per 128 hidden values and row. The kernel reads the eight positions, experts and
// weights of a row one value at a time, once per box that holds any of the row. So the
// prompt-only widths cut by rows alone.
fn comb_space(t: u32) -> IndexSpace {
    split([16, t], if t > 64 { [16, row_box(t)] } else { [4, t / 4] })
}

// TODO(rusty-bends-overhaul): every grouped FP8 position owns one code row
// and one FP32 row scale inside the pooled batches.
fn validate_gather_fp8(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let t = g.grid[0];
    width(t)?;
    let ([x, pos, xg, xs], [8]) = (a, s) else {
        return Err(PacketError::Job);
    };
    if *g != row_grid(t) {
        return Err(PacketError::Job);
    }
    let pooled = xg.size[1];
    if !is_pool(t, pooled) {
        return Err(PacketError::Job);
    }
    rows::dense(x, &[2048, t], 2)?;
    rows::dense(pos, &[8, t], 4)?;
    rows::dense(xg, &[2048, pooled], 1)?;
    rows::dense(xs, &[1, pooled], 4)
}

fn validate_comb_fp8(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([yb, s3, scale, pos, rid, rw, add, out], [8]) = (a, s) else {
        return Err(PacketError::Job);
    };
    let t = pos.size[1];
    width(t)?;
    if *g != comb_space(t) {
        return Err(PacketError::Job);
    }
    let pooled = yb.size[1];
    if !is_pool(t, pooled) {
        return Err(PacketError::Job);
    }
    rows::dense(yb, &[2048, pooled], 2)?;
    rows::dense(s3, &[2048, 256], 4)?;
    rows::dense(scale, &[1, pooled], 4)?;
    for v in [pos, rid, rw] {
        rows::dense(v, &[8, t], 4)?;
    }
    rows::dense(add, &[2048, t], 2)?;
    rows::dense(out, &[2048, t], 2)
}

// TODO(rusty-bends-overhaul): one list of 64 slots, each as high as its pass makes them; the
// kernel reads the height from its tensors. The words start at coordinate 0.
fn validate_swiglu_fp8(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let height = a.first().ok_or(PacketError::Job)?.size[1];
    if !matches!(height, 8 | 32 | 64) || s != [0] || *g != slot_grid(height) {
        return Err(PacketError::Job);
    }
    rows::swiglu_fp8_views(a, height, 64, 64, 0)
}

/// The FP8 gather, SwiGLU and combine of a grouped pass.
fn fp8_programs(pass: Pass) -> Result<[Program; 3]> {
    let (t, slots) = (u32::try_from(pass.rows)?, pass.slots);
    width(t)?;
    let [mut gather, mut swiglu, mut comb] = rows::fp8_programs(rows::Rows::new(8)?);
    swiglu.space = slot_grid(slots.rows() as u32);
    swiglu.spec.validate = validate_swiglu_fp8;
    gather.space = row_grid(t);
    gather.spec.validate = validate_gather_fp8;
    comb.space = comb_space(t);
    comb.spec.validate = validate_comb_fp8;
    Ok([gather, swiglu, comb].map(|p| wide_build(p, t.into())))
}

impl Bound<'_> {
    /// The grouped pass over FP8 expert banks. The route plan and its words
    /// are the BF16 ones; the padded-row trim has no FP8 combine yet.
    // TODO(rusty-bends-overhaul): each batch's SwiGLU reads the same 64 words
    // as its W12 and W3 trains, and every scale row it writes is its own.
    fn grouped_fp8(&self, l: usize, storage: Span, offset: u64) -> Result<Vec<Work>> {
        let t = u32::try_from(self.p.rows)?;
        let [plan, copy, ..] = programs_with_mode(self.p.experts, false)?;
        let [gather, swiglu, combine] = fp8_programs(self.p.experts)?;
        let batches = self.p.experts.lists();
        // Rows of one slot, and of one list of 64 slots.
        let height = self.p.experts.slots.rows() as u32;
        let list = self.p.experts.slots.list_rows();
        let pooled = list * batches;
        let (dim, ids) = ([2048, t], [8, t]);
        let slots = [64 * batches as u32];
        let name = |s: &str| format!("L{l}_{s}");
        let tensor = |s: &str| self.t(&name(s));
        let bank = |s: &str| self.b.bank(&name(s));
        let pos = tensor("mw_pos")?;
        let cnt = tensor("mw_scnt")?.subspan(0, 256 * batches)?;
        let xg = tensor("mw_xg8")?.subspan(0, 2048 * pooled)?;
        let xs = tensor("mw_xs2")?.subspan(0, 4 * pooled)?;
        let yb = tensor("mw_yb2")?.subspan(0, 4096 * pooled)?;
        let scale = tensor("mw_as2")?.subspan(0, 4 * pooled)?;
        let words = self.id_lines.subspan(
            self.p.rows * CACHE_LINE + l as u64 * batches * 512,
            256 * batches,
        )?;
        if storage.overlaps(words) || !self.b.disjoint(words) {
            return Err("overlapping expert words".into());
        }
        let routes = storage.subspan(offset, 512 * batches)?;
        let v = |s, d: &[u32]| Tensor::dense(s, d);
        let pooled = u32::try_from(pooled)?;
        let mut ops = vec![
            Work::kernel(
                plan,
                vec![v(tensor("rid")?, &ids)?, v(pos, &ids)?, v(words, &slots)?, v(cnt, &slots)?],
                None,
            )?,
            Work::kernel(
                gather,
                vec![
                    v(tensor("h2")?, &dim)?,
                    v(pos, &ids)?,
                    v(xg, &[2048, pooled])?,
                    v(xs, &[1, pooled])?,
                ],
                None,
            )?,
        ];
        let input = g2cf_mme_desc::Input::Fp8_143 {
            bias_a: crate::engine::direct_fp8::FP8_BIAS,
            bias_b: crate::engine::direct_fp8::FP8_BIAS,
        };
        for batch in 0..batches {
            let route = routes.subspan(batch * 512, 512)?;
            let w = words.subspan(batch * 256, 256)?;
            let at = |i| route.subspan(i * 256u64, 256);
            for i in 0u64..2 {
                let (out, off) = SLICE.descriptor(storage, at(i)?)?;
                ops.push(Work::kernel(copy, vec![v(w, &[64])?, out], Some(off))?);
            }
            let train = |k: u32, n: u32, a, b, c, i| -> Result<Work> {
                Ok(Work::Routed(
                    CompactTrain::new(k, n, height, 64, &[(64, input)], a, b, 256, k * n, c, at(i)?)?,
                    64,
                ))
            };
            let sub = |s: &str, n: u64| -> Result<Span> {
                Ok(tensor(&format!("mw_w{batch}_{s}"))?.subspan(0, n)?)
            };
            let gu = sub("GU", list * 2048)?;
            let act = sub("ACT8", list * 512)?;
            let rows = |s: Span, n: u64| s.subspan(batch * list * n, list * n);
            ops.push(train(2048, 1024, rows(xg, 2048)?, bank("EW12")?, gu, 0)?);
            ops.push(Work::kernel(
                swiglu,
                vec![
                    v(gu, &[1024, height, 64])?,
                    v(bank("EW12_scale")?, &[1024, 256])?,
                    v(rows(xs, 4)?, &[1, height, 64])?,
                    v(cnt.subspan(batch * 256, 256)?, &[64])?,
                    v(w, &[64])?,
                    v(act, &[512, height, 64])?,
                    v(rows(scale, 4)?, &[1, height, 64])?,
                ],
                Some(0),
            )?);
            ops.push(train(512, 2048, act, bank("EW3")?, rows(yb, 4096)?, 1)?);
        }
        ops.push(Work::kernel(
            combine,
            vec![
                v(yb, &[2048, pooled])?,
                v(bank("EW3_scale")?, &[2048, 256])?,
                v(scale, &[1, pooled])?,
                v(pos, &ids)?,
                v(tensor("rid")?, &ids)?,
                v(tensor("rw")?, &ids)?,
                v(tensor("mo")?, &dim)?,
                v(tensor("mlp_sr")?, &dim)?,
            ],
            None,
        )?);
        Ok(ops)
    }

    // TODO(rusty-bends-overhaul): each assignment owns one row of the group.
    // W12 and W3 see the same 64 words and use exactly the same position indices.
    pub(super) fn grouped(&self, l: usize, storage: Span, offset: u64) -> Result<Vec<Work>> {
        if l >= LAYERS {
            return Err("bad expert layer".into());
        }
        if self.p.layout.fp8_experts() {
            return self.grouped_fp8(l, storage, offset);
        }
        let t = u32::try_from(self.p.rows)?;
        let trim = t64_route_trim(
            self.p.rows,
            self.prefill_commit,
            self.p.batched,
            self.p.prompt_only,
        );
        let [plan, copy, gather, swiglu, combine] = programs_with_mode(self.p.experts, trim)?;
        let batches = self.p.experts.lists();
        // Rows of one slot, and of one list of 64 slots.
        let height = self.p.experts.slots.rows();
        let list = self.p.experts.slots.list_rows();
        let dim = [2048, t];
        let ids = [8, t];
        let slots = [64 * batches as u32];
        let all = [2048, height as u32 * slots[0]];
        let name = |s: &str| format!("L{l}_{s}");
        let tensor = |s: &str| self.t(&name(s));
        let bank = |s: &str| self.b.bank(&name(s));
        let pos = tensor("mw_pos")?;
        let cnt = tensor("mw_scnt")?.subspan(0, 256 * batches)?;
        let xg = tensor("mw_xg2")?.subspan(0, 4096 * list * batches)?;
        let yb = tensor("mw_yb2")?.subspan(0, xg.bytes())?;
        let ids_bytes = 256 * batches;
        let words = self.id_lines.subspan(
            self.p.rows * CACHE_LINE + l as u64 * batches * 512,
            ids_bytes,
        )?;
        if storage.overlaps(words) || !self.b.disjoint(words) {
            return Err("overlapping expert words".into());
        }
        let routes = storage.subspan(offset, 512 * batches)?;
        let v = |s, d: &[u32]| Tensor::dense(s, d);
        let plan_args = if trim {
            vec![
                v(tensor("rid")?, &ids)?,
                v(self.t("sp_rp_first")?, &[1])?,
                v(pos, &ids)?,
                v(words, &slots)?,
                v(cnt, &slots)?,
            ]
        } else {
            vec![
                v(tensor("rid")?, &ids)?,
                v(pos, &ids)?,
                v(words, &slots)?,
                v(cnt, &slots)?,
            ]
        };
        let mut ops = vec![
            Work::kernel(plan, plan_args, None)?,
            Work::kernel(
                gather,
                vec![v(tensor("h2")?, &dim)?, v(pos, &ids)?, v(xg, &all)?],
                None,
            )?,
        ];
        for batch in 0..batches {
            let route = routes.subspan(batch * 512, 512)?;
            let w = words.subspan(batch * 256, 256)?;
            let at = |i| route.subspan(i * 256u64, 256);
            for i in 0u64..2 {
                let (out, off) = SLICE.descriptor(storage, at(i)?)?;
                ops.push(Work::kernel(copy, vec![v(w, &[64])?, out], Some(off))?);
            }
            let slice = |s: Span| s.subspan(batch * list * 4096, list * 4096);
            let train = |k: u32, n: u32, a, b, c, i| -> Result<Work> {
                Ok(Work::Routed(
                    CompactTrain::new(
                        k,
                        n,
                        height as u32,
                        64,
                        &[(64, g2cf_mme_desc::Input::Bf16)],
                        a,
                        b,
                        256,
                        2 * k * n,
                        c,
                        at(i)?,
                    )?,
                    64,
                ))
            };
            let sub = |s: &str, n: u64| -> Result<Span> {
                Ok(tensor(&format!("mw_w{batch}_{s}"))?.subspan(0, n)?)
            };
            let gu = sub("GU", list * 2048)?;
            let act = sub("ACT", list * 1024)?;
            ops.push(train(2048, 1024, slice(xg)?, bank("EW12")?, gu, 0)?);
            ops.push(Work::kernel(
                swiglu,
                vec![
                    v(gu, &[1024, height as u32, 64])?,
                    v(cnt.subspan(batch * 256, 256)?, &[64])?,
                    v(act, &[512, height as u32, 64])?,
                ],
                None,
            )?);
            ops.push(train(512, 2048, act, bank("EW3")?, slice(yb)?, 1)?);
        }
        ops.push(Work::kernel(
            combine,
            vec![
                v(yb, &all)?,
                v(pos, &ids)?,
                v(tensor("rw")?, &ids)?,
                v(tensor("mo")?, &dim)?,
                v(tensor("mlp_sr")?, &dim)?,
            ],
            None,
        )?);
        Ok(ops)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_publisher_is_bounded_to_the_measured_prompt_pass() {
        let a = Arena::hbm(0x1001_6000_0000_0000, 8192).unwrap().backing();
        let view = |at, dim: &[u32]| Tensor::dense(a.subspan(at, 1024).unwrap(), dim).unwrap();
        let inputs = [
            view(0, &[8, 32]),
            view(1024, &[8, 32]),
            view(2048, &[256]),
            view(3072, &[256]),
        ];
        validate_group(&inputs, &[], &experts::ONE).unwrap();
        for i in 0..4 {
            let mut wrong = inputs.clone();
            wrong[i] = view(4096, &[4, 64]);
            assert!(validate_group(&wrong, &[], &experts::ONE).is_err());
        }
        assert!(validate_group(&inputs, &[0], &experts::ONE).is_err());
        assert!(validate_group(&inputs, &[], &row_grid(32)).is_err());
        for t in [0, 1, 4, 8, 15, 17, 31, 33, 63, 65, 127, 129, 255, 257, 1024] {
            assert!(programs(t).is_err());
        }
        programs(16).unwrap();
        programs(32).unwrap();
        programs(64).unwrap();
        programs(128).unwrap();
        programs(256).unwrap();
        programs(512).unwrap();
    }

    #[test]
    fn the_lists_cover_every_wide_prompt_and_reject_wrong_word_counts() {
        for (height, t, peak, lists, points) in [
            (32u32, 128u32, 280, 5u32, 6),
            (32, 256, 312, 5, 11),
            (32, 512, 376, 6, 22),
            (64, 128, 268, 5, 6),
            (64, 256, 284, 5, 11),
            (64, 512, 316, 5, 22),
        ] {
            let rows = u64::from(t);
            let pass = pass_of(t, height).unwrap();
            let most = (1u64..=256).map(|d| d + (8 * rows - d) / u64::from(height)).max().unwrap();
            assert_eq!((most, pass.slots()), (peak, peak));
            assert_eq!((pass.lists(), most.div_ceil(64)), (lists.into(), lists.into()));
            let words = 64 * lists;
            let p = programs_with_mode(pass, false).unwrap();
            assert_eq!((p[0].file, p[0].scalars), (GROUP_WIDE, &[height][..]));
            for i in [2, 4] {
                assert_eq!(p[i].space, row_grid(t));
                assert_eq!(p[i].space.grid, [t, 1, 1, 1, 1]);
                assert_eq!(p[i].space.box_size, [points, 1, 1, 1, 1]);
            }

            let a = Arena::hbm(0x1001_6000_0000_0000, 65536).unwrap().backing();
            let view =
                |at, bytes, dim: &[u32]| Tensor::dense(a.subspan(at, bytes).unwrap(), dim).unwrap();
            let mut args = [
                view(0, 32 * rows, &[8, t]),
                view(16384, 32 * rows, &[8, t]),
                view(32768, 4 * u64::from(words), &[words]),
                view(36864, 4 * u64::from(words), &[words]),
            ];
            validate_group(&args, &[height], &experts::ONE).unwrap();
            for slots in [256u32, 280, 312, 319, 321, 448, 512] {
                args[2] = view(32768, 4 * u64::from(slots), &[slots]);
                assert!(validate_group(&args, &[height], &experts::ONE).is_err(), "{slots}");
            }
            args[2] = view(32768, 4 * u64::from(words), &[words]);
            for scalars in [&[][..], &[0], &[8], &[48], &[128], &[height, 0]] {
                assert!(validate_group(&args, scalars, &experts::ONE).is_err(), "{scalars:?}");
            }
            assert!(validate_group(&args, &[height], &row_grid(t)).is_err());
        }
    }

    #[test]
    fn slot_planes_and_pools_have_the_height_of_their_pass() {
        let a = Arena::hbm(0x1001_6000_0000_0000, 512 << 20).unwrap().backing();
        let view =
            |at, bytes, dim: &[u32]| Tensor::dense(a.subspan(at, bytes).unwrap(), dim).unwrap();
        for (t, height) in [(64u32, 8u32), (128, 32), (256, 32), (128, 64), (256, 64)] {
            let pass = pass_of(t, height).unwrap();
            let [_, _, gather, swiglu, combine] = programs_with_mode(pass, false).unwrap();
            let lists = |h: u32| {
                let bytes = |w: u64| 2 * w * u64::from(h) * 64;
                [
                    view(0, bytes(1024), &[1024, h, 64]),
                    view(8 << 20, 256, &[64]),
                    view(16 << 20, bytes(512), &[512, h, 64]),
                ]
            };
            assert_eq!((swiglu.space.grid[0], swiglu.space.box_size[0]), (64, if height > 8 { 3 } else { 4 }));
            (swiglu.spec.validate)(&lists(height), &[], &swiglu.space).unwrap();
            for wrong in [1, 7, 16, 33, 128] {
                assert!((swiglu.spec.validate)(&lists(wrong), &[], &swiglu.space).is_err(), "{wrong}");
            }
            assert!((swiglu.spec.validate)(&lists(height), &[], &experts::ONE).is_err());

            let rows = u64::from(t);
            let line = |at| view(at, 4096 * rows, &[2048, t]);
            let (pos, rw) = (view(4 << 20, 32 * rows, &[8, t]), view(5 << 20, 32 * rows, &[8, t]));
            for (h, fits) in [(height, true), (if t > 64 { 8 } else { 32 }, false), (16, false)] {
                let pool = view(32 << 20, 4096 * 320 * u64::from(h), &[2048, 320 * h]);
                let g = (gather.spec.validate)(&[line(0), pos, pool], gather.scalars, &gather.space);
                let args = [pool, pos, rw, line(0), line(2 << 20)];
                let c = (combine.spec.validate)(&args, combine.scalars, &combine.space);
                assert_eq!((g.is_ok(), c.is_ok()), (fits, fits), "T{t} height {h}");
            }
        }
    }


    /// Reference host model matching `kernels/tpc/direct_rows_group_gaudi2.c`
    /// (`-DDIRECT_GROUP_WIDE`) output for output, for adversarial
    /// skew, boundary, and fail-closed testing.
    struct GroupSim {
        pos: Vec<i32>,
        words: Vec<u32>,
        scnt: Vec<i32>,
    }

    fn simulate_group<const T: usize, const C: usize>(ids: &[i32]) -> GroupSim {
        let slots = pass::<T, C>().lists() as usize * 64;
        assert_eq!(ids.len(), 8 * T);
        let bad = ids.iter().any(|&id| !(0..256).contains(&id));
        let mut open = [-1i32; 256];
        let mut word = vec![0u32; slots];
        let mut pos = vec![-1i32; 8 * T];
        let mut used = 0usize;
        for t in 0..T {
            for k in 0..8 {
                let idx = k + 8 * t;
                if !bad {
                    let id = ids[idx] as usize;
                    let mut s = open[id];
                    if s < 0 || (word[s as usize] >> 16) as usize == C {
                        assert!(used < slots, "slot overflow at used={used}");
                        s = used as i32;
                        used += 1;
                        open[id] = s;
                        word[s as usize] = id as u32;
                    }
                    let su = s as usize;
                    pos[idx] = s * C as i32 + (word[su] >> 16) as i32;
                    word[su] += 1 << 16;
                }
            }
        }
        let mut words = vec![0u32; slots];
        let mut scnt = vec![0i32; slots];
        for s in 0..slots {
            let mut w = word[s];
            if bad && s == 0 {
                w = 0x0001_ffff;
            }
            scnt[s] = (word[s] >> 16) as i32;
            words[s] = w;
        }
        GroupSim { pos, words, scnt }
    }

    fn pass<const T: usize, const C: usize>() -> Pass {
        pass_of(T as u32, C as u32).unwrap()
    }

    fn verify_valid_group<const T: usize, const C: usize>(ids: &[i32], sim: &GroupSim) -> usize {
        let slots = pass::<T, C>().lists() as usize * 64;
        let peak = pass::<T, C>().slots() as usize;
        let run = wide_run::<C>();
        let mut owned = vec![false; slots * C];
        let mut filled = vec![0i32; slots];
        for (i, (&id, &p)) in ids.iter().zip(&sim.pos).enumerate() {
            let pu = usize::try_from(p).expect("valid position");
            assert!(pu < owned.len());
            let (slot, row) = (pu / C, (pu % C) as i32);
            assert!(!owned[pu], "duplicate position {pu} at assignment {i}");
            assert_eq!(row, filled[slot], "non-sequential fill in slot {slot}");
            assert_eq!(
                sim.words[slot],
                ((sim.scnt[slot] as u32) << 16) | id as u32,
                "word mismatch at slot {slot}"
            );
            owned[pu] = true;
            filled[slot] += 1;
        }
        assert_eq!(filled, sim.scnt);
        let used = filled.iter().take_while(|&&c| c > 0).count();
        assert!(used <= peak, "exceeded mathematical {peak}-slot peak: {used}");
        assert!(filled[used..].iter().all(|&c| c == 0));
        assert!(sim.words[used..].iter().all(|&w| w == 0));
        assert_eq!(filled.iter().sum::<i32>(), (8 * T) as i32);
        let mut patched = 0usize;
        let mut nulled = 0usize;
        for &w in &sim.words {
            match rows::dispatch(&run, w) {
                rows::Dispatch::Patch { expert, rows } => {
                    assert!((0..256).contains(&expert));
                    assert!((1..=C).contains(&(rows as usize)));
                    patched += 1;
                }
                rows::Dispatch::Null => nulled += 1,
                rows::Dispatch::Fault(c) => panic!("unexpected fault {c:#x} on valid word {w:#x}"),
            }
        }
        assert_eq!(patched, used);
        assert_eq!(patched + nulled, slots);
        used
    }

    fn wide_run<const C: usize>() -> g2cf_proto::mme_indirect::G2cfMmeCompactRun {
        g2cf_proto::mme_indirect::G2cfMmeCompactRun {
            b: [0x1001_6000_0000_0000; 2],
            end: 64,
            count: 256,
            stride_bytes: 2 * 2048 * 1024,
            k: 2048,
            n: 1024,
            max_rows: C as u32,
            flags: 0,
            fp8_bias: 0,
            reserved: [0; 4],
        }
    }

    fn wide_group_handles_skew_peaks_and_boundaries<const T: usize, const C: usize>() {
        let n = 8 * T;
        let used = |ids: &[i32]| {
            assert_eq!(ids.len(), n);
            let sim = simulate_group::<T, C>(ids);
            (verify_valid_group::<T, C>(ids, &sim), sim)
        };
        // Worst case: 255 experts once, the last expert takes every other assignment.
        let mut ids: Vec<i32> = (0..255).collect();
        ids.resize(n, 255);
        let peak = 255 + (n - 255).div_ceil(C);
        assert_eq!(peak as u64, pass::<T, C>().slots());
        let (slots, sim) = used(&ids);
        assert_eq!(slots, peak);
        assert!(sim.words[256..peak].iter().all(|&w| w != 0));
        // One expert takes everything.
        for hot in [0, 255] {
            let (slots, sim) = used(&vec![hot; n]);
            assert_eq!(slots, n / C);
            assert!(sim.scnt[..slots].iter().all(|&c| c == C as i32));
        }
        // Exactly four full lists, then the first slot of the fifth when one expert gets a row more than a slot holds.
        let mut ids: Vec<i32> = (0..n).map(|i| ((i * 73 + 19) % 256) as i32).collect();
        assert_eq!(used(&ids).0, 256);
        let mut spare = C + 1 - ids.iter().filter(|&&e| e == 0).count();
        let mut kept = [false; 256];
        for e in &mut ids {
            let first = !std::mem::replace(&mut kept[*e as usize], true);
            if *e != 0 && !first && spare > 0 {
                *e = 0;
                spare -= 1;
            }
        }
        let (slots, sim) = used(&ids);
        assert_eq!((slots, spare), (257, 0));
        assert!(sim.words[256] != 0 && sim.scnt.contains(&(C as i32)));
        // Any ID outside the bank publishes nothing but one refused word.
        for bad in [-1i32, 256, i32::MIN, i32::MAX] {
            for at in [0, n / 2 - 1, n - 1] {
                let mut ids = vec![7i32; n];
                ids[at] = bad;
                let sim = simulate_group::<T, C>(&ids);
                assert!(sim.pos.iter().all(|&p| p == -1));
                assert!(sim.scnt.iter().all(|&c| c == 0));
                assert_eq!(sim.words[0], rows::REFUSED);
                let run = wide_run::<C>();
                assert!(matches!(rows::dispatch(&run, sim.words[0]), rows::Dispatch::Fault(_)));
                assert!(sim.words[1..].iter().all(|&w| w == 0
                    && matches!(rows::dispatch(&run, w), rows::Dispatch::Null)));
            }
        }
    }

    #[test]
    fn wide_groups_handle_adversarial_skew_peaks_boundaries_and_bad_ids() {
        wide_group_handles_skew_peaks_and_boundaries::<128, 32>();
        wide_group_handles_skew_peaks_and_boundaries::<128, 64>();
        wide_group_handles_skew_peaks_and_boundaries::<256, 32>();
        wide_group_handles_skew_peaks_and_boundaries::<256, 64>();
        wide_group_handles_skew_peaks_and_boundaries::<512, 32>();
        wide_group_handles_skew_peaks_and_boundaries::<512, 64>();
    }

    #[test]
    fn two_lists_cover_sixteen_rows_and_preserve_counter_bounds() {
        // 16 rows x 8 routes = 128 assignments across D <= 128 experts need at most
        // D + (128 - D) / 8 <= 128 slots = 2 x 64-slot lists, and at least ceil(128 / 8) = 16 slots
        // (32 patched descriptors across W12 + W3, matching route_batches(16) * 2 * 8).
        let most = (8u64..=128).map(|d| d + (128 - d) / 8).max().unwrap();
        assert_eq!(most, 128);
        assert_eq!(route_batches(16), most.div_ceil(64));
        assert_eq!(route_batches(16), 2);
        let w8 = rows::Rows::new(8).unwrap();
        let min_patched = 2 * (8 * 16u64).div_ceil(8);
        let max_patched = route_batches(16) * u64::from(w8.words());
        assert!(rows::counters(w8, 2, min_patched, max_patched - min_patched));
        assert!(!rows::counters(w8, 2, min_patched - 2, max_patched - min_patched + 2));
        assert!(rows::counters(w8, 2, max_patched, 0));

        let a = Arena::hbm(0x1001_6000_0000_0000, 16 << 20).unwrap().backing();
        let view =
            |at, bytes, dim: &[u32]| Tensor::dense(a.subspan(at, bytes).unwrap(), dim).unwrap();
        let mut args = [
            view(0, 512, &[8, 16]),
            view(512, 512, &[8, 16]),
            view(1024, 512, &[128]),
            view(1536, 512, &[128]),
        ];
        validate_group(&args, &[], &experts::ONE).unwrap();
        for slots in [64u32, 127, 129, 256, 320] {
            args[2] = view(1024, 4 * u64::from(slots), &[slots]);
            assert!(validate_group(&args, &[], &experts::ONE).is_err());
        }
        let [_, _, gather, swiglu, combine] = programs(16).unwrap();
        assert_eq!(gather.space, abi::grid([16, 1], 1));
        assert_eq!(combine.space, abi::grid([16, 1], 1));
        assert_eq!(swiglu.space, abi::grid([64, 1], 4));
        let row = view(4096, 2 * 2048 * 16, &[2048, 16]);
        let pos = view(131072, 512, &[8, 16]);
        let rw = view(131584, 512, &[8, 16]);
        let pool = view(2 << 20, 2 * 2048 * 1024, &[2048, 1024]);
        let out = view(8 << 20, 2 * 2048 * 16, &[2048, 16]);
        (gather.spec.validate)(&[row, pos, pool], gather.scalars, &gather.space).unwrap();
        (combine.spec.validate)(&[pool, pos, rw, row, out], combine.scalars, &combine.space)
            .unwrap();
        let wrong_pool = view(2 << 20, 2 * 2048 * 2048, &[2048, 2048]);
        assert!((gather.spec.validate)(&[row, pos, wrong_pool], gather.scalars, &gather.space).is_err());
        assert!((combine.spec.validate)(&[wrong_pool, pos, rw, row, out], combine.scalars, &combine.space).is_err());
    }

    #[test]
    fn five_lists_cover_the_worst_case_and_reject_the_wrong_word_count() {
        let most = (1u64..=256).map(|d| d + (512 - d) / 8).max().unwrap();
        assert_eq!(most, 288);
        assert_eq!(route_batches(64), most.div_ceil(64));
        let a = Arena::hbm(0x1001_6000_0000_0000, 8192).unwrap().backing();
        let view =
            |at, bytes, dim: &[u32]| Tensor::dense(a.subspan(at, bytes).unwrap(), dim).unwrap();
        let mut args = [
            view(0, 2048, &[8, 64]),
            view(2048, 2048, &[8, 64]),
            view(4096, 1280, &[320]),
            view(6144, 1280, &[320]),
        ];
        validate_group(&args, &[], &experts::ONE).unwrap();
        for slots in [256u32, 288, 319, 321, 512] {
            args[2] = view(4096, 4 * u64::from(slots), &[slots]);
            assert!(validate_group(&args, &[], &experts::ONE).is_err());
        }
    }

    #[test]
    fn both_trains_observe_the_same_words_without_overwriting_the_prefix() {
        let arena = Arena::hbm(0x1001_6000_0000_0000, 8192).unwrap().backing();
        let table = arena.subspan(0, 4096).unwrap();
        let data = arena.subspan(4096, 1024).unwrap();
        for shift in 0..32u64 {
            let mut cursor = 4 * shift;
            for i in 0..4 {
                let src = Tensor::dense(data.subspan(256 * i, 256).unwrap(), &[64]).unwrap();
                for _ in 0..2 {
                    let requested = table.subspan(cursor, 256).unwrap();
                    let (dst, offset) = SLICE.descriptor(table, requested).unwrap();
                    assert_eq!(u64::from(offset), shift);
                    assert_eq!(dst.buffer.address() + 4 * shift, requested.address());
                    assert_eq!(dst.buffer.bytes(), 4 * shift + 256);
                    let args = [src.clone(), dst];
                    validate_copy(&args, &[offset], &experts::ONE).unwrap();
                    assert!(validate_copy(&args, &[offset + 1], &experts::ONE).is_err());
                    assert!(validate_copy(&args, &[32], &experts::ONE).is_err());
                    cursor += 256;
                }
            }
            assert_eq!(cursor, 4 * shift + 2048);
        }
        assert!(SLICE
            .descriptor(table, arena.subspan(4092, 256).unwrap())
            .is_err());
    }

    /// Reference host model matching `kernels/tpc/direct_rows_group_gaudi2.c`
    /// built with `-DDIRECT_GROUP_TRIM` (T=64, S=320, packed `sp_rp_first`).
    fn simulate_group_trim(ids: &[i32], cur0: i32) -> (GroupSim, usize) {
        const T: usize = 64;
        const S: usize = 320;
        assert_eq!(ids.len(), 8 * T);
        let raw_commit = if cur0 >= 0 {
            (((cur0 as u32) >> 24) & 0x7F) as usize
        } else {
            0
        };
        let active_t = if raw_commit > 0 && raw_commit <= T {
            raw_commit
        } else {
            T
        };
        let bad = ids[..8 * active_t].iter().any(|&id| !(0..256).contains(&id));
        let mut open = [-1i32; 256];
        let mut word = [0u32; S];
        let mut pos = vec![-1i32; 8 * T];
        let mut used = 0usize;
        for t in 0..T {
            for k in 0..8 {
                let idx = k + 8 * t;
                if !bad && t < active_t {
                    let id = ids[idx] as usize;
                    let mut s = open[id];
                    if s < 0 || (word[s as usize] >> 16) == 8 {
                        assert!(used < S, "slot overflow at used={used}");
                        s = used as i32;
                        used += 1;
                        open[id] = s;
                        word[s as usize] = id as u32;
                    }
                    let su = s as usize;
                    pos[idx] = s * 8 + (word[su] >> 16) as i32;
                    word[su] += 1 << 16;
                }
            }
        }
        let mut words = vec![0u32; S];
        let mut scnt = vec![0i32; S];
        for s in 0..S {
            let mut w = word[s];
            if bad && s == 0 {
                w = 0x0001_ffff;
            }
            scnt[s] = (word[s] >> 16) as i32;
            words[s] = w;
        }
        (GroupSim { pos, words, scnt }, active_t)
    }

    #[test]
    fn t64_route_trim_guard_is_strict_and_contract_validates_exact_shapes() {
        for rows in [1u64, 2, 4, 8, 16, 32, 64, 128, 256] {
            for commit in [false, true] {
                for batched in [false, true] {
                    for prompt_only in [false, true] {
                        let expected = commit && rows == 64 && !batched && !prompt_only;
                        assert_eq!(
                            t64_route_trim(rows, commit, batched, prompt_only),
                            expected
                        );
                    }
                }
            }
        }

        // Only T=64 accepts trimmed mode.
        for t in [16u32, 32, 128, 256] {
            assert!(programs_with_mode(step_experts(t.into(), SlotShape::of_rows(t.into())), true).is_err());
        }
        let [plan, copy, gather, swiglu, comb] = programs_with_mode(step_experts(64, SlotShape::SMALL), true).unwrap();
        assert_eq!(plan.file, GROUP_TRIM);
        assert_eq!(copy.file, COPY);
        assert_eq!(gather.file, "moe_mgather_gaudi2.o");
        assert_eq!(swiglu.file, "moe_wave_swiglu_gaudi2.o");
        assert_eq!(comb.file, COMB_PAD);
        assert_eq!(
            plan.spec.operands,
            &[Input(I32), Input(I32), Output(I32), Output(U32), Output(I32)]
        );
        assert_eq!(comb.space, row_grid(64));

        let a = Arena::hbm(0x1001_6000_0000_0000, 32 << 20).unwrap().backing();
        let view =
            |at, bytes, dim: &[u32]| Tensor::dense(a.subspan(at, bytes).unwrap(), dim).unwrap();
        let good = [
            view(0, 2048, &[8, 64]),
            view(2048, 4, &[1]),
            view(4096, 2048, &[8, 64]),
            view(8192, 1280, &[320]),
            view(12288, 1280, &[320]),
        ];
        validate_group_trim(&good, &[], &experts::ONE).unwrap();
        assert!(validate_group_trim(&good[..4], &[], &experts::ONE).is_err());
        assert!(validate_group_trim(&good, &[0], &experts::ONE).is_err());
        assert!(validate_group_trim(&good, &[], &row_grid(64)).is_err());
        // Reject wrong cur0 extent, wrong T=32, wrong slots=256.
        let mut bad_cur0 = good.clone();
        bad_cur0[1] = view(2048, 8, &[2]);
        assert!(validate_group_trim(&bad_cur0, &[], &experts::ONE).is_err());
        let mut bad_t = good.clone();
        bad_t[0] = view(0, 1024, &[8, 32]);
        assert!(validate_group_trim(&bad_t, &[], &experts::ONE).is_err());
        let mut bad_slots = good.clone();
        bad_slots[3] = view(8192, 1024, &[256]);
        assert!(validate_group_trim(&bad_slots, &[], &experts::ONE).is_err());

        // Combine pad validator accepts T=64 exact views and rejects T=32.
        let yb = view(1 << 20, 2 * 2048 * 2560, &[2048, 2560]);
        let pos = view(16 << 20, 2048, &[8, 64]);
        let rw = view((16 << 20) + 4096, 2048, &[8, 64]);
        let add = view(17 << 20, 2 * 2048 * 64, &[2048, 64]);
        let out = view(18 << 20, 2 * 2048 * 64, &[2048, 64]);
        validate_comb_pad(&[yb.clone(), pos.clone(), rw.clone(), add.clone(), out.clone()], &[8], &row_grid(64))
            .unwrap();
        assert!(validate_comb_pad(&[yb, pos, rw, add, out], &[8], &row_grid(32)).is_err());
    }

    #[test]
    fn t64_group_trim_preserves_valid_rows_zeros_stale_nan_tail_and_cuts_slots() {
        use g2cf_proto::mme_indirect::G2cfMmeCompactRun;
        let run = G2cfMmeCompactRun {
            b: [0x1001_6000_0000_0000; 2],
            end: 64,
            count: 256,
            stride_bytes: 2 * 2048 * 1024,
            k: 2048,
            n: 1024,
            max_rows: 8,
            flags: 0,
            fp8_bias: 0,
            reserved: [0; 4],
        };
        // Deterministic skewed 64x8 routing table (8 distinct experts per row).
        let mut ids = vec![0i32; 8 * 64];
        for t in 0..64usize {
            let mut row = [0i32; 8];
            for k in 0..8usize {
                // Mix hot experts (0..15) and long-tail experts (16..255), distinct per row.
                let mut e = if k < 2 {
                    ((t * 3 + k * 7) % 16) as i32
                } else {
                    (16 + ((t * 17 + k * 31 + t / 4) % 240)) as i32
                };
                while row[..k].contains(&e) {
                    e = (e + 1) % 256;
                }
                row[k] = e;
            }
            row.sort_unstable();
            ids[8 * t..8 * t + 8].copy_from_slice(&row);
        }
        let full = simulate_group::<64, 8>(&ids);
        let full_used = full.scnt.iter().filter(|&&c| c > 0).count();

        // Synthetic per-row finite activations, router weights, shared expert add, and per-expert multiplier.
        let x: Vec<f32> = (0..64).map(|t| 0.25 + (t as f32) * 0.03125).collect();
        let rw: Vec<f32> = (0..512).map(|i| 0.125 + ((i % 7) as f32) * 0.015625).collect();
        let add: Vec<f32> = (0..64).map(|t| -0.5 + (t as f32) * 0.0625).collect();
        let expert_scale = |e: u16| 1.0f32 + (e as f32) * 0.01;
        let f32_to_bf16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let round = 0x7FFFu32 + ((bits >> 16) & 1);
            ((bits.wrapping_add(round)) >> 16) as u16
        };

        let run_full_moe = |sim: &GroupSim, pad_zero: bool, initial_out: u16| -> Vec<u16> {
            // Model gather -> compact W12+SwiGLU+W3 -> combine on one scalar channel in BF16 bits.
            let mut xg = vec![0x7FC0u16; 320 * 8]; // poisoned scratch NaN
            let mut yb = vec![0x7FC0u16; 320 * 8]; // poisoned scratch NaN
            // moe_mgather_gaudi2.c: skip rows with pos[0, t] < 0.
            for t in 0..64 {
                if sim.pos[8 * t] < 0 {
                    continue;
                }
                for k in 0..8 {
                    let p = usize::try_from(sim.pos[8 * t + k]).unwrap();
                    xg[p] = f32_to_bf16(x[t]);
                }
            }
            // Compact MME W12 + SwiGLU + W3: only active slots (1..=8 rows) run.
            for (s, &w) in sim.words.iter().enumerate() {
                match rows::dispatch(&run, w) {
                    rows::Dispatch::Patch { expert, rows: m } => {
                        assert_eq!(sim.scnt[s], i32::from(m));
                        for r in 0..usize::from(m) {
                            let p = s * 8 + r;
                            let xv = crate::fp8::bf16_to_f32(xg[p]);
                            assert!(xv.is_finite(), "gather left non-finite input at slot {s} row {r}");
                            yb[p] = f32_to_bf16(xv * expert_scale(expert));
                        }
                    }
                    rows::Dispatch::Null => assert_eq!(sim.scnt[s], 0),
                    rows::Dispatch::Fault(c) => panic!("unexpected fault {c:#x}"),
                }
            }
            // Combine: moe_mcomb_gaudi2.o (`pad_zero=false`) vs direct_mcomb_pad_gaudi2.o (`pad_zero=true`).
            let mut out = vec![initial_out; 64];
            for t in 0..64 {
                if sim.pos[8 * t] < 0 {
                    if pad_zero {
                        out[t] = 0u16; // exact BF16 +0.0
                    }
                    continue;
                }
                let mut acc = add[t];
                for k in 0..8 {
                    let p = usize::try_from(sim.pos[8 * t + k]).unwrap();
                    let yv = crate::fp8::bf16_to_f32(yb[p]);
                    assert!(yv.is_finite(), "combine read non-finite yb at pos {p}");
                    let wk = rw[8 * t + k];
                    let prod = if wk == 0.0 { 0.0 } else { wk * yv };
                    acc += prod;
                }
                out[t] = f32_to_bf16(acc);
            }
            out
        };

        let ref_out = run_full_moe(&full, false, 0xFFFF);

        // Verify warm target band 44..=54 plus edges 1, 8, 32, 41, 63, 64.
        for active_t in [1usize, 8, 32, 41, 44, 45, 48, 50, 52, 54, 63, 64] {
            let cur0 = replay::encode_rp_control(0, active_t, 64, true).unwrap();
            let (sim, got_t) = simulate_group_trim(&ids, cur0);
            assert_eq!(got_t, active_t);
            // Active prefix positions are bit-identical to the full 64-row grouping.
            assert_eq!(sim.pos[..8 * active_t], full.pos[..8 * active_t]);
            // Padded tail positions are all -1.
            assert!(sim.pos[8 * active_t..].iter().all(|&p| p == -1));
            // Active slots strictly shrink for 44..=54 vs 64.
            let used = sim.scnt.iter().filter(|&&c| c > 0).count();
            if (44..=54).contains(&active_t) {
                assert!(used < full_used, "expected fewer slots at T={active_t}: {used} vs {full_used}");
            }
            // Counter validation for a 20-layer T64 half-section.
            let patched = 20 * 2 * used as u64;
            let skipped = 20 * 5 * 128 - patched;
            assert!(rows::trimmed_t64_counters(20, active_t, patched, skipped));
            assert!(!rows::trimmed_t64_counters(20, active_t, patched + 1, skipped - 1));

            // Stale scratch pre-filled with 0xFFFF (BF16 NaN, e.g. reused i32 -1 from mw_pos):
            // `direct_mcomb_pad` guarantees bit-identical valid rows AND finite +0.0 tail rows.
            let pad_out = run_full_moe(&sim, true, 0xFFFF);
            assert_eq!(pad_out[..active_t], ref_out[..active_t]);
            assert!(pad_out[active_t..].iter().all(|&b| b == 0));
            assert!(pad_out.iter().all(|&b| crate::fp8::bf16_to_f32(b).is_finite()));

            // Unmodified `moe_mcomb` (`pad_zero=false`) leaves stale NaN in padded rows for active_t < 64.
            if active_t < 64 {
                let raw_out = run_full_moe(&sim, false, 0xFFFF);
                assert_eq!(raw_out[..active_t], ref_out[..active_t]);
                assert!(raw_out[active_t..].iter().all(|&b| crate::fp8::bf16_to_f32(b).is_nan()));
            }
        }

        // Fail-safe fallback when cur0 has commit=0, negative, or commit>64 -> routes all 64 rows.
        for raw_cur0 in [
            0i32,
            128,
            -1,
            i32::MIN,
            ((65u32 << 24) | 64) as i32,
            ((127u32 << 24) | 9) as i32,
        ] {
            let (sim, got_t) = simulate_group_trim(&ids, raw_cur0);
            assert_eq!(got_t, 64);
            assert_eq!(sim.pos, full.pos);
            assert_eq!(sim.words, full.words);
            assert_eq!(sim.scnt, full.scnt);
        }

        // Invalid expert ID inside valid prefix fails closed with REFUSED; invalid ID in skipped tail is ignored.
        let cur48 = replay::encode_rp_control(0, 48, 64, true).unwrap();
        let mut bad_valid = ids.clone();
        bad_valid[8 * 47 + 3] = 256;
        let (sim_bad, _) = simulate_group_trim(&bad_valid, cur48);
        assert!(sim_bad.pos.iter().all(|&p| p == -1));
        assert!(sim_bad.scnt.iter().all(|&c| c == 0));
        assert_eq!(sim_bad.words[0], rows::REFUSED);
        assert!(sim_bad.words[1..].iter().all(|&w| w == 0));

        let mut bad_tail = ids.clone();
        bad_tail[8 * 48] = -1;
        let (sim_tail, _) = simulate_group_trim(&bad_tail, cur48);
        let (sim_clean, _) = simulate_group_trim(&ids, cur48);
        assert_eq!(sim_tail.pos, sim_clean.pos);
        assert_eq!(sim_tail.words, sim_clean.words);
        assert_eq!(sim_tail.scnt, sim_clean.scnt);
    }

    #[test]
    fn trimmed_t64_counter_bounds_cover_extremes_and_reject_violations() {
        for active in 1..=64usize {
            let routed = 20 * 5 * 128u64;
            let min_slots = (active as u64).max(8);
            let assigns = 8 * active as u64;
            let d_max = assigns.min(256);
            let max_slots = d_max + (assigns - d_max) / 8;
            let min_p = 20 * 2 * min_slots;
            let max_p = 20 * 2 * max_slots;
            assert!(rows::trimmed_t64_counters(20, active, min_p, routed - min_p));
            assert!(rows::trimmed_t64_counters(20, active, max_p, routed - max_p));
            assert!(!rows::trimmed_t64_counters(20, active, min_p - 2, routed - (min_p - 2)));
            assert!(!rows::trimmed_t64_counters(20, active, max_p + 2, routed - (max_p + 2)));
            assert!(!rows::trimmed_t64_counters(20, active, min_p, routed - min_p + 2));
        }
        assert!(!rows::trimmed_t64_counters(0, 48, 0, 0));
        assert!(!rows::trimmed_t64_counters(20, 0, 0, 20 * 5 * 128));
        assert!(!rows::trimmed_t64_counters(20, 65, 20 * 128, 20 * 5 * 128 - 20 * 128));
    }
}
