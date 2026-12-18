//! Pack the full prompt pass into expert slots before splitting the physical
//! descriptor lists. Slot counts and assignment order are shared by both products.
use super::*;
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
pub(super) const COPY: &str = "direct_rows_copy_gaudi2.o";
pub(super) const SLICE: U32Slice = U32Slice {
    output: 1,
    offset_scalar: 0,
    words: 64,
};
fn width(t: u32) -> std::result::Result<(), PacketError> {
    if !matches!(t, 32 | 64) {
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
    if !s.is_empty() || *g != experts::ONE {
        return Err(PacketError::Job);
    }
    rows::dense(id, &[8, t], 4)?;
    rows::dense(pos, &[8, t], 4)?;
    let slots = route_batches(u64::from(t)) as u32 * 64;
    rows::dense(words, &[slots], 4)?;
    rows::dense(count, &[slots], 4)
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
fn row_grid(t: u32) -> IndexSpace {
    abi::grid([t, 1], t.div_ceil(16))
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
    let pooled = route_batches(u64::from(t)) as u32 * 64 * 8;
    let pool = |v: &Tensor| rows::dense(v, &[2048, pooled], 2);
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
fn programs(t: u32) -> Result<[Program; 5]> {
    width(t)?;
    let w = rows::Rows::new(8)?;
    let [mut gather, swiglu, mut reduce] = rows::programs(w)?;
    gather.space = row_grid(t);
    reduce.space = gather.space;
    gather.spec.validate = |a, s, g| check(a, s, g, false);
    reduce.spec.validate = |a, s, g| check(a, s, g, true);
    Ok([
        Program {file:GROUP,scalars:&[],space:experts::ONE,
            spec:KernelSpec{text_sha384:abi::pin("0a7eb4b5788b4bb6a2a093107782b8c2034672c80ecef505cfd20defa7c0b1ef01f64ce26fbadf8e16b65a80383516bd"),
              operands:&[Input(I32),Output(I32),Output(U32),Output(I32)],scalar_words:0,validate:validate_group}},
        Program {file:COPY,scalars:&[0],space:experts::ONE,
            spec:KernelSpec{text_sha384:abi::pin("940f85da1049a7e8f8096450054a1d0e43a83e2b8322ac49fab8d89dc7b28ee73d352e60f1bde343b0f217ed9c6175c8"),
              operands:&[Input(U32),Output(U32)],scalar_words:1,validate:validate_copy}},
        gather,swiglu,reduce
    ])
}

impl Bound<'_> {
    // TODO(rusty-bends-overhaul): each assignment owns one row of the group.
    // W12 and W3 see the same 64 words and use exactly the same position indices.
    pub(super) fn grouped(&self, l: usize, storage: Span, offset: u64) -> Result<Vec<Work>> {
        if l >= LAYERS {
            return Err("bad expert layer".into());
        }
        let t = u32::try_from(self.p.rows)?;
        let [plan, copy, gather, swiglu, combine] = programs(t)?;
        let batches = route_batches(self.p.rows);
        let dim = [2048, t];
        let ids = [8, t];
        let slots = [64 * batches as u32];
        let all = [2048, 8 * slots[0]];
        let name = |s: &str| format!("L{l}_{s}");
        let tensor = |s: &str| self.t(&name(s));
        let bank = |s: &str| self.b.bank(&name(s));
        let pos = tensor("mw_pos")?;
        let cnt = tensor("mw_scnt")?.subspan(0, 256 * batches)?;
        let xg = tensor("mw_xg2")?.subspan(0, 4096 * 512 * batches)?;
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
        let mut ops = vec![
            Work::kernel(
                plan,
                vec![
                    v(tensor("rid")?, &ids)?,
                    v(pos, &ids)?,
                    v(words, &slots)?,
                    v(cnt, &slots)?,
                ],
                None,
            )?,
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
            let slice = |s: Span| s.subspan(batch * 512 * 4096, 512 * 4096);
            let train = |k: u32, n: u32, a, b, c, i| -> Result<Work> {
                Ok(Work::Routed(
                    CompactTrain::new(
                        k,
                        n,
                        8,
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
            let gu = sub("GU", 512 * 2048)?;
            let act = sub("ACT", 512 * 1024)?;
            ops.push(train(2048, 1024, slice(xg)?, bank("EW12")?, gu, 0)?);
            ops.push(Work::kernel(
                swiglu,
                vec![
                    v(gu, &[1024, 8, 64])?,
                    v(cnt.subspan(batch * 256, 256)?, &[64])?,
                    v(act, &[512, 8, 64])?,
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
        for t in [0, 1, 4, 8, 16, 31, 33, 63, 65] {
            assert!(programs(t).is_err());
        }
        programs(32).unwrap();
        programs(64).unwrap();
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
}
