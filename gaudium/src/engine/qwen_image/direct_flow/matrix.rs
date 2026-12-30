//! The attention of the flow transformer by the matrix engines.
//!
//! The generated rows attend to every real key. Conditioning has a
//! different mask and keeps its per-row visibility ends.
use super::*;
use crate::engine::{
    direct_graph::{self, rows_of, Bind, Graph, Take},
    direct_vit::head::{Tiles, LOOP_LIMIT, MAX_KEYS, MAX_KEYS_WIDE},
};

pub(super) const SRAM: u64 = 36 << 20;
pub(super) const SPLIT: usize = 7;
const JOIN: usize = 8;
const SOFTMAX: usize = 9;
const WIDE: usize = 10;

// TODO(rusty-bends-overhaul): every padded key has one destination in each head, and every query has exactly one real source.
pub(super) const PACK: TableKernel = TableKernel {
    file: "image_split_gaudi2.o",
    pin: pin("f840550c452850e37fde4bf4c074d502eef02bb12955b82b13069709985ffe8390a35859aa7ccb25387bd7737e126d5f"),
    operands: &[Input(F32), Input(F32), Input(F32), Output(Bf16), Output(Bf16), Output(Bf16)],
    scalars: 0,
    validate: |t, _, sp| {
        let q = rows(t, MAX_KEYS_WIDE as usize)?;
        let k = rows(t.get(1..).ok_or(PacketError::Job)?, MAX_KEYS_WIDE as usize)?;
        if q > k {return Err(PacketError::Job);}
        let padded = k.next_multiple_of(H);
        exact(t, &[(F32,&[W,q]),(F32,&[W,k]),(F32,&[W,k]),(Bf16,&[H,q*HEADS]),(Bf16,&[H,padded*HEADS]),(Bf16,&[H,padded*HEADS])],3,[padded*HEADS,1],sp)
    }
};

// TODO(rusty-bends-overhaul): the join is a bijection between head and token order, with no rounding.
pub(super) const MERGE: TableKernel = TableKernel {
    file: "image_join_gaudi2.o",
    pin: pin("87b008b8522fbcc03433229d48a5ee5b61bc95e06cdab6460e8dd4e621715b048e464de50f7c7ca6456a9fcdaceb2500"),
    operands: &[Input(F32), Output(F32)],
    scalars: 0,
    validate: |t, _, sp| {
        let q = rows(t.get(1..).ok_or(PacketError::Job)?, MAX_KEYS_WIDE as usize)?;
        exact(t, &[(F32,&[H,q*HEADS]),(F32,&[W,q])],1,[q*HEADS,1],sp)
    }
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Plan {
    queries: u32,
    valid: u32,
    padded: u32,
    block: u32,
}

// TODO(rusty-bends-overhaul): all three score and probability slots fit the selected memory and each rewrite covers the entire slot.
impl Plan {
    pub(super) fn new(q: usize, valid: usize) -> Option<Self> {
        if q == 0 || !q.is_multiple_of(H as usize) || valid <= q || valid > MAX_KEYS_WIDE as usize {
            return None;
        }
        let padded = (valid as u32).next_multiple_of(H);
        // Above the row-loop limit panel outputs and long split reductions
        // require HBM. Use the inactive tail of the existing query buffer.
        let (unit, limit) = if padded <= LOOP_LIMIT {
            (H, (SRAM / (u64::from(padded) * 18)) as u32)
        } else {
            (256, 1024)
        };
        let q = q as u32;
        if !q.is_multiple_of(unit) {
            return None;
        }
        let block = (1..=limit.min(q).min(1024) / unit)
            .rev()
            .map(|i| i * unit)
            .find(|&i| q.is_multiple_of(i))?;
        Some(Self {
            queries: q,
            valid: valid as u32,
            padded,
            block,
        })
    }

    fn slots(self, sram: Span, q: Span) -> Result<Span> {
        let bytes = 18 * u64::from(self.block) * u64::from(self.padded);
        if self.padded <= LOOP_LIMIT {
            sram.subspan(0, bytes).map_err(err)
        } else {
            q.subspan(2 * ROW * u64::from(MAX_KEYS_WIDE), bytes)
                .map_err(err)
        }
    }

    // TODO(rusty-bends-overhaul): live rows precede packed rows, mixed heads and joined rows in separate checked views of the existing workspace.
    fn graph(
        self,
        b: &Bind<'_, '_>,
        g: &mut Graph,
        space: Span,
        [q, k, v, range]: [Span; 4],
    ) -> direct_graph::Result<Span> {
        let Self {
            queries: n,
            valid,
            padded,
            block,
        } = self;
        let [mut qt, mut kt, mut vt, mut s] = [q, k, v, space].map(|from| Take { from, used: 0 });
        let raw = [
            qt.take(W, n, 4)?,
            kt.take(W, valid, 4)?,
            vt.take(W, valid, 4)?,
        ];
        let packed = [
            qt.take(W, n, 2)?,
            kt.take(W, padded, 2)?,
            vt.take(W, padded, 2)?,
        ];
        let heads = kt.take(W, n, 4)?;
        let joined = vt.take(W, n, 4)?;
        let op = b.launch(
            SPLIT,
            &[
                (raw[0], &[W, n]),
                (raw[1], &[W, valid]),
                (raw[2], &[W, valid]),
                (packed[0], &[H, HEADS * n]),
                (packed[1], &[H, HEADS * padded]),
                (packed[2], &[H, HEADS * padded]),
            ],
            &[],
            rows_space(HEADS * padded),
        )?;
        g.push(op, &raw, &packed);
        let mut slots = |bytes| {
            Ok::<_, direct_graph::Error>([
                s.take(padded, block, bytes)?,
                s.take(padded, block, bytes)?,
                s.take(padded, block, bytes)?,
            ])
        };
        let mut tiles = Tiles {
            queries: n,
            keys: padded,
            dot: H,
            block,
            whole: padded <= LOOP_LIMIT,
            softmax: if padded <= MAX_KEYS { SOFTMAX } else { WIDE },
            ranges: range,
            scores: slots(4)?,
            weights: slots(2)?,
            unit: 0,
        };
        for i in 0..HEADS {
            tiles.attend(
                b,
                g,
                [
                    rows_of(packed[0], H, 2, i * n, n)?,
                    rows_of(packed[1], H, 2, i * padded, padded)?,
                    rows_of(packed[2], H, 2, i * padded, padded)?,
                    rows_of(heads, H, 4, i * n, n)?,
                ],
            )?;
        }
        let op = b.launch(
            JOIN,
            &[(heads, &[H, n * HEADS]), (joined, &[W, n])],
            &[],
            rows_space(n * HEADS),
        )?;
        g.push(op, &[heads], &[joined]);
        Ok(joined)
    }

    pub(super) fn run(self, d: &mut Device<'_>, sram: Span) -> Result<Span> {
        let flow = d.flow.ok_or("missing image flow")?;
        let w = &flow.work;
        let ranges = panel(
            flow.lanes[d.lane].target.ends,
            TARGET,
            2 * self.queries as usize,
            4,
        )?;
        let data = [w.queries.span(), w.k.span(), w.v.span(), ranges];
        let slots = self.slots(sram, data[0])?;
        d.reusable(
            "image_attention_matrix",
            || {
                Some(ProgramKey::Attention {
                    plan: self,
                    slots: region(slots),
                    operands: data.map(region),
                })
            },
            |session, pages| {
                let result = std::cell::Cell::new(None);
                let program = direct_graph::prepare(session, &flow.kernels, &[slots], |b, g| {
                    result.set(Some(self.graph(b, g, slots, data)?));
                    pages.check(&g.nodes)?;
                    Ok(())
                })
                .map_err(err)?;
                Ok((program, result.get()))
            },
        )?
        .ok_or_else(|| "missing attention result".into())
    }
}

#[test]
fn attention_capacity_and_layout() {
    use crate::engine::direct_graph::tests::told;
    use g2cf_exec::arena::Arena;
    assert!(Plan::new(0, 1).is_none());
    assert!(Plan::new(127, 128).is_none());
    assert!(Plan::new(128, 128).is_none());
    assert!(Plan::new(128, 16385).is_none());
    for k in 257..=16384 {
        let p = Plan::new(256, k).unwrap();
        assert!(p.padded >= k as u32 && p.padded - (k as u32) < H && p.block >= H);
        assert!(p.padded > LOOP_LIMIT || 18 * u64::from(p.block) * u64::from(p.padded) <= SRAM);
    }
    let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)
        .unwrap()
        .backing()
        .subspan(0, SRAM)
        .unwrap();
    let mut hbm = Arena::hbm(0x1001_6000_0000_0000, 8 << 30).unwrap();
    let data = [FULL, FULL, FULL, 4 * KEYS as u64].map(|n| hbm.persistent(n, 256).unwrap());
    for (q, k) in [
        (1024, 1055),
        (1024, 2090),
        (256, 8321),
        (4096, 4224),
        (4096, 8319),
    ] {
        let plan = Plan::new(q, k).unwrap();
        let slots = plan.slots(sram, data[0]).unwrap();
        let owned = [data.as_slice(), &[sram]].concat();
        direct_graph::tests::check_tiled(&TABLE, &owned, &[slots], |b, g| {
            plan.graph(b, g, slots, data).map(|_| ())
        })
        .unwrap();
        let ops = told(&TABLE, "image", &|b, g| {
            plan.graph(b, g, slots, data).map(|_| ())
        });
        assert_eq!(ops.matches("image_split_gaudi2.o").count(), 1);
        assert_eq!(ops.matches("image_join_gaudi2.o").count(), 1);
        assert_eq!(
            ops.matches("vit_softmax").count(),
            (HEADS * plan.queries.div_ceil(plan.block)) as usize
        );
    }
}
