//! Rectangular attention with a contiguous visibility interval per query.
//! Q/K use either the tower's three BF16 parts or one BF16 vector.
//! V follows the softmax lane permutation within each group of 128 keys.
use super::*;
pub(crate) use kernels::{MAX_KEYS, MAX_KEYS_WIDE, SOFTMAX_KERNEL, WIDE_SOFTMAX_KERNEL};
pub(crate) const LOOP_LIMIT: u32 = plan::LOOP_KEYS;

pub(crate) struct Tiles {
    pub queries: u32,
    pub keys: u32,
    pub dot: u32,
    pub block: u32,
    pub whole: bool,
    pub softmax: usize,
    pub ranges: Span,
    pub scores: [Span; SCORE_SLOTS],
    pub weights: [Span; SCORE_SLOTS],
    pub unit: usize,
}

impl Tiles {
    // TODO(rusty-bends-overhaul): each query slice has the matching range and output rows and fits its rotating score and weight slots.
    pub(crate) fn attend(
        &mut self,
        b: &Bind<'_, '_>,
        g: &mut Graph,
        [q, keys, values, out]: [Span; 4],
    ) -> Result<()> {
        let n = self.keys;
        if self.block == 0
            || self.queries == 0
            || n == 0
            || !n.is_multiple_of(LANES)
            || !matches!(self.dot, LANES | PAIR_LANES)
        {
            return Err("invalid attention grid".into());
        }
        for at in (0..self.queries).step_by(self.block as usize) {
            let rows = self.block.min(self.queries - at);
            let slot = self.unit % SCORE_SLOTS;
            self.unit += 1;
            let scores = rows_of(self.scores[slot], n, 4, 0, rows)?;
            let weights = rows_of(self.weights[slot], n, 2, 0, rows)?;
            let q = rows_of(q, self.dot, 2, at, rows)?;
            let out = rows_of(out, LANES, 4, at, rows)?;
            let range = rows_of(self.ranges, 2, 4, at, rows)?;
            self.score(g, rows, q, keys, scores)?;
            let op = b.launch(
                self.softmax,
                &[
                    (scores, &[n, rows]),
                    (range, &[2, rows]),
                    (weights, &[n, rows]),
                ],
                &[],
                rows_space(rows),
            )?;
            g.push(op, &[scores, range], &[weights]);
            self.weigh(g, rows, weights, values, out)?;
        }
        Ok(())
    }

    pub(super) fn score(
        &self,
        g: &mut Graph,
        rows: u32,
        q: Span,
        keys: Span,
        scores: Span,
    ) -> Result<()> {
        if !self.whole {
            return project(g, [rows, self.dot, self.keys], q, keys, scores);
        }
        for op in direct_dense::f32_rows(rows, self.dot, self.keys, BLayout::Nk, [q, keys, scores])?
        {
            g.push(op, &[q, keys], &[scores]);
        }
        Ok(())
    }

    pub(super) fn weigh(
        &self,
        g: &mut Graph,
        rows: u32,
        weights: Span,
        values: Span,
        out: Span,
    ) -> Result<()> {
        let n = self.keys;
        let to = Fp32Matrix::new(out.address(), out.bytes(), LANES);
        let op = Fp32Gemm::new(
            rows,
            n,
            LANES,
            BLayout::Kn,
            bf(weights, n),
            bf(values, LANES),
            to,
        )?;
        let op = if self.whole {
            op.with_split_loop(false).or_else(|| op.with_split_rows())
        } else {
            op.with_split_rows()
        };
        g.push(
            Operation::Fp32(op.ok_or("no product for the attention head")?),
            &[weights, values],
            &[out],
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        direct_abi::TableKernel,
        direct_graph::{tests::Launches, Take},
    };
    use g2cf_exec::arena::Arena;

    #[test]
    fn rectangular_attention_binds_the_tail_and_reuses_only_bounded_slots() {
        static TABLE: [TableKernel; 2] = [SOFTMAX_KERNEL, WIDE_SOFTMAX_KERNEL];
        for (queries, keys, block) in [
            (1024, 1152, 128),
            (1024, 1152, 256),
            (1024, 1152, 512),
            (1024, 1152, 1024),
            (1024, 2176, 512),
            (4096, 4224, 256),
            (4096, 8320, 256),
        ] {
            let mut space = Take {
                from: Arena::hbm(0x1001_6000_8000_0000, 64 << 20)
                    .unwrap()
                    .backing(),
                used: 0,
            };
            let mut sram = Take {
                from: Arena::sram(48 << 20).unwrap().backing(),
                used: 0,
            };
            // Stock panel outputs and long split reductions require HBM.
            let ranges = space.take(2, queries, 4).unwrap();
            let slots = if keys <= plan::LOOP_KEYS {
                &mut sram
            } else {
                &mut space
            };
            let mut tiles = Tiles {
                queries,
                keys,
                dot: LANES,
                block,
                whole: keys <= plan::LOOP_KEYS,
                softmax: usize::from(keys > 8192),
                ranges,
                scores: std::array::from_fn(|_| slots.take(keys, block, 4).unwrap()),
                weights: std::array::from_fn(|_| slots.take(keys, block, 2).unwrap()),
                unit: 0,
            };
            let all = Launches {
                table: &TABLE,
                all: Default::default(),
            };
            let data = [
                space.take(LANES, queries, 2).unwrap(),
                space.take(LANES, keys, 2).unwrap(),
                space.take(LANES, keys, 2).unwrap(),
                space.take(LANES, queries, 4).unwrap(),
            ];
            let mut graph = Graph::default();
            tiles.attend(&Bind::Host(&all), &mut graph, data).unwrap();
            assert_eq!(all.all.borrow().len(), queries.div_ceil(block) as usize);
            assert_eq!(tiles.unit, all.all.borrow().len());
            tiles.unit = 0;
            tiles.scores[0] = tiles.scores[0].subspan(0, 128).unwrap();
            assert!(tiles.attend(&Bind::Host(&all), &mut graph, data).is_err());
        }
    }
}
