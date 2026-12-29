//! Two targets share row-independent projections, including unequal tails.
//! Attention consumes one request's private geometry and complete KV at a time.
use super::*;

pub(crate) struct Member<'a> {
    pub lane: usize,
    pub row: usize,
    pub prefix: &'a Prefix,
    pub delta: f32,
    pub trace: Option<&'a mut Vec<u8>>,
}

#[derive(Clone, Copy)]
pub(super) struct Stripe {
    side: usize,
    other: usize,
}

impl Stripe {
    fn new(side: usize, n: [usize; 2]) -> Self {
        Self {
            side,
            other: n[1 - side],
        }
    }
}

// TODO(rusty-bends-overhaul): preceding rows comprise this lane's earlier tiles and exactly the partner rows already packed before this stripe.
pub(super) fn stripe(at: usize, side: Option<Stripe>) -> usize {
    side.map_or(at, |s| at + s.other.min(at + s.side * TILE))
}

#[derive(Clone, Copy)]
struct Tile {
    at: usize,
    start: usize,
    len: [usize; 2],
}
impl Tile {
    fn rows(self) -> usize {
        self.len[0] + self.len[1]
    }
    fn slices(self) -> impl Iterator<Item = (usize, usize, usize)> {
        self.len
            .into_iter()
            .enumerate()
            .filter(|&(_, len)| len > 0)
            .map(move |(side, len)| (side, side * self.len[0], len))
    }
}
fn paired_tiles(n: [usize; 2]) -> impl Iterator<Item = Tile> {
    tiles(n[0].max(n[1])).map(move |(at, _)| Tile {
        at,
        start: at.min(n[0]) + at.min(n[1]),
        len: n.map(|rows| rows.saturating_sub(at).min(TILE)),
    })
}

// TODO(rusty-bends-overhaul): two complete independent KV regions must fit before either prefix or target writes begin.
fn key_bases(n: [usize; 2], past: [usize; 2]) -> Option<[usize; 2]> {
    let split = n[0].checked_add(past[0])?;
    (split.checked_add(n[1])?.checked_add(past[1])? <= KEYS).then_some([0, split])
}

// TODO(rusty-bends-overhaul): the three expanded panels and the projected result fit disjointly in dead attention scratch.
fn scratch(k: Span, n: usize) -> Result<([Span; 3], Span)> {
    if !(1..=PAIR_ROWS).contains(&n) {
        return Err("invalid paired image rows".into());
    }
    let bytes = n as u64 * ROW;
    let part = |offset| k.subspan(offset * bytes, 3 * bytes).map_err(err);
    Ok((
        [part(0)?, part(3)?, part(6)?],
        k.subspan(9 * bytes, bytes).map_err(err)?,
    ))
}

impl Model {
    pub(in crate::engine::qwen_image) fn paired_layer(
        &self,
        n: [usize; 2],
        past: [usize; 2],
    ) -> (Option<[usize; 2]>, bool) {
        let bases = self.pair_qkv.then(|| key_bases(n, past)).flatten();
        (bases, self.pair_mlp)
    }
}

impl Device<'_> {
    fn paired_attention(
        &mut self,
        i: usize,
        n: [usize; 2],
        pair: &[Member<'_>; 2],
        bases: [usize; 2],
    ) -> Result<()> {
        let f = self.flow.unwrap();
        let w = &f.work;
        let keys = [
            format!("transformer_blocks.{i}.attn.to_q"),
            format!("transformer_blocks.{i}.attn.to_k"),
            format!("transformer_blocks.{i}.attn.to_v"),
        ];
        let past = pair.each_ref().map(|m| m.prefix.kv[i].rows);
        for (side, m) in pair.iter().enumerate() {
            self.lane = m.lane;
            self.restore_prefix(i, Some(&m.prefix.kv[i]), bases[side])?;
        }

        // All keys and values must be complete before either attention pass.
        for tile in paired_tiles(n) {
            let rows = tile.rows();
            let mut values = [None; 2];
            for (side, offset, len) in tile.slices() {
                let m = &pair[side];
                self.stream(
                    len,
                    span(w.x, tile.start + offset, len)?,
                    None,
                    span(f.mods, 4 * m.row, 1)?,
                    span(w.gate, offset, len)?,
                )?;
                values[side] = Some(span(w.v, bases[side] + past[side] + tile.at, len)?);
            }
            let [left, right] = values;
            let first = left.or(right).ok_or("empty image projection pair")?;
            let tail = left.and(right);
            // One pack feeds three GEMMs. Restore V directly into disjoint
            // ranges, without a host transfer or a second copy.
            self.projects_to(
                rows,
                span(w.gate, 0, rows)?,
                [
                    (&keys[0], span(w.up, 0, rows)?),
                    (&keys[1], span(w.hidden, 0, rows)?),
                    (&keys[2], first),
                ],
                tail,
            )?;
            for (side, offset, len) in tile.slices() {
                let target = &f.lanes[pair[side].lane].target;
                let angles = panel(target.angles, tile.at, len, 2 * HEAD)?;
                let q = span(w.queries, tile.start + offset, len)?;
                let k = span(w.k, bases[side] + past[side] + tile.at, len)?;
                self.heads(
                    span(w.up, offset, len)?,
                    f.norm[i][0].span(),
                    angles,
                    q,
                    len,
                )?;
                self.heads(
                    span(w.hidden, offset, len)?,
                    f.norm[i][1].span(),
                    angles,
                    k,
                    len,
                )?;
            }
        }
        for (side, m) in pair.iter().enumerate() {
            self.lane = m.lane;
            self.mod_row = Some(m.row);
            self.attend(
                i,
                n[side],
                Some(Stripe::new(side, n)),
                bases[side],
                past[side] + n[side],
            )?;
        }
        Ok(())
    }

    fn paired_mlp(&mut self, i: usize, n: [usize; 2], pair: &[Member<'_>; 2]) -> Result<()> {
        let f = self.flow.unwrap();
        let w = &f.work;
        // Both lanes have drained their attention work for this layer.
        let key = format!("transformer_blocks.{i}.img_mlp");
        for tile in paired_tiles(n) {
            let rows = tile.rows();
            let (panels, out) = scratch(w.k.span(), rows)?;
            self.mlp(&key, rows, span(w.x, tile.start, rows)?, out, panels)?;
            for (side, offset, len) in tile.slices() {
                let start = tile.start + offset;
                let projected = out
                    .subspan(offset as u64 * ROW, len as u64 * ROW)
                    .map_err(err)?;
                self.stream(
                    len,
                    span(w.queries, start, len)?,
                    Some(projected),
                    span(f.mods, 4 * pair[side].row + 3, 1)?,
                    span(w.x, start, len)?,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn denoise_pair(
        &mut self,
        n: [usize; 2],
        step: usize,
        mut pair: [Member<'_>; 2],
    ) -> Result<()> {
        let f = self.flow.ok_or("missing image flow")?;
        if n.iter().any(|&v| v == 0 || v > TARGET)
            || n[0] + n[1] > KEYS
            || pair[0].lane == pair[1].lane
            || pair[0].row == pair[1].row
            || pair.iter().any(|m| {
                m.lane >= f.lanes.len()
                    || m.row >= f.lanes.len()
                    || m.prefix.kv.len() != f.norm.len()
            })
        {
            return Err("invalid image projection pair".into());
        }
        for (side, m) in pair.iter().enumerate() {
            self.lane = m.lane;
            self.input_rows(n[side], step, Some(Stripe::new(side, n)))?;
        }
        for i in 0..f.norm.len() {
            let (bases, mlp) = self
                .model
                .paired_layer(n, pair.each_ref().map(|m| m.prefix.kv[i].rows));
            if let Some(bases) = bases {
                self.paired_attention(i, n, &pair, bases)?;
            } else {
                for (side, m) in pair.iter().enumerate() {
                    self.lane = m.lane;
                    self.mod_row = Some(m.row);
                    self.layer(
                        i,
                        n[side],
                        Some(&m.prefix.kv[i]),
                        Some(Stripe::new(side, n)),
                    )?;
                }
            }
            if mlp {
                self.paired_mlp(i, n, &pair)?;
            }
            for (side, m) in pair.iter_mut().enumerate() {
                if let Some(bytes) = m.trace.as_mut() {
                    self.trace_row(stripe(0, Some(Stripe::new(side, n))), bytes)?;
                }
            }
        }
        for (side, m) in pair.iter().enumerate() {
            self.lane = m.lane;
            self.mod_row = Some(m.row);
            self.output_rows(n[side], step, m.delta, Some(Stripe::new(side, n)))?;
        }
        Ok(())
    }
}

#[test]
fn stripes_preserve_every_lane_row_and_tail() {
    for left in [1, 3, 64, 127, 128, 129, 255, 256, 257, 4096, TARGET] {
        for right in [1, 127, 128, 129, left, TARGET] {
            let n = [left, right];
            let mut next = [0, 0];
            let mut end = 0;
            for tile in paired_tiles(n) {
                assert_eq!(tile.start, end);
                assert!((1..=PAIR_ROWS).contains(&tile.rows()));
                for (side, offset, len) in tile.slices() {
                    assert_eq!(tile.at, next[side]);
                    assert_eq!(stripe(tile.at, None), tile.at);
                    assert_eq!(stripe(tile.at, Some(Stripe::new(side, n))), end);
                    assert_eq!(tile.start + offset, end);
                    assert!((1..=TILE).contains(&len));
                    end += len;
                    next[side] += len;
                }
            }
            assert_eq!(next, n);
            assert_eq!(end, left + right);
        }
    }
}

#[test]
fn paired_keys_include_each_prefix_once() {
    let n = [1, 129];
    let past = [BANK, KEYS - BANK - 130];
    assert_eq!(key_bases(n, past), Some([0, BANK + 1]));
    assert_eq!(key_bases(n, [past[0], past[1] + 1]), None);
    assert_eq!(key_bases(n, [usize::MAX, 0]), None);
    assert_eq!(key_bases(n, [0, usize::MAX]), None);
    for side in 0..2 {
        let local = mask(n[side], past[side], None).unwrap();
        assert_eq!(local, vec![(n[side] + past[side]) as u32; n[side]]);
    }
}

#[cfg(test)]
fn launch(
    code: &[g2cf_exec::tpc::Authenticated<'_>],
    owned: &[Span],
    window: Span,
    i: usize,
    views: &[(Span, &[u32])],
    scalars: &[u32],
    count: usize,
) -> crate::engine::direct_graph::Result<Operation> {
    let tensors = views
        .iter()
        .map(|&(s, d)| Tensor::dense(s, d).unwrap())
        .collect::<Vec<_>>();
    Ok(Operation::Tpc(code[i].launch(
        owned,
        window,
        &tensors,
        scalars,
        rows_space(count as u32),
        g2cf_exec::tpc::Cache::Prefetch,
    )?))
}

#[test]
fn paired_mlp_graph_uses_bounded_disjoint_scratch() {
    use crate::engine::direct_abi::host_table;
    use g2cf_exec::{arena::Arena, packets::dag::Dag, tpc::KERNEL_BYTES};
    let files = std::env::var_os("GAUDIUM_KERNELS")
        .map(|dir| TableTexts::load(&TABLE, Path::new(&dir)).unwrap());
    let code = host_table(&TABLE, files.as_ref()).unwrap();
    for fp8 in [false, true] {
        for len in [1, 3, 64, 65, 127, TILE] {
            let n = 2 * len;
            let mut arena = Arena::hbm(0x1001_6000_8000_0000, 12 << 30).unwrap();
            let window = arena.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
            let mut owned = vec![window];
            let mut take = |bytes| {
                let buf = arena.persistent(bytes, 256).unwrap();
                owned.push(buf);
                buf
            };
            let k = take(FULL);
            let v = take(FULL);
            let scales = take(256 * TILE as u64);
            let x = take(FULL)
                .subspan(2 * TILE as u64 * ROW, n as u64 * ROW)
                .unwrap();
            let residual = take(FULL)
                .subspan(2 * TILE as u64 * ROW, n as u64 * ROW)
                .unwrap();
            let gains = take(8 * ROW);
            let input = take(direct::PANEL);
            let output = take(direct::PANEL);
            let ([gate, up, hidden], projected) = scratch(k, n).unwrap();
            let all = [gate, up, hidden, projected];
            for (i, s) in all.iter().enumerate() {
                assert!(all[..i].iter().all(|t| !t.overlaps(*s)));
            }
            assert!(scratch(k.subspan(0, n as u64 * ROW * 10 - 256).unwrap(), n).is_err());
            assert!(scratch(k, PAIR_ROWS + 1).is_err());
            let mut matrix = |k, w, y| {
                let matrix = Matrix { n: w, k, fp8 };
                Projection {
                    matrix,
                    weight: take(matrix.bytes()),
                    channel: take(w as u64 * 4),
                    y,
                }
            };
            let targets = [
                matrix(D, FF, gate),
                matrix(D, FF, up),
                matrix(FF, D, projected),
            ];
            let bind = |i, views: &[(Span, &[u32])], scalars: &[u32], count| {
                launch(&code, &owned, window, i, views, scalars, count)
            };
            let project = |src, scales, target| {
                projection(
                    |i, views| bind(i, views, &[], n),
                    n,
                    [input, output, scales],
                    src,
                    &[target],
                    None,
                )
            };
            let workspace = if n > TILE { v } else { scales };
            // Match Device::projects and Device::launch. The owner drains
            // each program before the next one reuses the packing panels.
            let product = |src, target| {
                let nodes = project(src, workspace, target).unwrap();
                let graph = Dag::with_data_dependencies(nodes, &owned).unwrap();
                assert_eq!(graph.len(), 3);
                assert_eq!(graph[1].after, [0]);
                assert!(graph[2].after.contains(&1));
            };
            let kernel = |op| {
                let graph =
                    Dag::with_data_dependencies(vec![Node { op, after: vec![] }], &owned).unwrap();
                assert_eq!(graph.len(), 1);
            };
            for &target in &targets[..2] {
                product(x, target);
            }
            if n > TILE {
                assert!(project(x, scales, targets[0]).is_err())
            }
            let wide = [FF as u32, n as u32];
            kernel(
                bind(
                    6,
                    &[(gate, &wide), (up, &wide), (hidden, &wide)],
                    &[1, 0],
                    n,
                )
                .unwrap(),
            );
            product(hidden, targets[2]);
            let dims = [W, len as u32];
            for side in 0..2 {
                let row = |s: Span| {
                    s.subspan((side * len) as u64 * ROW, len as u64 * ROW)
                        .unwrap()
                };
                let gain = gains.subspan((side * 4 + 3) as u64 * ROW, ROW).unwrap();
                kernel(
                    bind(
                        0,
                        &[
                            (row(residual), &dims),
                            (row(projected), &dims),
                            (gain, &[W]),
                            (row(x), &dims),
                        ],
                        &[1],
                        len,
                    )
                    .unwrap(),
                );
            }
        }
    }
}

// Reduced-width CPU reference for cross-row isolation through QKV and MLP
// products. The full-width TPC conversion and activation checks run in the SDK.
#[test]
fn paired_qkv_and_mlp_match_serial_host_products_with_distinct_scales() {
    use crate::fp8::{bf16_to_f32, e4m3_to_f32, f32_to_bf16_rne, quantize_rows_bf16};
    use crate::vision::host_vit::{gemm_bf16_linear, PackedLinear};
    const WIDTH: usize = 32;
    const WIDE: usize = 3 * WIDTH;
    let n = [TILE + 3, 2 * TILE + 17];
    let left = dit::noise(1, n[0] * WIDTH);
    let right = dit::noise(2, n[1] * WIDTH)
        .into_iter()
        .map(|x| x * 32.)
        .collect::<Vec<_>>();
    for fp8 in [false, true] {
        let rounded = |x: &[f32], k: usize| {
            let bits = x.iter().copied().map(f32_to_bf16_rne).collect::<Vec<_>>();
            if !fp8 {
                return bits.into_iter().map(bf16_to_f32).collect::<Vec<_>>();
            }
            let (q, scales, _) = quantize_rows_bf16(&bits, x.len() / k, k, 1).unwrap();
            q.into_iter()
                .enumerate()
                .map(|(i, v)| e4m3_to_f32(v) * scales[i / k])
                .collect()
        };
        let weights = |seed, k, out| {
            let matrix = rounded(&dit::noise(seed, k * out), k);
            let data = matrix
                .into_iter()
                .flat_map(|v| f32_to_bf16_rne(v / 16.).to_le_bytes())
                .collect::<Vec<_>>();
            PackedLinear::from_bf16_bytes(&data, &vec![0; 2 * out], out, k)
        };
        let gate = weights(3, WIDTH, WIDE);
        let up = weights(4, WIDTH, WIDE);
        let down = weights(5, WIDE, WIDTH);
        let qkv = [6, 7, 8].map(|seed| weights(seed, WIDTH, WIDTH));
        let project = |a: &[f32], w: &PackedLinear| {
            let rows = a.len() / w.in_dim;
            let mut y = vec![0.; rows * w.out_dim];
            gemm_bf16_linear(a, w, &mut y, rows, false, 1, &|| false).unwrap();
            y
        };
        let products = |x: &[f32]| {
            let a = rounded(x, WIDTH);
            let mut h = project(&a, &gate);
            for (g, u) in h.iter_mut().zip(project(&a, &up)) {
                *g = dit::silu(*g) * u;
            }
            let [q, k, v] = qkv.each_ref().map(|w| project(&a, w));
            [q, k, v, project(&rounded(&h, WIDE), &down)]
        };
        let serial = [products(&left), products(&right)];
        let mut packed = vec![0.; (n[0] + n[1]) * WIDTH];
        for tile in paired_tiles(n) {
            for (side, _, len) in tile.slices() {
                let input = [&left, &right][side];
                let start = stripe(tile.at, Some(Stripe::new(side, n))) * WIDTH;
                packed[start..start + len * WIDTH]
                    .copy_from_slice(&input[tile.at * WIDTH..(tile.at + len) * WIDTH]);
            }
            let out = products(&packed[tile.start * WIDTH..(tile.start + tile.rows()) * WIDTH]);
            for (side, offset, len) in tile.slices() {
                for (actual, reference) in out.iter().zip(&serial[side]) {
                    assert_eq!(
                        actual[offset * WIDTH..(offset + len) * WIDTH],
                        reference[tile.at * WIDTH..(tile.at + len) * WIDTH]
                    );
                }
            }
        }
    }
}

#[test]
fn paired_qkv_real_bindings_and_split_values() {
    use crate::engine::direct_abi::host_table;
    use g2cf_exec::{arena::Arena, packets::dag::Dag, tpc::KERNEL_BYTES};
    let files = std::env::var_os("GAUDIUM_KERNELS")
        .map(|dir| TableTexts::load(&TABLE, Path::new(&dir)).unwrap());
    let code = host_table(&TABLE, files.as_ref()).unwrap();
    for fp8 in [false, true] {
        for n in [
            [1, 1],
            [128, 1],
            [1, 128],
            [128, 128],
            [257, 201],
            [37, 300],
            [512, 3],
        ] {
            let past = [12, BANK + 1];
            let bases = key_bases(n, past).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_8000_0000, 12 << 30).unwrap();
            let window = arena.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
            let mut owned = vec![window];
            let mut take = |bytes| {
                let buf = arena.persistent(bytes, 256).unwrap();
                owned.push(buf);
                buf
            };
            let k = take(FULL);
            let v = take(FULL);
            let q = take(FULL);
            let input = take(direct::PANEL);
            let output = take(direct::PANEL);
            let scales = take(256 * TILE as u64);
            let time = take(200 * 256 * 4);
            let normalized = take(3 * PANEL);
            let raw = [take(3 * PANEL), take(3 * PANEL)];
            let norm = [take(HEAD), take(HEAD)];
            let angles = [take(2 * HEAD * KEYS as u64), take(2 * HEAD * KEYS as u64)];
            let ends = [take(4 * KEYS as u64), take(4 * KEYS as u64)];
            let context = take(PANEL);
            let matrix = Matrix { n: D, k: D, fp8 };
            let mut targets = [(); 3].map(|_| Projection {
                matrix,
                weight: take(matrix.bytes()),
                channel: take(ROW),
                y: v,
            });
            let rows = |s: Span, at: usize, len: usize| {
                s.subspan(at as u64 * ROW, len as u64 * ROW).unwrap()
            };
            for tile in paired_tiles(n) {
                let count = tile.rows();
                let workspace = if count > TILE { time } else { scales };
                let values = tile
                    .slices()
                    .map(|(side, _, len)| rows(v, bases[side] + past[side] + tile.at, len))
                    .collect::<Vec<_>>();
                targets[0].y = rows(raw[0], 0, count);
                targets[1].y = rows(raw[1], 0, count);
                targets[2].y = values[0];
                let split = values.get(1).copied();
                let project = |tail: Option<Span>, scale: Span| {
                    projection(
                        |i, views| {
                            let points = views[0].1[1] as usize;
                            if i == 5 && tail == Some(views[3].0) {
                                assert_eq!(points, tile.len[1]);
                                assert_eq!(
                                    views[1].0.address(),
                                    scale.address() + 256 * tile.len[0] as u64
                                );
                                assert_eq!(
                                    views[0].0.address(),
                                    output.address() + ((2 * count + tile.len[0]) * D * 2) as u64
                                );
                            }
                            launch(&code, &owned, window, i, views, &[], points)
                        },
                        count,
                        [input, output, scale],
                        rows(normalized, 0, count),
                        &targets,
                        tail,
                    )
                };
                let graph = Dag::with_data_dependencies(project(split, workspace).unwrap(), &owned)
                    .unwrap();
                assert_eq!(graph.len(), 6 + values.len());
                for i in [1, 3, 5] {
                    assert!(graph[i].after.contains(&0));
                    assert!(graph[i + 1].after.contains(&i));
                }
                if split.is_some() {
                    assert!(graph[7].after.contains(&5));
                    assert!(project(Some(values[0]), workspace).is_err());
                    assert!(project(Some(rows(v, 0, count)), workspace).is_err());
                }
                if count > TILE {
                    assert!(project(split, scales).is_err());
                }
                for (side, offset, len) in tile.slices() {
                    let dim = [W, len as u32];
                    let q_dst = rows(q, tile.start + offset, len);
                    let k_dst = rows(k, bases[side] + past[side] + tile.at, len);
                    let cs = angles[side]
                        .subspan(tile.at as u64 * 2 * HEAD, len as u64 * 2 * HEAD)
                        .unwrap();
                    let kernel = |idx, views: &[(Span, &[u32])]| {
                        let op =
                            launch(&code, &owned, window, idx, views, &[], len * HEADS as usize)
                                .unwrap();
                        Dag::with_data_dependencies(vec![Node { op, after: vec![] }], &owned)
                            .unwrap();
                    };
                    for (j, dst) in [q_dst, k_dst].into_iter().enumerate() {
                        kernel(
                            1,
                            &[
                                (rows(raw[j], offset, len), &dim),
                                (norm[j], &[H]),
                                (cs, &[2 * H, len as u32]),
                                (dst, &dim),
                            ],
                        );
                    }
                    let total = past[side] + n[side];
                    let keys = [W, total as u32];
                    let mask = ends[side]
                        .subspan(tile.at as u64 * 4, len as u64 * 4)
                        .unwrap();
                    kernel(
                        2,
                        &[
                            (q_dst, &dim),
                            (rows(k, bases[side], total), &keys),
                            (rows(v, bases[side], total), &keys),
                            (mask, &[len as u32]),
                            (rows(context, 0, len), &dim),
                        ],
                    );
                }
            }
        }
    }
}
