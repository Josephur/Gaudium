//! Expand packed products in topological order, alongside the stage's ordinary operations.
use super::super::decode_cache::{JoinedNodeGroup, PinnedLauncher};
use super::super::decode_stage_join::MAX_JOINED_STAGE_NODES;
use super::*;
use crate::engine::direct_abi::Pinned;
use g2cf_exec::{
    packets::{
        dag::{Node, Operation},
        PacketError,
    },
    tpc::{IndexSpace, Launch, Tensor},
};
use g2cf_mme_desc::{BLayout, Input};

// The output descriptor reserves a whole bank for the SDK's ordered reuse
// check. Its pitch remains 512 words. The kernel's cyclic loop is bounded by
// the input rows and scalar counts. No consumer may read the unused suffix.
// TODO(rusty-bends-overhaul): the live prefix meets the original kernel contract and cannot overrun the reserved SRAM.
fn validate_bank(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [e4, low, lut, esc, out] = t else {
        return Err(PacketError::Job);
    };
    let cap = out.buffer;
    if !is_sram_span(cap)
        || cap.bytes() > MAX_SRAM_BANK_BYTES
        || cap.bytes() % 1024 != 0
        || *out != Tensor::dense(cap, &[512, (cap.bytes() / 1024) as u32])?
        || t[..4].iter().any(|s| s.buffer.overlaps(cap))
    {
        return Err(PacketError::Address);
    }
    let live = cap
        .subspan(0, 1024 * u64::from(e4.size[1]))
        .map_err(|_| PacketError::Address)?;
    let active = Tensor::dense(live, &[512, e4.size[1]])?;
    validate_lbf16_4e(&[*e4, *low, *lut, *esc, active], scalars, space)
}

pub(super) fn load(
    launcher: &dyn PinnedLauncher,
    t: &Lbf16TileSpans,
    bank: Span,
) -> Result<Launch, String> {
    let pin = Pinned {
        file: LBF16_4E_KERNEL_FILE,
        spec: g2cf_exec::tpc::KernelSpec {
            validate: validate_bank,
            ..LBF16_4E_SPEC
        },
        scalars: &[],
        space: lbf16_index_space(t.lbf16_rows()).map_err(|e| e.to_string())?,
    };
    let mut views = t.tensors(bank).map_err(|e| e.to_string())?;
    views[4] =
        Tensor::dense(bank, &[512, (bank.bytes() / 1024) as u32]).map_err(|e| e.to_string())?;
    launcher.launch_pinned(&pin, &views, t.scalars())
}

fn extend(after: &mut Vec<usize>, more: &[usize]) {
    for &i in more {
        if !after.contains(&i) {
            after.push(i);
        }
    }
}

// TODO(rusty-bends-overhaul): every 256-row chunk contains consecutive column panels, including the shorter final rows and columns.
fn panel_offset(row: u32, n: u32, rows: u32, column: u32) -> u64 {
    u64::from(row) * u64::from(n) + u64::from(rows) * u64::from(column)
}

impl Packed {
    pub(super) fn lower_prompt(
        &self,
        l: &dyn PinnedLauncher,
        base: Span,
        group: JoinedNodeGroup,
    ) -> Result<Vec<JoinedNodeGroup>, String> {
        if !group.nodes.iter().any(|n| matches!(&n.op, Operation::Gemm(g) if self.matrices.contains_key(&g.matrix_spans()[1].0))) {
            return Ok(vec![group]);
        }
        self.lower(l, base, group, None)
    }

    // TODO(rusty-bends-overhaul): all products keep complete K, every original dependency reaches its new consumers, and both kinds of unpack wait on the last readers.
    pub(in crate::engine::nemochonk::cards) fn lower(
        &self,
        launcher: &dyn PinnedLauncher,
        base: Span,
        group: JoinedNodeGroup,
        stage: Option<&StageArenaPlan>,
    ) -> Result<Vec<JoinedNodeGroup>, String> {
        let mut banks = self.banks.banks();
        for b in &mut banks {
            for &r in &group.reuse {
                if r.address() == b.address() && b.contains(r) {
                    *b = r;
                }
            }
        }
        // The first dependency of each SRAM-B expert product and score
        // product is its unpack. Discover these links even on the probe
        // pass, where TPC launches have no real tensor descriptors yet.
        let mut writes = vec![None; group.nodes.len()];
        let mut reads = vec![None; group.nodes.len()];
        for (i, node) in group.nodes.iter().enumerate() {
            let (b, bytes) = match &node.op {
                Operation::Gemm(g) => g.matrix_spans()[1],
                Operation::Fp32(g) => g.matrix_spans()[1],
                _ => continue,
            };
            for (slot, full) in self.banks.banks().iter().enumerate() {
                let Some(off) = b.checked_sub(full.address()).filter(|o| *o < full.bytes()) else {
                    continue;
                };
                full.subspan(off, bytes)
                    .map_err(|_| "joined B crosses banks")?;
                let &writer = node.after.first().ok_or("missing unpack dependency")?;
                if writer >= i
                    || !matches!(group.nodes[writer].op, Operation::Tpc(_))
                    || writes[writer].replace(slot).is_some_and(|s| s != slot)
                {
                    return Err("invalid joined unpack".into());
                }
                reads[i] = Some(slot);
            }
        }
        // Split only at the first matrix of a new mixer. A mid-wave cut
        // can leave a reader spanning both an external and a local producer.
        let mut boundaries = vec![0];
        let mut prior = None;
        let (mut count, mut bytes) = (0, 0);
        let (mut last, mut before) = (0, (0, 0));
        for (i, node) in group.nodes.iter().enumerate() {
            count += 1;
            if let Operation::Gemm(g) = &node.op {
                let addr = g.matrix_spans()[1].0;
                if let Some(w) = self.matrices.get(&addr) {
                    if let Some(stage) = stage {
                        let off = addr
                            .checked_sub(base.address())
                            .ok_or("weight below arena")?;
                        if let Some(b) = stage.blocks.iter().find(|b| {
                            off.checked_sub(b.mixer_slice.offset)
                                .is_some_and(|v| v < b.mixer_slice.bytes)
                        }) {
                            if prior != Some(b.block_idx) {
                                last = i;
                                before = (count - 1, bytes);
                                prior = Some(b.block_idx);
                            }
                        }
                    }
                    if w.tiles().is_empty() {
                        return Err("empty packed projection".into());
                    }
                    let chunks = g.dimensions()[0].div_ceil(256) as usize;
                    count += (1 + chunks) * w.tiles().len() - 1;
                    if g.dimensions()[0] > 1 && w.tiles().len() > 1 {
                        count += chunks;
                        bytes += g.matrix_spans()[2].1;
                    }
                }
            }
            if count > MAX_JOINED_STAGE_NODES || bytes > self.join.bytes() {
                if last <= *boundaries.last().unwrap() {
                    return Err(format!(
                        "packed block exceeds joined capacity: {count} nodes {bytes}/{} bytes",
                        self.join.bytes()
                    ));
                }
                boundaries.push(last);
                count -= before.0;
                bytes -= before.1;
            }
        }
        let mut reuse = group.reuse;
        for bank in self.banks.banks() {
            if !reuse.contains(&bank) {
                reuse.push(bank);
            }
        }
        let mut out = vec![];
        let mut nodes = vec![];
        let mut mapped: Vec<Vec<usize>> = Vec::with_capacity(group.nodes.len());
        let mut readers: [Vec<usize>; 2] = Default::default();
        let mut turn = 0;
        let mut start = 0;
        let mut used = 0;
        for (i, mut node) in group.nodes.into_iter().enumerate() {
            let packed = match &node.op {
                Operation::Gemm(g) => self.matrices.get(&g.matrix_spans()[1].0).map(|w| (g, w)),
                _ => None,
            };
            let (count, workspace) = packed.map_or((1, 0), |(g, w)| {
                let join = g.dimensions()[0] > 1 && w.tiles().len() > 1;
                (
                    2 * w.tiles().len() + usize::from(join),
                    if join { g.matrix_spans()[2].1 } else { 0 },
                )
            });
            if count > MAX_JOINED_STAGE_NODES || workspace > self.join.bytes() {
                return Err("packed product exceeds joined program capacity".into());
            }
            if i > 0 && boundaries.contains(&i) {
                out.push(JoinedNodeGroup {
                    nodes: std::mem::take(&mut nodes),
                    reuse: reuse.clone(),
                    block_count: group.block_count,
                });
                start = i;
                readers = Default::default();
                used = 0;
            }
            let mut after = vec![];
            for &dep in &node.after {
                if dep >= i {
                    return Err("non-topological packed dependency".into());
                }
                if dep >= start {
                    extend(&mut after, &mapped[dep]);
                }
            }
            if let Some((g, w)) = packed {
                let [m, k, n] = g.dimensions();
                let [(a, ab), (_, bb), (c, cb)] = g.matrix_spans();
                if !(1..=4096).contains(&m)
                    || g.input() != Input::Bf16
                    || g.b_layout() != BLayout::Nk
                    || g.row_strides() != [k, k, n]
                    || (k, n) != (w.cols(), w.rows())
                    || bb != 2 * u64::from(k) * u64::from(n)
                    || ab != 2 * u64::from(m) * u64::from(k)
                    || cb != 2 * u64::from(m) * u64::from(n)
                {
                    return Err("invalid packed step product".into());
                }
                let view = |addr: u64, len| {
                    base.subspan(
                        addr.checked_sub(base.address())
                            .ok_or("product below arena")?,
                        len,
                    )
                    .map_err(|e| e.to_string())
                };
                let (x, y) = (view(a, ab)?, view(c, cb)?);
                let dst = if workspace == 0 {
                    y
                } else {
                    let s = self
                        .join
                        .subspan(used, workspace)
                        .map_err(|e| e.to_string())?;
                    used += workspace;
                    s
                };
                let mut tails: [Vec<usize>; 2] = Default::default();
                for t in w.tiles() {
                    let slot = if banks[turn].bytes() >= t.decompressed_bytes() {
                        turn
                    } else {
                        turn ^ 1
                    };
                    turn = slot ^ 1;
                    let b = banks[slot]
                        .subspan(0, t.decompressed_bytes())
                        .map_err(|e| e.to_string())?;
                    let writer = nodes.len();
                    nodes.push(Node {
                        op: Operation::Tpc(load(launcher, t, banks[slot])?),
                        after: std::mem::take(&mut readers[slot]),
                    });
                    tails[slot].clear();
                    // TODO(rusty-bends-overhaul): every panel keeps all K and partitions its C slice into the original row chunks.
                    for row in (0..m).step_by(256) {
                        let rows = (m - row).min(256);
                        let x = x
                            .subspan(
                                2 * u64::from(row) * u64::from(k),
                                2 * u64::from(rows) * u64::from(k),
                            )
                            .map_err(|e| e.to_string())?;
                        let at = panel_offset(row, n, rows, t.tile_offset());
                        let z = dst
                            .subspan(2 * at, 2 * u64::from(rows) * u64::from(t.tile_rows()))
                            .map_err(|e| e.to_string())?;
                        let g = build_nk_gemm(rows, k, t.tile_rows(), x, b, z)
                            .map_err(|e| e.to_string())?;
                        readers[slot].push(nodes.len());
                        tails[slot].push(nodes.len());
                        let mut deps = vec![writer];
                        deps.extend_from_slice(&after);
                        nodes.push(Node {
                            op: Operation::Gemm(g),
                            after: deps,
                        });
                    }
                }
                let mut done = tails.into_iter().flatten().collect::<Vec<_>>();
                if workspace != 0 {
                    let all = std::mem::take(&mut done);
                    for row in (0..m).step_by(256) {
                        let rows = (m - row).min(256);
                        let chunk = |s: Span| {
                            s.subspan(
                                2 * u64::from(row) * u64::from(n),
                                2 * u64::from(rows) * u64::from(n),
                            )
                            .map_err(|e| e.to_string())
                        };
                        let pin = Pinned {
                            file: LBF16_TILE_JOIN_KERNEL_FILE,
                            spec: LBF16_TILE_JOIN_SPEC,
                            scalars: &[],
                            space: lbf16_tile_join_index_space(rows, n)
                                .map_err(|e| e.to_string())?,
                        };
                        let views = [
                            Tensor::dense(chunk(dst)?, &[128, rows * (n / 128)])
                                .map_err(|e| e.to_string())?,
                            Tensor::dense(chunk(y)?, &[n, rows]).map_err(|e| e.to_string())?,
                        ];
                        let op =
                            launcher.launch_pinned(&pin, &views, &[w.tiles()[0].tile_rows()])?;
                        done.push(nodes.len());
                        nodes.push(Node {
                            op: Operation::Tpc(op),
                            after: all.clone(),
                        });
                    }
                }
                mapped.push(done);
            } else {
                if let Some(slot) = writes[i] {
                    extend(&mut after, &readers[slot]);
                    readers[slot].clear();
                }
                if let Some(slot) = reads[i] {
                    readers[slot].push(nodes.len());
                }
                node.after = after;
                mapped.push(vec![nodes.len()]);
                nodes.push(node);
            }
        }
        if !nodes.is_empty() {
            out.push(JoinedNodeGroup {
                nodes,
                reuse,
                block_count: group.block_count,
            });
        }
        if out.iter().any(|g| g.nodes.len() > MAX_JOINED_STAGE_NODES) {
            return Err("packed segment exceeds joined node limit".into());
        }
        Ok(out)
    }
}

#[test]
fn lbf16_capacity_never_changes_the_live_grid() {
    use g2cf_exec::arena::{Arena, SRAM_BYTES};
    let mut h = Arena::hbm(0x1001_6000_8000_0000, 32 << 20).unwrap();
    let mut input =
        |bytes, dims: &[u32]| Tensor::dense(h.persistent(bytes, 128).unwrap(), dims).unwrap();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    let output = |rows| {
        Tensor::dense(
            sram.subspan(0, u64::from(rows) * 1024).unwrap(),
            &[512, rows],
        )
        .unwrap()
    };
    let mut views = [
        input(1024, &[256, 4]),
        input(2048, &[512, 4]),
        input(256, &[256]),
        input(8, &[2, 1]),
        output(8192),
    ];
    let mut params = [0; LBF16_4E_SCALARS];
    params[1] = 2;
    let grid = lbf16_index_space(4).unwrap();
    validate_bank(&views, &params, &grid).unwrap();
    assert!(validate_bank(&views, &params, &lbf16_index_space(8192).unwrap()).is_err());
    views[4] = output(2);
    assert!(validate_bank(&views, &params, &grid).is_err());
    views[4] = input(8192 * 1024, &[512, 8192]);
    assert!(validate_bank(&views, &params, &grid).is_err());
}

#[test]
fn lbf16_prompt_chunks_preserve_all_bf16_patterns_and_short_panels() {
    let (n, panel) = (640u32, 256u32);
    for m in [1u32, 255, 256, 257, 1024, 2048, 4095, 4096] {
        let mut packed = vec![0u16; (m * n) as usize];
        for col in (0..n).step_by(panel as usize) {
            let width = panel.min(n - col);
            for row in (0..m).step_by(256) {
                let rows = 256.min(m - row);
                let base = panel_offset(row, n, rows, col) as usize;
                for i in 0..rows * width {
                    packed[base + i as usize] = ((row + i / width) * n + col + i % width) as u16;
                }
            }
        }
        // The join kernel consumes each chunk as a sequence of row-major panels.
        for (index, chunk) in packed.chunks(256 * n as usize).enumerate() {
            let rows = chunk.len() / n as usize;
            let mut cursor = 0;
            for col in (0..n).step_by(panel as usize) {
                let width = panel.min(n - col) as usize;
                for r in 0..rows {
                    let start = (index * 256 + r) * n as usize + col as usize;
                    for j in 0..width {
                        assert_eq!(chunk[cursor], (start + j) as u16);
                        cursor += 1;
                    }
                }
            }
            assert_eq!(cursor, chunk.len());
        }
    }
}
