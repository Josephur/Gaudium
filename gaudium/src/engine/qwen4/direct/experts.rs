//! Replay the actual gate/up → SwiGLU → down data path. Only the slot
//! permutation is resolved by the capture. Both intermediate rows stay on chip.
use super::{
    abi, device, read_capture, rows, tensors, ACT, DOWN, EXPERTS, EXPERT_MAGIC, HEADER,
    MATRIX, OUT, PAYLOAD, POISON, ROW,
};
use crate::engine::direct_abi::admit_object;
use crate::engine::shared::weight_pack::transpose_bf16;
use g2cf_exec::arena::{Arena, Span, CACHE_LINE, SRAM_BYTES};
use g2cf_exec::packets::{self, Group, Job, MmeTpcMme, PacketError};
use g2cf_exec::tpc::{Authenticated, Cache, Element, IndexSpace, KernelSpec, Operand, Tensor};
use g2cf_mme_desc::{Bf16Matrix, Gemm, K, N};
use std::{fs::File, io::Read, path::Path};

pub(super) use crate::engine::direct_abi::ONE;

type Result<T> = std::result::Result<T, String>;

// Wave WAVE_SWIGLU, BF16. Each slot has exactly one live row. The kernel clamps the slot count to C and loads four vectors.
// TODO(proof #1217): Enforce complete gate and up vectors and one bounded counter per slot.
pub(super) const ALL: IndexSpace = IndexSpace {
    grid: [EXPERTS as u32, 1, 1, 1, 1],
    ..ONE
};
pub(super) const SWIGLU: KernelSpec<'static> = KernelSpec {
    text_sha384: abi::pin(rows::SWIGLU_TEXT),
    operands: &[
        Operand::Input(Element::Bf16),
        Operand::Input(Element::I32),
        Operand::Output(Element::Bf16),
    ],
    scalar_words: 0,
    validate: |args, scalars, space| {
        if args.len() != 3 || !scalars.is_empty() || (space != &ONE && space != &ALL) {
            return Err(PacketError::Job);
        }
        let slots = space.grid[0];
        for (t, dims) in args
            .iter()
            .zip([[N, 1, slots], [slots, 1, 1], [N / 2, 1, slots]])
        {
            if *t != Tensor::dense(t.buffer, &dims)? {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    },
};

pub(super) struct Reference<'a> {
    pub input: &'a [u8],
    pub w12: &'a [u8],
    pub w3: &'a [u8],
    pub outputs: [&'a [u8]; 3],
    pub combine: &'a [u8],
}

impl<'a> Reference<'a> {
    pub(super) fn new(data: &'a [u8]) -> Result<Self> {
        if !data.starts_with(EXPERT_MAGIC)
            || data.len() != HEADER + PAYLOAD + super::EXTRA + super::combine::SIZE
        {
            return Err("expert replay requires a new capture with W3 and SwiGLU tensors".into());
        }
        let (input, w12, gu) = tensors(data);
        let (w3, rest) = data[HEADER + PAYLOAD..].split_at(EXPERTS * DOWN);
        let (act, rest) = rest.split_at(EXPERTS * ACT);
        let (y, combine) = rest.split_at(EXPERTS * ROW);
        Ok(Self {
            input,
            w12,
            w3,
            outputs: [gu, act, y],
            combine,
        })
    }

    pub fn weights(&self) -> (Vec<u8>, Vec<u8>) {
        let transpose = |bytes: &[u8], width, n, k| {
            bytes
                .chunks_exact(width)
                .flat_map(|w| transpose_bf16(w, n, k))
                .collect::<Vec<_>>()
        };
        (
            transpose(self.w12, MATRIX, OUT / 2, ROW / 2),
            transpose(self.w3, DOWN, ROW / 2, ACT / 2),
        )
    }
}

pub(super) fn object(dir: &Path, name: &str) -> Result<Vec<u8>> {
    let mut buf = vec![];
    File::open(dir.join(name))
        .and_then(|f| f.take(1 << 20).read_to_end(&mut buf))
        .map_err(|e| format!("read {name}: {e}"))?;
    if buf.len() == 1 << 20 {
        return Err(format!("{name} exceeds size limit"));
    }
    Ok(buf)
}

pub(super) fn checked<'a>(
    data: &'a [u8],
    name: &str,
    spec: KernelSpec<'static>,
) -> Result<Authenticated<'a>> {
    admit_object(name, spec, data, (name == super::point::PLAN).then_some(super::point::SLICE))
}

/// Only these two pinned images have been audited here for use without TPC
/// special-function tables. Authenticate both before opening the card.
pub fn replay_experts(path: &Path, kernels: &Path) -> Result<()> {
    run_experts(path, kernels, false)
}
pub fn replay_dag(path: &Path, kernels: &Path) -> Result<()> {
    run_experts(path, kernels, true)
}
fn run_experts(path: &Path, kernels: &Path, dag: bool) -> Result<()> {
    let capture = read_capture(path)?;
    let reference = Reference::new(&capture)?;
    let sw = "moe_wave_swiglu_gaudi2.o";
    let swiglu = object(kernels, sw)?;
    let kernel = checked(&swiglu, sw, SWIGLU)?;
    let name = super::combine::NAME;
    let reduction = object(kernels, name)?;
    let tail = checked(&reduction, name, super::combine::KERNEL)?;
    if dag {
        super::dag::run(&reference, &kernel, &tail).map_err(|e| e.to_string())
    } else {
        device::chain::run(&reference, &kernel, &tail)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Outputs {
    pub guarded: Span,
    pub fields: [Span; 3],
}

impl Outputs {
    // TODO(proof #1217): Disjoint full rows with checked poison between all three matrix boundaries.
    pub fn verify(&self, data: &[u8], expected: [&[u8]; 3]) -> Result<()> {
        if data.len() as u64 != self.guarded.bytes() {
            return Err("short expert readback".into());
        }
        let mut last = 0;
        for ((field, want), name) in self
            .fields
            .iter()
            .zip(expected)
            .zip(["W12", "SwiGLU", "W3"])
        {
            let off = (field.address() - self.guarded.address()) as usize;
            if data[last..off].iter().any(|&x| x != POISON) {
                return Err(format!("guard before {name} changed"));
            }
            let got = &data[off..off + field.bytes() as usize];
            if got != want {
                let n = got
                    .chunks_exact(2)
                    .zip(want.chunks_exact(2))
                    .filter(|(a, b)| a != b)
                    .count();
                return Err(format!(
                    "{name}: {n} of {} BF16 values differ from Wave",
                    got.len() / 2
                ));
            }
            last = off + got.len();
        }
        if data[last..].iter().any(|&x| x != POISON) {
            return Err("W3 trailing guard changed".into());
        }
        Ok(())
    }
}

pub(super) struct Layout {
    pub hot: Span,
    pub input: Span,
    pub count: Span,
    pub outputs: Outputs,
    pub combine: Span,
}

impl Layout {
    pub fn new() -> Result<Self> {
        let alloc = || -> std::result::Result<_, g2cf_exec::arena::Error> {
            let mut a = Arena::sram(SRAM_BYTES)?;
            let hot = a.persistent(super::BANK_BYTES, super::PAGE)?;
            let input = a.persistent(ROW as u64, CACHE_LINE)?;
            let count = a.persistent(4 * EXPERTS as u64, CACHE_LINE)?;
            let combine = a.persistent(super::combine::SPACE, CACHE_LINE)?;
            let guarded = a.scratch(
                ((OUT + ACT + ROW) * EXPERTS) as u64 + 4 * CACHE_LINE,
                CACHE_LINE,
            )?;
            let mut off = CACHE_LINE;
            let mut field = |width: usize| {
                let bytes = (width * EXPERTS) as u64;
                let span = guarded.subspan(off, bytes);
                off += bytes + CACHE_LINE;
                span
            };
            let fields = [field(OUT)?, field(ACT)?, field(ROW)?];
            Ok(Self {
                hot,
                input,
                count,
                outputs: Outputs { guarded, fields },
                combine,
            })
        };
        alloc().map_err(|e| e.to_string())
    }

    pub(super) fn products(&self, i: usize, w12: Span, w3: Span) -> Result<(Gemm, Gemm)> {
        if i >= EXPERTS || w12.bytes() != super::BANK_BYTES || w3.bytes() != (EXPERTS * DOWN) as u64
        {
            return Err("invalid expert weight extent or index".into());
        }
        let matrix = |s: Span, n| Bf16Matrix::new(s.address(), s.bytes(), n);
        let row = |s: Span, n: usize| {
            s.subspan((i * n) as u64, n as u64)
                .map_err(|e| e.to_string())
        };
        let [gu, act, y] = self.outputs.fields;
        let (gu, act, y) = (row(gu, OUT)?, row(act, ACT)?, row(y, ROW)?);
        let first = Gemm::bf16(
            1,
            K,
            N,
            matrix(self.input, K),
            matrix(row(w12, MATRIX)?, N),
            matrix(gu, N),
        )
        .map_err(|e| e.to_string())?;
        let last = Gemm::bf16(
            1,
            N / 2,
            K,
            matrix(act, N / 2),
            matrix(row(w3, DOWN)?, K),
            matrix(y, K),
        )
        .map_err(|e| e.to_string())?;
        Ok((first, last))
    }

    // TODO(proof #1217): Each slot owns a unique pair of command pages, both dependency edges and output row.
    pub fn build(
        &self,
        kernel: &Authenticated<'_>,
        code: Span,
        pages: Span,
        w12: Span,
        w3: Span,
        prefetch: bool,
    ) -> Result<Vec<MmeTpcMme>> {
        let owned = [
            Arena::sram(SRAM_BYTES)
                .map_err(|e| e.to_string())?
                .backing(),
            code,
            pages,
            w3,
        ];
        let mut owned = owned.to_vec();
        if w12 != self.hot {
            owned.push(w12);
        }
        if pages.bytes() != EXPERTS as u64 * MmeTpcMme::COMMAND_BYTES
            || w12.bytes() != super::BANK_BYTES
            || w3.bytes() != (EXPERTS * DOWN) as u64
        {
            return Err("invalid expert bank length".into());
        }
        (0..EXPERTS)
            .map(|i| {
                let (first, last) = self.products(i, w12, w3)?;
                let [gu, act, _] = self.outputs.fields;
                let row = |s: Span, n: usize| {
                    s.subspan((i * n) as u64, n as u64)
                        .map_err(|e| e.to_string())
                };
                let (gu, act) = (row(gu, OUT)?, row(act, ACT)?);
                let tensor = |s, n| Tensor::dense(s, &[n, 1, 1]).map_err(|e| e.to_string());
                let args = [tensor(gu, N)?, tensor(self.count, 1)?, tensor(act, N / 2)?];
                let cache = if prefetch && i == 0 {
                    Cache::Prefetch
                } else {
                    Cache::Resident
                };
                let launch = kernel
                    .launch(&owned, code, &args, &[], ONE, cache)
                    .map_err(|e| e.to_string())?;
                let commands = row(pages, MmeTpcMme::COMMAND_BYTES as usize)?;
                MmeTpcMme::new(&owned, commands, &first, &launch, &last).map_err(|e| e.to_string())
            })
            .collect()
    }
    // Each group has independent outputs. The caller must fully drain
    // W12 before the eight-slot TPC launch, and drain that before W3.
    // TODO(proof #1217): Separate static pages cover each product and one full eight-slot work distribution.
    pub fn stages(
        &self,
        kernel: &Authenticated<'_>,
        code: Span,
        pages: Span,
        w12: Span,
        w3: Span,
    ) -> Result<Vec<Page>> {
        use super::PAGE;
        if pages.bytes() != STAGE_PAGES * PAGE || !pages.address().is_multiple_of(PAGE) {
            return Err("invalid staged program bank".into());
        }
        let mut owned = vec![
            Arena::sram(SRAM_BYTES)
                .map_err(|e| e.to_string())?
                .backing(),
            code,
            pages,
            w3,
        ];
        if w12 != self.hot {
            owned.push(w12);
        }
        let [gu, act, _] = self.outputs.fields;
        let dims = |s, d: [u32; 3]| Tensor::dense(s, &d).map_err(|e| e.to_string());
        let n = EXPERTS as u32;
        let args = [
            dims(gu, [N, 1, n])?,
            dims(self.count, [n, 1, 1])?,
            dims(act, [N / 2, 1, n])?,
        ];
        // TODO(proof #1217): The one-box chain only proves code
        // residency for its own ranks. Prefetch before using all eight boxes.
        let launch = kernel
            .launch(&owned, code, &args, &[], ALL, Cache::Prefetch)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for index in 0..STAGE_PAGES {
            let page = pages
                .subspan(index * PAGE, PAGE)
                .map_err(|e| e.to_string())?;
            let (job, image) = if index == EXPERTS as u64 {
                tpc_page(page, &launch)?
            } else {
                let down = index > EXPERTS as u64;
                let slot = if down {
                    index as usize - EXPERTS - 1
                } else {
                    index as usize
                };
                let (first, last) = self.products(slot, w12, w3)?;
                super::mme_page(page, if down { &last } else { &first }, 4)?
            };
            out.push(Page { page, job, image });
        }
        Ok(out)
    }
}

pub(super) const STAGE_PAGES: u64 = (EXPERTS * 2 + 1) as u64;
pub(super) struct Page {
    pub page: Span,
    pub job: Job,
    pub image: Vec<u8>,
}

// TODO(proof #1217): The checked broadcast launch fits below its context and ECB.
pub(super) fn tpc_page(page: Span, launch: &g2cf_exec::tpc::Launch) -> Result<(Job, Vec<u8>)> {
    use super::PAGE;
    let n = std::mem::size_of_val(launch.program());
    if page.bytes() != PAGE || !page.address().is_multiple_of(PAGE) || n == 0 || n > 2048 {
        return Err("invalid TPC program page".into());
    }
    let ecb = packets::tpc_ecb(n as u32).map_err(|e| e.to_string())?;
    if ecb.len() != 128 {
        return Err("unexpected broadcast ECB length".into());
    }
    let mut image = vec![0; PAGE as usize];
    for (offset, words) in [
        (0, launch.program()),
        (2048, launch.context().as_slice()),
        (2304, ecb.as_slice()),
    ] {
        for (dst, word) in image[offset..offset + 4 * words.len()]
            .chunks_exact_mut(4)
            .zip(words)
        {
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }
    let program = page.address();
    Ok((
        Job {
            group: Group::Tpc,
            program,
            program_bytes: n as u32,
            context: Some(program + 2048),
            ecb: (program + 2304) as u32,
            per_engine: false,
            completions: 24,
        },
        image,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_abi::fixtures::{is_pin_mismatch, object_of};
    use g2cf_exec::kernel::Kernel;

    #[test]
    fn a_kernel_of_another_build_is_named_with_its_pin() {
        const PLAN: &str = super::super::point::PLAN;
        let object = object_of(&[0; 32]);
        let mut own = SWIGLU;
        own.text_sha384 = g2cf_proto::crypto::sha384(&[0; 32]);
        let why = checked(&object, "one.o", SWIGLU).err().unwrap();
        assert!(is_pin_mismatch(&why, "one.o"), "{why}");
        assert!(checked(&object, "one.o", own).is_ok());
        // SWIGLU publishes no routes, so as the publisher its contract is wrong beside its text.
        let why = checked(&object, PLAN, SWIGLU).err().unwrap();
        assert!(is_pin_mismatch(&why, PLAN) && why.contains(&PacketError::Job.to_string()), "{why}");
        // With the right pin the wrong contract is still refused, and only that is told.
        let why = checked(&object, PLAN, own).err().unwrap();
        assert_eq!(why, format!("authenticate {PLAN}: {}", PacketError::Job));
    }

    #[test]
    fn replay_weights_transpose_each_expert_without_moving_it() {
        let fixture = |n, k| {
            let stride = n * k * 2;
            let mut source = vec![0; 2 * stride];
            let mut expected = vec![0; source.len()];
            for (expert, row, column, bits) in
                [(0, 1, 3, 0x8000u16), (1, n - 1, k - 2, 0x7f81)]
            {
                let src_at = expert * stride + (row * k + column) * 2;
                let dst_at = expert * stride + (column * n + row) * 2;
                source[src_at..][..2].copy_from_slice(&bits.to_le_bytes());
                expected[dst_at..][..2].copy_from_slice(&bits.to_le_bytes());
            }
            (source, expected)
        };
        let (w12, gate_up) = fixture(OUT / 2, ROW / 2);
        let (w3, down) = fixture(ROW / 2, ACT / 2);
        let replay = Reference { input: &[], w12: &w12, w3: &w3, outputs: [&[]; 3], combine: &[] };
        assert_eq!(replay.weights(), (gate_up, down));
    }

    #[test]
    fn checked_chain_binds_both_slots_and_rejects_bad_commands() {
        let mut hbm = Arena::hbm(0x1001_6000_5000_0000, 64 << 20).unwrap();
        let text = [0u8; 32];
        let mut spec = SWIGLU;
        spec.text_sha384 = g2cf_proto::crypto::sha384(&text);
        let raw = Kernel::binary(&text).unwrap();
        assert!(SWIGLU.authenticate(raw).is_err());
        let kernel = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        let layout = Layout::new().unwrap();
        let code = hbm.persistent(65536, 65536).unwrap();
        let pages = hbm.persistent(65536, 4096).unwrap();
        let w3 = hbm.persistent((EXPERTS * DOWN) as u64, 4096).unwrap();
        let w12 = hbm.persistent(super::super::BANK_BYTES, 4096).unwrap();
        for bank in [w12, layout.hot] {
            let batch = layout.build(&kernel, code, pages, bank, w3, true).unwrap();
            assert_eq!(batch.len(), EXPERTS);
            for (i, chain) in batch.iter().enumerate() {
                assert_eq!(
                    chain.image().0,
                    pages.subspan(i as u64 * 8192, 8192).unwrap()
                );
            }
        }
        assert!(layout.build(&kernel, code, code, w12, w3, true).is_err());
        assert!(layout
            .build(&kernel, code, pages, w12, w3.subspan(0, 256).unwrap(), true)
            .is_err());
        let stage = hbm.persistent(STAGE_PAGES * 4096, 4096).unwrap();
        for bank in [layout.hot, w12] {
            let jobs = layout.stages(&kernel, code, stage, bank, w3).unwrap();
            assert_eq!(jobs.len(), 17);
            // The staged launch expands from the one-box chain to eight boxes.
            // Compare the actual broadcast program with a fresh SDK prefetch.
            let [gu, act, _] = layout.outputs.fields;
            let n = EXPERTS as u32;
            let args = [
                Tensor::dense(gu, &[N, 1, n]).unwrap(),
                Tensor::dense(layout.count, &[n, 1, 1]).unwrap(),
                Tensor::dense(act, &[N / 2, 1, n]).unwrap(),
            ];
            let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
            let expected = kernel
                .launch(&[sram, code], code, &args, &[], ALL, Cache::Prefetch)
                .unwrap();
            let tpc = &jobs[EXPERTS];
            let (job, image) = tpc_page(tpc.page, &expected).unwrap();
            assert_eq!(tpc.job.program_bytes, job.program_bytes);
            assert_eq!(tpc.image, image);
            for (i, p) in jobs.iter().enumerate() {
                assert_eq!(p.job.group, if i == 8 { Group::Tpc } else { Group::Mme });
                assert_eq!(p.job.program, stage.address() + 4096 * i as u64);
                assert_eq!(p.image.len(), 4096);
            }
        }
        assert!(layout.stages(&kernel, code, pages, w12, w3).is_err());
        let mut wrong = ONE;
        wrong.grid[0] = 2;
        let args = [
            Tensor::dense(layout.input, &[N]).unwrap(),
            Tensor::dense(layout.count, &[1]).unwrap(),
            Tensor::dense(w3, &[N / 2]).unwrap(),
        ];
        assert!((SWIGLU.validate)(&args, &[], &wrong).is_err());
        assert!((SWIGLU.validate)(&args, &[0], &ONE).is_err());
    }
    /// The shared pass of one row binds views that the one-token path's own contracts admit.
    #[test]
    fn a_one_row_pass_satisfies_the_one_token_contracts() {
        use crate::engine::direct_experts::{lower, rows, Buffers, Layer, Pass, SlotShape, Step};
        use super::super::{combine, point};
        let pass = Pass { rows: 1, routes: 8, experts: 256, slots: SlotShape::SMALL };
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 4 << 30).unwrap();
        let mut take = |bytes: u64| arena.persistent(bytes, CACHE_LINE).unwrap();
        let storage = take(8192);
        let layer = Layer {
            rid: take(32),
            rw: take(32),
            x: take(4096),
            add: take(4096),
            out: take(4096),
            w12: take(256 * (4 << 20)),
            w3: take(256 * (2 << 20)),
            scales: None,
            real_rows: None,
            rows_from: None,
            own: Buffers::cut(pass, false, take(pass.scratch(false))).unwrap(),
            lines: None,
        };
        let [plan, gather] = ["gaudium_moe_wave_plan", "gaudium_moe_mgather"].map(|g| point::contract(g).unwrap());
        let mut seen = 0;
        for step in lower(pass, &layer, storage, 4 * 19).unwrap() {
            let Step::Kernel(p, args, scalars) = step else { continue };
            match seen {
                // (the publisher of one row, which gathers it too)
                0 => {
                    (plan.spec.validate)(&args[..4], &scalars, &plan.space).unwrap();
                    (gather.spec.validate)(&[args[4], args[1], args[5]], gather.scalars, &gather.space).unwrap();
                    assert_eq!((p.file, args.len()), (rows::ONE_ROW, 6));
                }
                1 => (SWIGLU.validate)(&args, &scalars, &ALL).unwrap(),
                _ => (combine::KERNEL.validate)(&args, &scalars, &ONE).unwrap(),
            }
            seen += 1;
        }
        assert_eq!(seen, 3);
    }
    #[test]
    fn stale_values_and_every_guard_are_rejected() {
        let out = Layout::new().unwrap().outputs;
        let mut bytes = vec![POISON; out.guarded.bytes() as usize];
        let want = out.fields.map(|s| vec![0; s.bytes() as usize]);
        let expected = want.each_ref().map(|b| b.as_slice());
        assert!(out.verify(&bytes, expected).is_err());
        for s in out.fields {
            let off = (s.address() - out.guarded.address()) as usize;
            bytes[off..off + s.bytes() as usize].fill(0);
        }
        out.verify(&bytes, expected).unwrap();
        for s in out.fields {
            let off = (s.address() - out.guarded.address()) as usize;
            for idx in [off - 1, off, off + s.bytes() as usize] {
                bytes[idx] ^= 1;
                assert!(out.verify(&bytes, expected).is_err());
                bytes[idx] ^= 1;
            }
        }
    }
}
