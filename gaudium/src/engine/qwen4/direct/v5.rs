//! Separate V5 owner for one captured Qwen4 routed expert group.
//! Two Compact trains select the eight gathered weights. The scheduler
//! orders both TPC joins and publishes a word of the final sum via eDMA.
//! Every device address belongs to this owner, including SRAM when selected.
pub(super) mod head;
use super::{
    combine::{self, Reduction},
    experts::{self, Outputs, Reference, ALL, ONE},
    read_capture, ACT, BANK_BYTES, DOWN, EXPERTS, K, MATRIX, N, OUT, PAGE, POISON, ROW,
};
use crate::engine::shared::lease::Lease;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    kernel::Kernel,
    packets::dag::CompactTrain,
    runtime::scheduler_program::{
        self as sched, CompiledProgram, Feedback, MmeStage, ProgramLayout, ProgramOptions,
        ProgramOwner, ProgramRequest, StepStage, StreamAction, TpcKernelDef, TpcStage,
    },
    tpc::{IndexSpace, KernelSpec, Refresh, Tensor, TypedBinding},
};
use g2cf_mme_desc::{BLayout, Input};
use g2cf_proto::{mme_indirect::G2cfMmeCompactSlot, sched_loop as wire};
use std::{ops::Range, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SHARED: u64 = 64 << 20;
const IO: u64 = 128 << 10;
const SLOTS: u32 = EXPERTS as u32;
const ROUTES: u64 = 4 * EXPERTS as u64;

fn kernel(
    dir: &Path,
    file: &str,
    spec: &'static KernelSpec<'static>,
    space: IndexSpace,
) -> Result<TpcKernelDef> {
    let object = experts::object(dir, file)?;
    let auth = experts::checked(&object, file, *spec)?;
    if auth.needs_h6() || auth.small_vlm() {
        return Err(format!("unexpected V5 kernel requirements for {file}").into());
    }
    Ok(TpcKernelDef::Authenticated {
        text: Kernel::elf(&object, ".text")?.text().to_vec(),
        spec,
        base: space.base,
        grid: space.grid,
        box_size: space.box_size,
        partial_store: None,
    })
}

fn view(parent: Span, part: Span) -> Result<Range<usize>> {
    if !parent.contains(part) {
        return Err("V5 tensor escapes its reservation".into());
    }
    let start = part.address() - parent.address();
    Ok(usize::try_from(start)?..usize::try_from(start + part.bytes())?)
}

struct Plan {
    io: Span,
    input: Span,
    counts: Span,
    routes: Span,
    up: Span,
    down: Span,
    outputs: Outputs,
    sum: Span,
}

impl Plan {
    // TODO(rusty-bends-overhaul): both eight-slot Compact trains have one
    // contiguous route array. All active and guard bytes fit this owner's
    // private allocation. Only the up bank can use the separate SRAM profile.
    fn allocate(layout: ProgramLayout) -> Result<Self> {
        if layout.h6().is_some() {
            return Err("unexpected V5 H6 reservation".into());
        }
        let data = layout.data();
        let mut d = Arena::hbm(data.address(), data.bytes())?;
        let io = d.persistent(IO, PAGE)?;
        let up = match layout.sram() {
            None => d.persistent(BANK_BYTES, PAGE)?,
            Some(sram) => sram.subspan(0, BANK_BYTES)?,
        };
        let down = d.persistent((EXPERTS * DOWN) as u64, PAGE)?;
        let mut a = Arena::hbm(io.address(), io.bytes())?;
        let input = a.persistent((ROW * EXPERTS) as u64, CACHE_LINE)?;
        let counts = a.persistent(ROUTES, CACHE_LINE)?;
        let routes = a.persistent(2 * ROUTES, CACHE_LINE)?;
        let sum = a.persistent(combine::SPACE, CACHE_LINE)?;
        let guarded = a.persistent(
            (EXPERTS * (OUT + ACT + ROW)) as u64 + 4 * CACHE_LINE,
            CACHE_LINE,
        )?;
        let mut off = CACHE_LINE;
        let mut field = |n| -> Result<Span> {
            let bytes = (EXPERTS * n) as u64;
            let span = guarded.subspan(off, bytes)?;
            off += bytes + CACHE_LINE;
            Ok(span)
        };
        let fields = [field(OUT)?, field(ACT)?, field(ROW)?];
        Ok(Self {
            io,
            input,
            counts,
            routes,
            up,
            down,
            outputs: Outputs { guarded, fields },
            sum,
        })
    }

    fn initial(&self, r: &Reference<'_>, reduction: &Reduction) -> Result<Vec<u8>> {
        let mut io = vec![POISON; IO as usize];
        io[view(self.io, self.input)?].copy_from_slice(&r.input.repeat(EXPERTS));
        io[view(self.io, self.counts)?].copy_from_slice(&1i32.to_le_bytes().repeat(EXPERTS));
        io[view(self.io, self.sum)?].copy_from_slice(&reduction.start);
        for (i, word) in io[view(self.io, self.routes)?]
            .chunks_exact_mut(4)
            .enumerate()
        {
            let slot = G2cfMmeCompactSlot {
                expert_id: (i % EXPERTS) as u16,
                m_rows: 1,
            };
            word.copy_from_slice(&slot.to_le_bytes());
        }
        Ok(io)
    }

    fn verify(
        &self,
        r: &Reference<'_>,
        reduction: &Reduction,
        init: &[u8],
        mut got: Vec<u8>,
    ) -> Result<()> {
        if got.len() != IO as usize {
            return Err("short V5 expert readback".into());
        }
        let sum = view(self.io, self.sum)?;
        let work = view(self.io, self.outputs.guarded)?;
        self.outputs.verify(&got[work.clone()], r.outputs)?;
        reduction.verify(&got[sum.clone()])?;
        for range in [sum, work] {
            got[range.clone()].copy_from_slice(&init[range]);
        }
        if got != init {
            return Err("modified V5 expert input or guard".into());
        }
        Ok(())
    }

    fn compile(
        &self,
        layout: ProgramLayout,
        sum: &Reduction,
        kernels: &[TpcKernelDef; 2],
        limit: u32,
    ) -> Result<CompiledProgram> {
        let [gu, act, y] = self.outputs.fields;
        let train = |k, n, a, b, stride, c, offset| -> Result<MmeStage> {
            let train = CompactTrain::with_layout(
                k,
                n,
                1,
                SLOTS,
                &[(SLOTS, Input::Bf16)],
                a,
                b,
                SLOTS,
                stride,
                c,
                self.routes.subspan(offset, ROUTES)?,
                BLayout::Kn,
                [k, n, n],
            )?;
            Ok(MmeStage::Compact {
                train,
                fenced: false,
            })
        };
        let mme = [
            train(K, N, self.input, self.up, MATRIX as u32, gu, 0)?,
            train(N / 2, K, act, self.down, DOWN as u32, y, ROUTES)?,
        ];
        let stage = |kernel, tensors: Vec<Tensor>, scalars| TpcStage {
            kernel,
            bindings: tensors
                .into_iter()
                .map(|tensor| TypedBinding { tensor, step: 0 })
                .collect(),
            scalars,
            publishes_route: None,
        };
        let mut args = vec![Tensor::dense(y, &[K, SLOTS])?];
        args.extend_from_slice(&sum.fields);
        let tpc = [
            stage(
                0,
                vec![
                    Tensor::dense(gu, &[N, 1, SLOTS])?,
                    Tensor::dense(self.counts, &[SLOTS, 1, 1])?,
                    Tensor::dense(act, &[N / 2, 1, SLOTS])?,
                ],
                vec![],
            ),
            stage(1, args, vec![SLOTS]),
        ];
        let result = sum.fields[3].buffer;
        let steps = [
            StepStage::Mme(0),
            StepStage::Tpc(0),
            StepStage::Mme(1),
            StepStage::Tpc(1),
            StepStage::Edma,
        ];
        let p = layout.compile(ProgramRequest {
            inputs: &[
                self.input,
                self.counts,
                self.routes,
                self.up,
                self.down,
                sum.fields[0].buffer,
                sum.fields[1].buffer,
                sum.fields[2].buffer,
            ],
            outputs: &[gu, act, y, result],
            mme_stages: &mme,
            tpc_kernels: kernels,
            tpc_stages: &tpc,
            step_ops: &steps,
            feedback: Some(Feedback {
                first: result.subspan(0, CACHE_LINE)?,
                advance: 0,
                payload: 0,
                stop: None,
            }),
            direct_feedback: None,
            limit,
            stream: true,
            refresh: Refresh::Resident,
        })?;
        // TODO(rusty-bends-overhaul): each consumer waits for the producer
        // of the complete tensor, including eDMA reading the reduction.
        let waits = [
            0,
            wire::OP_FLAG_WAIT_MME,
            wire::OP_FLAG_WAIT_TPC,
            wire::OP_FLAG_WAIT_MME,
            wire::OP_FLAG_WAIT_TPC,
        ];
        if !p.has_compact_mme()
            || p.ops().len() != waits.len()
            || p.ops()
                .iter()
                .zip(waits)
                .any(|(op, mask)| op.flags & mask != mask)
        {
            return Err("missing Qwen4 V5 producer dependency".into());
        }
        p.encode_commands(1, ProgramOptions::default())?;
        Ok(p)
    }
}

fn run(
    owner: &mut ProgramOwner<'_>,
    lease: &Lease,
    r: &Reference<'_>,
    kernels: &[TpcKernelDef; 2],
    weights: &(Vec<u8>, Vec<u8>),
) -> Result<()> {
    let layout = owner.layout();
    let plan = Plan::allocate(layout)?;
    let sum = Reduction::in_region(plan.io, plan.sum, r.combine)?;
    let init = plan.initial(r, &sum)?;
    let one = plan.compile(layout, &sum, kernels, 1)?;
    let repeated = plan.compile(layout, &sum, kernels, 128)?;
    let sram = layout.sram().is_some();
    lease.verify()?;
    if sram {
        owner.put_sram(plan.up, &weights.0)?;
    } else {
        owner.put_data(plan.up, &weights.0)?;
    }
    owner.put_data(plan.down, &weights.1)?;
    let token = u32::from_le_bytes(r.combine[combine::SIZE - ROW..][..4].try_into()?);
    for (p, reuse) in [(&one, false), (&repeated, false), (&repeated, true)] {
        lease.before_program()?;
        owner.put_data(plan.io, &init)?;
        let mut seen = 0;
        let mut exact = true;
        let start = Instant::now();
        let report = owner.run_streaming(p, ProgramOptions::default(), |i, word| {
            exact &= i == seen && word == token;
            seen += 1;
            StreamAction::Continue
        })?;
        let time = start.elapsed();
        if !exact
            || seen != p.limit()
            || report.control.count != seen
            || report.tokens.len() != seen as usize
            || report.tokens.iter().any(|&w| w != token)
            || report.mme_patched != seen * 2 * SLOTS
            || report.mme_skipped != 0
            || report.mme_passthrough != 0
            || (reuse && !report.reused_images)
        {
            return Err(format!(
                "V5 expert feedback or descriptor mismatch at {seen} steps \
                 ({} patched, {} skipped, {} passthrough)",
                report.mme_patched, report.mme_skipped, report.mme_passthrough
            )
            .into());
        }
        plan.verify(r, &sum, &init, owner.get_data(plan.io)?)?;
        eprintln!(
            "[gaudium] V5 expert replay exact: steps={seen} SRAM_B={sram} \
             reused={} us/step={:.3} patched={}",
            report.reused_images,
            time.as_secs_f64() * 1e6 / f64::from(seen),
            report.mme_patched
        );
    }
    let up = if sram {
        owner.get_sram(plan.up)?
    } else {
        owner.get_data(plan.up)?
    };
    if up != weights.0 || owner.get_data(plan.down)? != weights.1 {
        return Err("modified V5 expert weight bank".into());
    }
    lease.verify()?;
    Ok(())
}

fn replay(profile: &str, path: &Path, dir: &Path) -> Result<()> {
    let sram = match profile {
        "hbm" => false,
        "sram" => true,
        _ => return Err("V5 expert profile must be hbm or sram".into()),
    };
    let capture = read_capture(path)?;
    let r = Reference::new(&capture)?;
    let kernels = [
        kernel(dir, "moe_wave_swiglu_gaudi2.o", &experts::SWIGLU, ALL)?,
        kernel(dir, combine::NAME, &combine::KERNEL, ONE)?,
    ];
    if sram {
        sched::preflight_sram()?
    } else {
        sched::preflight(true)?
    }
    let weights = r.weights();
    let (_exclusive, lease) = Lease::acquire()?;
    let run = |owner: &mut ProgramOwner<'_>| run(owner, &lease, &r, &kernels, &weights);
    if sram {
        sched::with_sram_program_owner(SHARED, false, run)
    } else {
        sched::with_program_owner(SHARED, false, run)
    }
}

/// Verify one eight-expert group and a repeated schedule against a Wave
/// capture. The SRAM profile moves only the gate/up bank into SRAM.
pub fn replay_v5_experts(
    profile: &str,
    path: &Path,
    dir: &Path,
) -> std::result::Result<(), String> {
    replay(profile, path, dir).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(sram: bool) -> Result<(ProgramLayout, Plan, Vec<u8>)> {
        let memory = Arena::hbm(0x1001_6000_5000_0000, SHARED)?.backing();
        let layout = if sram {
            ProgramLayout::with_sram(memory, false)?
        } else {
            ProgramLayout::new(memory, false)?
        };
        let plan = Plan::allocate(layout)?;
        let mut input = vec![0; combine::SIZE];
        for i in 0..SLOTS {
            input[i as usize * 4..][..4].copy_from_slice(&i.to_le_bytes());
        }
        Ok((layout, plan, input))
    }

    #[test]
    fn route_words_and_poison_cover_both_profiles() -> Result<()> {
        for sram in [false, true] {
            let (layout, plan, input) = fixture(sram)?;
            assert_eq!(layout.data().contains(plan.up), !sram);
            assert_eq!(layout.sram().is_some_and(|s| s.contains(plan.up)), sram);
            assert!(layout.data().contains(plan.down));
            assert!(view(plan.io, plan.down).is_err());
            let sum = Reduction::in_region(plan.io, plan.sum, &input)?;
            assert!(Reduction::in_region(plan.input, plan.sum, &input).is_err());
            let data = vec![0; ROW * EXPERTS];
            let r = Reference {
                input: &data[..ROW],
                w12: &[],
                w3: &[],
                outputs: [&data[..OUT * EXPERTS], &data[..ACT * EXPERTS], &data],
                combine: &input,
            };
            let initial = plan.initial(&r, &sum)?;
            let words = &initial[view(plan.io, plan.routes)?];
            assert_eq!(words.len(), 2 * EXPERTS * 4);
            for (i, w) in words.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(u32::from_le_bytes(*w), (1 << 16) + (i % EXPERTS) as u32);
            }
            let mut actual = initial.clone();
            assert!(plan.verify(&r, &sum, &initial, actual.clone()).is_err());
            for field in plan
                .outputs
                .fields
                .into_iter()
                .chain([sum.fields[3].buffer])
            {
                let range = view(plan.io, field)?;
                assert!(actual[range.clone()].iter().all(|&x| x == POISON));
                actual[range].fill(0);
            }
            plan.verify(&r, &sum, &initial, actual.clone())?;
            for region in [
                plan.routes,
                plan.counts,
                plan.outputs.guarded,
                plan.sum,
                plan.input,
            ] {
                let mut damaged = actual.clone();
                damaged[view(plan.io, region)?.start] ^= 1;
                assert!(plan.verify(&r, &sum, &initial, damaged).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn v5_rejects_other_profiles_before_opening_a_file() {
        let missing = Path::new("");
        for p in ["", "reports", "g2r1", "compact", "token"] {
            let error = replay_v5_experts(p, missing, missing).unwrap_err();
            assert!(error.contains("profile"));
        }
    }

    #[test]
    #[ignore = "requires the pinned Qwen4 objects in GAUDIUM_KERNELS, no card"]
    fn compile_both_expert_programs_without_opening_the_card() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let dir = Path::new(&dir);
        let kernels = [
            kernel(dir, "moe_wave_swiglu_gaudi2.o", &experts::SWIGLU, ALL)?,
            kernel(dir, combine::NAME, &combine::KERNEL, ONE)?,
        ];
        for sram in [false, true] {
            let (layout, plan, input) = fixture(sram)?;
            let sum = Reduction::in_region(plan.io, plan.sum, &input)?;
            for limit in [1, 128] {
                let program = plan.compile(layout, &sum, &kernels, limit)?;
                assert_eq!(program.limit(), limit);
                assert!(program.is_stream());
            }
            assert!(plan.compile(layout, &sum, &kernels, 0).is_err());
            assert!(plan.compile(layout, &sum, &kernels, 1025).is_err());
        }
        Ok(())
    }
}
