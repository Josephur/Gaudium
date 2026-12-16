//! Resident hyper-connection replay. Only the SDK's installed H6 owner
//! can prepare these programs. No raw launch or coefficient bytes escape it.
use super::{
    experts::{checked, object, ONE},
    hot::{Field, Replay, Rows},
    planner::{DecodePlan, Tile},
    POISON,
};
use crate::synapse::{
    ffi::SynDataType,
    graph::{GraphBuilder, NodeIoView, TensorId},
};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE, SRAM_BYTES},
    packets::{
        dag::{Node as Job, Operation},
        PacketError,
    },
    runtime::dag::{DagConfig, DagSession},
    tpc::{
        Cache, Coefficients,
        Element::Bf16,
        IndexSpace, KernelSpec,
        Operand::{Input, Output},
        Tensor, H6_BYTES, H6_VERSION,
    },
};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path, time::Instant};
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Norm,
    Combine,
    Mix,
}
const KINDS: [Kind; 3] = [Kind::Norm, Kind::Combine, Kind::Mix];

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Node {
    kind: Kind,
    fields: Vec<String>,
}

pub(super) fn contract(guid: &str) -> Option<super::Program> {
    let kind = Kind::for_guid(guid)?;
    Some(super::Program {
        file: kind.file(),
        spec: kind.spec(),
        scalars: kind.scalars(),
        space: kind.space(),
    })
}

impl Kind {
    fn for_guid(guid: &str) -> Option<Self> {
        Some(match guid {
            "gaudium_hc_norm" => Kind::Norm,
            "gaudium_hc_comb_norm" => Kind::Combine,
            "gaudium_hc_mix" => Kind::Mix,
            _ => return None,
        })
    }

    fn file(self) -> &'static str {
        match self {
            Self::Norm => "hc_norm_gaudi2.o",
            Self::Combine => "hc_comb_norm_gaudi2.o",
            Self::Mix => "hc_mix_gaudi2.o",
        }
    }
    fn dims(self) -> &'static [[u32; 2]] {
        match self {
            Self::Norm => &[[8192, 1], [2048, 4], [8192, 1]],
            Self::Combine => &[
                [8192, 1],
                [2048, 1],
                [4, 1],
                [2048, 4],
                [8192, 1],
                [8192, 1],
            ],
            Self::Mix => &[[8192, 1], [8192, 1], [2048, 1]],
        }
    }
    fn weight(self) -> Option<usize> {
        match self {
            Self::Norm => Some(1),
            Self::Combine => Some(3),
            Self::Mix => None,
        }
    }
    fn inputs(self) -> usize {
        if self == Self::Combine {
            4
        } else {
            2
        }
    }
    fn scalars(self) -> &'static [u32] {
        if self == Self::Norm {
            &[2048]
        } else {
            &[2048, 4]
        }
    }
    fn space(self) -> IndexSpace {
        IndexSpace {
            grid: [if self == Self::Mix { 8 } else { 4 }, 1, 1, 1, 1],
            ..ONE
        }
    }

    // TODO(rusty-bends-overhaul): Only the audited BF16 shapes, scalar widths and complete grid may use each pinned program.
    fn check(
        self,
        args: &[Tensor],
        scalars: &[u32],
        grid: &IndexSpace,
    ) -> std::result::Result<(), PacketError> {
        if scalars != self.scalars() || *grid != self.space() || args.len() != self.dims().len() {
            return Err(PacketError::Job);
        }
        for (arg, dims) in args.iter().zip(self.dims()) {
            if *arg != Tensor::dense(arg.buffer, dims)? || arg.buffer.bytes() != bytes(*dims) {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    }
    fn spec(self) -> KernelSpec<'static> {
        let normal = &[Input(Bf16), Input(Bf16), Output(Bf16)];
        match self {
            Self::Norm => KernelSpec {
                text_sha384: [
                    0x1e, 0x12, 0xd1, 0x06, 0xdd, 0x23, 0x8d, 0x94, 0xc4, 0x2a, 0xc9, 0xc2, 0xeb,
                    0x84, 0xbe, 0x1d, 0x89, 0xe7, 0x64, 0x6e, 0x7c, 0xd9, 0x21, 0x0c, 0x51, 0x5b,
                    0x17, 0x8b, 0x13, 0x9f, 0x2c, 0x65, 0x45, 0x29, 0xbd, 0x34, 0xf0, 0xea, 0x3f,
                    0x9a, 0x9b, 0x94, 0x14, 0xdf, 0xe2, 0x1b, 0x0b, 0x0d,
                ],
                operands: normal,
                scalar_words: 1,
                validate: |a, s, g| Kind::Norm.check(a, s, g),
            },
            Self::Combine => KernelSpec {
                text_sha384: [
                    0xb8, 0xb9, 0x24, 0xbc, 0x7c, 0x9f, 0x74, 0x49, 0x42, 0x5c, 0xbd, 0xb2, 0x1b,
                    0x3e, 0x83, 0x9a, 0x53, 0x88, 0x71, 0x3e, 0xfd, 0xa0, 0x2f, 0xe5, 0x53, 0xc1,
                    0x54, 0xdb, 0x20, 0x49, 0x06, 0x19, 0xb8, 0xec, 0x84, 0x08, 0x74, 0x91, 0x8b,
                    0xd6, 0x6c, 0x25, 0x2c, 0x7b, 0xc2, 0x21, 0x45, 0xbf,
                ],
                operands: &[
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                ],
                scalar_words: 2,
                validate: |a, s, g| Kind::Combine.check(a, s, g),
            },
            Self::Mix => KernelSpec {
                text_sha384: [
                    0x74, 0xeb, 0x62, 0x91, 0x99, 0x97, 0x72, 0xa2, 0x31, 0x8a, 0x57, 0x44, 0xfd,
                    0x19, 0x35, 0xeb, 0x6c, 0x9d, 0x22, 0x93, 0xd2, 0x64, 0xa2, 0xd9, 0xa3, 0xcd,
                    0x36, 0xea, 0x37, 0xc5, 0x3f, 0xd4, 0x3a, 0x7f, 0xd2, 0xa1, 0x9c, 0xa8, 0x2d,
                    0x7c, 0x03, 0xd7, 0x51, 0x58, 0x2f, 0x9c, 0xd1, 0x50,
                ],
                operands: normal,
                scalar_words: 2,
                validate: |a, s, g| Kind::Mix.check(a, s, g),
            },
        }
    }
}

fn bytes([w, h]: [u32; 2]) -> u64 {
    2 * u64::from(w) * u64::from(h)
}

impl Node {
    pub(super) fn from_graph(g: &GraphBuilder, n: &NodeIoView<'_>) -> Result<Option<Self>> {
        let Some(kind) = Kind::for_guid(n.guid) else {
            return Ok(None);
        };
        if n.inputs.len() != kind.inputs() || n.outputs.len() + n.inputs.len() != kind.dims().len()
        {
            return Err(format!("unexpected HC arity at {}", n.name));
        }
        let mut fields = Vec::new();
        for (i, (t, dim)) in n
            .inputs
            .iter()
            .chain(&n.outputs)
            .zip(kind.dims())
            .enumerate()
        {
            if t.dims != dim.map(u64::from)
                || t.bytes != bytes(*dim)
                || g.tensor_dtype(TensorId(t.id)) != SynDataType::Bf16
                || t.persistent != (kind.weight() == Some(i))
            {
                return Err(format!("unexpected HC operand {}", t.name));
            }
            fields.push(t.name.to_owned());
        }
        Ok(Some(Self { kind, fields }))
    }
}

pub(super) fn extend_capture(nodes: &[Node], fields: &mut BTreeMap<String, Field>) -> Result<()> {
    if KINDS.map(|k| nodes.iter().filter(|n| n.kind == k).count()) != [4, 80, 81] {
        return Err("incomplete hyper-connection inventory".into());
    }
    for n in nodes {
        for (i, (name, dims)) in n.fields.iter().zip(n.kind.dims()).enumerate() {
            if n.kind.weight() == Some(i) {
                continue;
            }
            if fields
                .insert(name.clone(), Field::bf16(bytes(*dims)))
                .is_some_and(|f| f != Field::bf16(bytes(*dims)))
            {
                return Err(format!("inconsistent HC reference {name}"));
            }
        }
    }
    Ok(())
}

type Live<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const EXTERNAL: u64 = 2 << 20;
// Even a TPC with producer gates consumes at most three lists per node.
// Leave headroom for completion group rollover at depth 128.
const GROUP: usize = 32;
const TRIALS: usize = 9;

enum Step<'a> {
    Inject(&'a Tile),
    Kernel(&'a Node),
}

impl Step<'_> {
    fn inputs(&self) -> &[String] {
        match self {
            Self::Inject(t) => std::slice::from_ref(&t.source),
            Self::Kernel(n) => &n.fields[..n.kind.inputs()],
        }
    }
    fn outputs(&self) -> &[String] {
        match self {
            Self::Inject(t) => std::slice::from_ref(&t.destination),
            Self::Kernel(n) => &n.fields[n.kind.inputs()..],
        }
    }
}

struct Layout<'a> {
    steps: Vec<Step<'a>>,
    spans: BTreeMap<String, Span>,
    writers: BTreeMap<String, usize>,
    edges: Vec<Vec<usize>>,
}

// TODO(rusty-bends-overhaul): Place every produced row exactly once in SRAM. Only external operands may come from the HBM capture.
fn layout(plan: &DecodePlan, scratch: Span, external: Span) -> Live<Layout<'_>> {
    let mut inject = BTreeMap::new();
    for t in plan.tiles.iter().filter(|t| t.weight.ends_with("_W_inj")) {
        if t.resident.is_none()
            || t.input.bytes() != 16384
            || t.output.bytes() != 8
            || inject.insert(&t.destination, t).is_some()
        {
            return Err("invalid injection tile".into());
        }
    }
    if inject.len() != 80 {
        return Err("incomplete HC injections".into());
    }
    let mut steps = Vec::new();
    for n in &plan.hc {
        if n.kind == Kind::Combine {
            steps.push(Step::Inject(
                inject
                    .remove(&n.fields[2])
                    .ok_or("missing injection producer")?,
            ));
        }
        steps.push(Step::Kernel(n));
    }
    if !inject.is_empty() || steps.len() != 245 {
        return Err("incomplete HC graph".into());
    }
    let mut spans = plan.hot.clone();
    if spans.values().any(|s| s.overlaps(scratch)) {
        return Err("HC scratch aliases a hot weight".into());
    }
    let mut writers = BTreeMap::new();
    let mut offset = CACHE_LINE;
    // Back small operands with a complete vector. The guard also separates adjacent writes.
    let mut allocate = |bytes: u64| -> Live<Span> {
        let size = bytes
            .checked_next_multiple_of(256)
            .ok_or("HC row overflow")?;
        let row = scratch.subspan(offset, size)?.subspan(0, bytes)?;
        offset = offset
            .checked_add(size)
            .and_then(|end| end.checked_add(CACHE_LINE))
            .ok_or("HC scratch overflow")?;
        scratch.subspan(0, offset)?;
        Ok(row)
    };
    for (i, step) in steps.iter().enumerate() {
        for (j, name) in step.outputs().iter().enumerate() {
            let bytes = match step {
                Step::Inject(t) => t.output.bytes(),
                Step::Kernel(n) => bytes(n.kind.dims()[n.kind.inputs() + j]),
            };
            if spans.insert(name.clone(), allocate(bytes)?).is_some() {
                return Err(format!("duplicate HC output {name}").into());
            }
            writers.insert(name.clone(), i);
        }
    }
    let mut hbm = Arena::hbm(external.address(), external.bytes())?;
    let mut edges = Vec::new();
    for (i, step) in steps.iter().enumerate() {
        let mut after = Vec::new();
        for (j, name) in step.inputs().iter().enumerate() {
            if let Some(&producer) = writers.get(name) {
                if producer >= i {
                    return Err(format!("HC input precedes producer {name}").into());
                }
                if producer / GROUP == i / GROUP && !after.contains(&(producer % GROUP)) {
                    after.push(producer % GROUP);
                }
            } else if let Step::Inject(_) = step {
                return Err(format!("injection without normalized row {name}").into());
            }
            if let Step::Kernel(n) = step {
                let size = bytes(n.kind.dims()[j]);
                if n.kind.weight() == Some(j) && !plan.hot.contains_key(name) {
                    return Err(format!("missing HC weight {name}").into());
                }
                if !spans.contains_key(name) {
                    spans.insert(name.clone(), hbm.persistent(size, CACHE_LINE)?);
                }
                if spans[name].bytes() != size {
                    return Err(format!("wrong HC extent {name}").into());
                }
            }
        }
        edges.push(after);
    }
    Ok(Layout {
        steps,
        spans,
        writers,
        edges,
    })
}

fn view(base: Span, item: Span) -> Live<std::ops::Range<usize>> {
    if !base.contains(item) {
        return Err("row outside replay allocation".into());
    }
    let start = (item.address() - base.address()) as usize;
    Ok(start..start + item.bytes() as usize)
}

pub(super) fn run(
    plan: &DecodePlan,
    rows: Rows<'_>,
    mut replay: Replay<'_>,
    kernels: &Path,
    h6: &Path,
) -> Live<()> {
    let mut table = Vec::new();
    File::open(h6)?.take(H6_BYTES + 1).read_to_end(&mut table)?;
    let coefficients = Coefficients::verify(H6_VERSION, &table)?;
    let files = KINDS
        .into_iter()
        .map(|k| object(kernels, k.file()))
        .collect::<Result<Vec<_>>>()?;
    let mut programs = Vec::new();
    for (kind, code) in KINDS.into_iter().zip(&files) {
        let program = checked(code, kind.file(), kind.spec())?;
        if !program.needs_h6() || !program.small_vlm() {
            return Err("HC kernels require H6 and small VLM".into());
        }
        programs.push(program);
    }
    // Exercise every model binding using validated router IDs. Only the injection matrices run here.
    let mut routes = [[0u32; 8]; 40];
    for (layer, route) in routes.iter_mut().enumerate() {
        *route = super::hot::selected(rows[format!("L{layer}_rlogit").as_str()])?;
    }
    let model_bytes = plan.storage.bytes();
    let capacity = model_bytes
        .checked_next_multiple_of(4096)
        .and_then(|n| n.checked_add(EXTERNAL))
        .ok_or("model size overflow")?;
    let (_exclusive, lease) = super::device::Lease::acquire()?;
    let mut session = DagSession::open(DagConfig {
        hbm_bytes: capacity,
        shared_bytes: 8 << 20,
    })?;
    lease.verify()?;
    // TODO(rusty-bends-overhaul): The model's relative offsets require one continuous live HBM segment.
    if session.hbm_max_alloc() < model_bytes {
        return Err("no contiguous HBM segment for model".into());
    }
    let model = session.alloc_hbm(model_bytes)?;
    let external = session.alloc_hbm(EXTERNAL)?;
    let sram = session.alloc_sram(SRAM_BYTES)?;
    if sram.span() != Arena::sram(SRAM_BYTES)?.backing() {
        return Err("unexpected SRAM mapping".into());
    }
    let bindings = plan.bind_storage(model.span())?;
    let bf16 = bindings.matrices(&routes)?.len();
    let mut fp32 = 0;
    for name in plan.attention.keys() {
        fp32 += bindings.attention(name)?.len();
    }
    if (bf16, fp32) != (1427, 50) {
        return Err("incomplete model bindings".into());
    }
    let l = layout(plan, replay.scratch, external.span())?;
    let mut input = vec![POISON; EXTERNAL as usize];
    let mut expected = vec![POISON; replay.scratch.bytes() as usize];
    let mut words = 0;
    for (name, &span) in &l.spans {
        if plan.hot.contains_key(name) {
            continue;
        }
        let value = rows
            .get(name.as_str())
            .ok_or_else(|| format!("missing HC capture {name}"))?;
        if value.len() as u64 != span.bytes() {
            return Err(format!("bad capture length {name}").into());
        }
        if l.writers.contains_key(name) {
            expected[view(replay.scratch, span)?].copy_from_slice(value);
            words += value.len() / 2;
        } else {
            input[view(external.span(), span)?].copy_from_slice(value);
        }
    }
    if words != 1_509_696 {
        return Err("incomplete HC outputs".into());
    }
    let mut poison = expected.clone();
    for name in l.writers.keys() {
        for x in &mut poison[view(replay.scratch, l.spans[name])?] {
            *x = !*x;
        }
    }
    let scratch = view(sram.span(), replay.scratch)?;
    replay.sram[scratch.clone()].copy_from_slice(&poison);
    let start = Instant::now();
    session.install_h6(&coefficients)?;
    let setup = start.elapsed();
    let mut staged = Vec::new();
    for p in &programs {
        staged.push(session.stage_kernel(p)?);
    }
    for (dst, data) in [(sram, &replay.sram), (external, &input)] {
        session.upload(dst, data)?;
        if session.download(dst)? != *data {
            return Err("HC upload mismatch".into());
        }
    }
    // Edges crossing a group boundary rely on the preceding synchronous drain.
    let mut graphs = Vec::new();
    let mut counts = [0, 0];
    for (group, chunk) in l.steps.chunks(GROUP).enumerate() {
        lease.verify()?;
        let graph = session.prepare(|b| {
            let mut jobs = Vec::new();
            for (i, step) in chunk.iter().enumerate() {
                let op = match step {
                    Step::Inject(t) => {
                        let mut t = (*t).clone();
                        t.input = l.spans[&t.source];
                        t.output = l.spans[&t.destination];
                        Operation::Gemm(t.bind(l.spans[&t.weight], None)?)
                    }
                    Step::Kernel(n) => {
                        let k = n.kind as usize;
                        let tensors = n
                            .fields
                            .iter()
                            .zip(n.kind.dims())
                            .map(|(name, d)| Tensor::dense(l.spans[name], d))
                            .collect::<std::result::Result<Vec<_>, _>>()?;
                        let launch = b.tpc_launch(
                            staged[k],
                            &programs[k],
                            &tensors,
                            n.kind.scalars(),
                            n.kind.space(),
                            Cache::Prefetch,
                        )?;
                        if !launch.small_vlm() {
                            return Err("HC launch requires small VLM".into());
                        }
                        Operation::Tpc(launch)
                    }
                };
                jobs.push(Job {
                    op,
                    after: l.edges[group * GROUP + i].clone(),
                });
            }
            Ok(jobs)
        })?;
        for (total, c) in counts.iter_mut().zip(graph.counters()) {
            *total += c;
        }
        graphs.push(graph);
    }
    if counts != [160, 3960] {
        return Err("unexpected HC producer signals".into());
    }
    let increments = graphs
        .iter()
        .map(|g| u64::from(g.increments()))
        .sum::<u64>();
    let mut elapsed = [std::time::Duration::ZERO; TRIALS];
    let mut drain = elapsed;
    for trial in 0..=TRIALS {
        lease.verify()?;
        session.upload_range(sram, scratch.start as u64, &poison)?;
        let before = session.completions();
        let mut interval = std::time::Duration::ZERO;
        let start = Instant::now();
        for graph in &graphs {
            interval += session.run(graph)?.submit_to_drain;
        }
        let time = start.elapsed();
        if session.completions()
            != [
                before[0].checked_add(increments).ok_or("credit overflow")?,
                before[1],
                before[2],
            ]
        {
            return Err("unexpected transfers or completion counts in HC graph".into());
        }
        let actual = session.download_range(sram, scratch.start as u64, replay.scratch.bytes())?;
        if actual != expected {
            for name in l.writers.keys() {
                let r = view(replay.scratch, l.spans[name])?;
                if actual[r.clone()] != expected[r] {
                    return Err(format!("HC output mismatch {name}").into());
                }
            }
            return Err("HC guard mismatch".into());
        }
        if trial > 0 {
            elapsed[trial - 1] = time;
            drain[trial - 1] = interval;
        }
    }
    replay.sram[scratch].copy_from_slice(&expected);
    if session.download(sram)? != replay.sram || session.download(external)? != input {
        return Err("HC immutable data changed".into());
    }
    for graph in graphs {
        session.verify_program(&graph)?;
        session.release(graph)?;
    }
    session.close()?;
    elapsed.sort_unstable();
    drain.sort_unstable();
    println!("PASS {model_bytes} bytes bound, {bf16} BF16 and {fp32} FP32 products addressed, H6 setup {:.3} ms",setup.as_secs_f64()*1e3);
    println!("PASS {} nodes, {words} exact BF16 results per run, commands, guards and resident weights intact",l.steps.len());
    println!(
        "{TRIALS} trials, median host {:.3} us, summed submit-to-drain {:.3} us",
        elapsed[TRIALS / 2].as_secs_f64() * 1e6,
        drain[TRIALS / 2].as_secs_f64() * 1e6
    );
    Ok(())
}

pub(super) mod rows;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn residuals_and_injection_outputs_stay_in_sram() {
        let p = DecodePlan::build(&crate::engine::qwen4::tests::spec_35b()).unwrap();
        let scratch = Arena::sram(SRAM_BYTES)
            .unwrap()
            .scratch(p.scratch_bytes, CACHE_LINE)
            .unwrap();
        let external = Arena::hbm(0x1001_6000_0000_0000, EXTERNAL)
            .unwrap()
            .backing();
        let l = layout(&p, scratch, external).unwrap();
        assert_eq!(l.writers.len(), 325);
        for k in KINDS {
            let image = g2cf_exec::kernel::Kernel::binary(&[0; 32]).unwrap();
            assert!(k.spec().authenticate(image).is_err());
        }
        assert!(layout(&p, scratch.subspan(0, 4096).unwrap(), external).is_err());
        assert!(layout(&p, scratch, external.subspan(0, 4096).unwrap()).is_err());
        for (i, step) in l.steps.iter().enumerate() {
            for name in step.outputs() {
                assert!(scratch.contains(l.spans[name]));
            }
            for name in step.inputs() {
                if let Some(&j) = l.writers.get(name) {
                    assert!(j < i);
                    if i / GROUP == j / GROUP {
                        assert!(l.edges[i].contains(&(j % GROUP)));
                    }
                }
            }
            if let Step::Kernel(n) = step {
                let args = n
                    .fields
                    .iter()
                    .zip(n.kind.dims())
                    .map(|(name, d)| Tensor::dense(l.spans[name], d).unwrap())
                    .collect::<Vec<_>>();
                let check = n.kind.spec().validate;
                check(&args, n.kind.scalars(), &n.kind.space()).unwrap();
                assert!(check(&args, &[], &n.kind.space()).is_err());
                assert!(check(&args, n.kind.scalars(), &ONE).is_err());
                assert!(check(&args[1..], n.kind.scalars(), &n.kind.space()).is_err());
                let mut wrong = args.clone();
                wrong[0].stride[0] = 2;
                assert!(check(&wrong, n.kind.scalars(), &n.kind.space()).is_err());
            }
        }
    }
    #[test]
    fn capture_covers_both_outputs_and_never_saves_norm_weights() {
        let schema =
            super::super::hot::Schema::new(&crate::engine::qwen4::tests::spec_35b()).unwrap();
        for name in ["L0_R_out", "L1_ple_qn", "L39_r_mid", "F_xn", "F_mixed"] {
            assert!(schema.fields.contains_key(name));
        }
        assert!(!schema.fields.contains_key("L1_ple_nq_w"));
        assert!(!schema.fields.contains_key("F_hc_norm_w"));
    }
}
