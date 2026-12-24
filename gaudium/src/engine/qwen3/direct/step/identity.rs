//! The programs of the 27B checkpoint, call by call, against a fingerprint of each in
//! `identity.txt`: a change made for another checkpoint of the family leaves every address,
//! descriptor, kernel, grid and scalar of this one as it was. No kernel object is read.
//!
//! After a deliberate change of these programs (or of the SDK's descriptor types) the failing
//! test prints the new lines for `identity.txt`.
use super::*;
use crate::engine::qwen3::direct::{
    commands::{Attention, Forms, Profile},
    graphs_at,
    layout::{Layout, Local, Views},
    plan_context, program_context, sampler, seed_graphs,
    tests::model,
    KV_CHUNK, LONG,
};
use g2cf_exec::arena::{Arena, SRAM_BYTES};
use std::fmt::Write;

/// FNV-1a, 128 bits.
struct Print(u128);
impl Write for Print {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        for b in s.bytes() {
            self.0 = (self.0 ^ u128::from(b)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        }
        Ok(())
    }
}
fn print(f: impl FnOnce(&mut Print) -> Result<()>) -> Result<String> {
    let mut p = Print(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d);
    f(&mut p)?;
    Ok(format!("{:032x}", p.0))
}

impl Section {
    /// Everything of a section that reaches the card, with its programs by their contracts.
    pub(super) fn print(&self, lib: &Library, out: &mut impl Write) -> std::fmt::Result {
        write!(out, "[{} {:?} {} {:?} {:?} {:?} {}", self.name, self.order.runs, self.order.halves, self.edges, self.reuse, self.cost, self.list)?;
        for c in &self.calls {
            match c {
                Call::Project(Operation::Gemm(g)) => write!(out, " {g:?}")?,
                Call::Project(Operation::Fp32(g)) => write!(out, " {g:?}")?,
                // (a product of the ordinary type reads as it did before the SDK had the strict one)
                Call::Project(Operation::DenseF32(g)) => write!(out, " {}", format!("{g:?}").replace(", strict: false", ""))?,
                Call::Project(_) => return Err(std::fmt::Error),
                Call::Cast(lanes, grid, io) => write!(out, " cast {lanes} {grid:?} {io:?}")?,
                Call::Expert(slot, io, scalars) => {
                    let (p, words) = &lib.texts.pinned[*slot];
                    write!(out, " {} {:?} {words:?} {scalars:?} {io:?}", p.file, p.space)?;
                }
                Call::Routed(train, n) => write!(out, " {train:?} {n}")?,
                Call::Waiting(_) => return Err(std::fmt::Error),
                Call::Kernel(slot, io) => {
                    let p = &lib.texts.programs[*slot];
                    // (the text fixes the operand kinds and the views the shapes)
                    let text = u128::from_le_bytes(p.spec.text_sha384[..16].try_into().unwrap());
                    write!(out, " {} {text:x} {:?} {:?}", p.file, p.sig.space, p.sig.scalars)?;
                    for t in io {
                        write!(out, " {:x}+{:x}{:?}{:?}", t.buffer.address(), t.buffer.bytes(), t.size, t.stride)?;
                    }
                }
            }
        }
        write!(out, "]")
    }
}

const SLAB: u64 = 0x1001_6000_8000_0000;

/// One line per program set of one load.
fn load(out: &mut Vec<String>, fp8: bool, kv8: bool, seed: bool, ctx: u64) -> Result<()> {
    let (s, mut d) = model(fp8);
    plan_context(&mut d, ctx)?;
    let program = program_context(ctx);
    let gs = if seed { seed_graphs(&s, program) } else { graphs_at(&s, &d, program) };
    let mut l = if seed {
        Layout::plan_seed_ctx(&gs, true, ctx, kv8)?
    } else {
        Layout::plan_ctx(&gs, true, ctx, kv8)?
    };
    l.split_k0 = true;
    let name = format!("{} {ctx}", load_name(fp8, kv8, seed));
    let mut line = |what: String, value: String| out.push(format!("{name} {what}: {value}"));
    line("layout".into(), print(|p| Ok(write!(p, "{l:?}")?))?);

    let slab = Arena::hbm(SLAB, l.bytes)?.backing();
    let native = Arena::hbm(slab.address() + l.bytes, chunk::storage(l.prompt_rows))?.backing();
    let mut lib = Library::new();
    lib.texts.unread = true;
    let dir = Path::new("");
    let sections = |p: &mut Print, lib: &Library, parts: &[Section]| -> Result<()> {
        for s in parts {
            s.print(lib, p)?;
        }
        Ok(())
    };
    if l.long() {
        let sram = Arena::sram(SRAM_BYTES)?.backing().subspan(14 << 20, pages::prob_sram(l.geom.heads()))?;
        let n = pages::values8_bytes(&l);
        let values8 = (n > 0 && fp8)
            .then(|| Arena::hbm(slab.address() + l.bytes.next_multiple_of(1 << 21), n))
            .transpose()?
            .map(|a| a.backing());
        let (prob, values8) = if l.half_attention() { (Some(sram), values8) } else { (None, None) };
        let all = Forms::all(l.paged_groups());
        for (what, forms) in [("all", all), ("few", Forms { tails: all.tails, ..Forms::NONE })] {
            let plan = pages::Plan::new(&l, slab, &mut lib, dir, prob, values8, forms)?;
            line(format!("pages {what}"), print(|p| plan.print(&lib, p))?);
        }
        if ctx != LONG {
            // (the other programs are those of the native positions, moved)
            return Ok(());
        }
        if l.half_attention() && l.paired() {
            let mut v = l.bind(slab, 512, false)?;
            v.pair = true;
            for v in [v, Views { odd: true, ..v }] {
                let glue = pages::glue(&l, v, &mut lib, dir, prob, values8)?;
                let value = print(|p| {
                    for (layer, g) in glue {
                        write!(p, "{layer}")?;
                        let (calls, cost) = g.query.into_iter().chain(g.fold).unzip();
                        let s = Section { order: GateOrder::default(), name: String::new(), calls, edges: vec![], reuse: vec![], cost, list: false, pass: None };
                        s.print(&lib, p)?;
                    }
                    Ok(())
                })?;
                line(format!("glue {}", u8::from(v.odd)), value);
            }
        }
    }
    for t in [1, 8, 16] {
        let parts = lower(&sampler::graph(t, l.geom.vocab), l.bind(slab, t, false)?, &mut lib, dir, false)?;
        line(format!("sampler T{t}"), print(|p| sections(p, &lib, &parts))?);
    }
    for (t, g) in &gs {
        let t = *t;
        let mut views = vec![];
        for odd in [false, true] {
            let v = l.bind(slab, t, odd)?;
            views.push(v);
            if t <= 16 {
                if !l.long() {
                    views.extend([Attention::Early, Attention::K1, Attention::K2, Attention::K3].map(|attention| Views { attention, ..v }));
                }
                if t > 1 && !seed {
                    views.push(Views { shortlist: true, ..v });
                }
                continue;
            }
            views.push(Views { native: Some(native), ..v });
            if t == 256 || (t < 256 && !l.long()) {
                views.push(Views { native: Some(native), attention: Attention::Early, ..v });
            }
            if t == 256 {
                views.push(Views { native: Some(native), pair: true, attention: Attention::K2, ..v });
            }
            if t >= 256 && l.long() {
                let mut memory = Arena::sram(SRAM_BYTES)?;
                let bank = memory.persistent(Local::bytes(fp8, l.half_attention()), 128)?;
                let local = Some(Local::new(bank, fp8, l.half_attention(), &l.geom)?.rows(t)?);
                views.push(Views { native: Some(native), local, ..v });
                if t == 512 && l.paired() {
                    views.push(Views { native: Some(native), local: local.filter(|_| !odd), pair: true, ..v });
                }
            }
        }
        let value = print(|p| {
            for v in views {
                // (images only cut the embedding off, the same in every view)
                let parts = lower(g, v, &mut lib, dir, v.odd);
                // only a recurrence of 512 rows without its workspace has no program
                assert_eq!(parts.is_ok(), t < 512 || v.native.is_some(), "{name} T{t} {:?}: {:?}", v.attention, parts.as_ref().err());
                match parts {
                    Ok(parts) => sections(p, &lib, &parts)?,
                    Err(e) => write!(p, "{e}")?,
                }
            }
            Ok(())
        })?;
        line(format!("T{t}"), value);
    }
    Ok(())
}

/// The lines of `part` of `identity.txt` are exactly `now`.
fn compare(part: &str, now: &[String]) {
    let kept: Vec<_> = include_str!("identity.txt").lines().filter(|l| l.starts_with(part)).collect();
    let changed: Vec<_> = now.iter().filter(|l| !kept.contains(&l.as_str())).collect();
    assert!(
        changed.is_empty() && kept.len() == now.len(),
        "the programs of {part} changed ({} lines kept, {} now):\n{}",
        kept.len(),
        now.len(),
        changed.iter().map(|l| l.as_str()).collect::<Vec<_>>().join("\n")
    );
}

/// The name of a load, the start of its lines.
fn load_name(fp8: bool, kv8: bool, seed: bool) -> String {
    format!("{}{} {}", if fp8 { "fp8" } else { "bf16" }, if kv8 { "+kv8" } else { "" }, if seed { "seed" } else { "dspine" })
}

fn unchanged(fp8: bool, kv8: bool, seed: bool) -> Result<()> {
    let mut now = vec![];
    for ctx in [KV_CHUNK, LONG, 131_072] {
        if !(kv8 && ctx == KV_CHUNK) {
            load(&mut now, fp8, kv8, seed, ctx)?;
        }
    }
    compare(&format!("{} ", load_name(fp8, kv8, seed)), &now);
    Ok(())
}

macro_rules! unchanged {
    ($($name:ident($fp8:expr, $kv8:expr, $seed:expr);)*) => {$(
        #[test]
        fn $name() -> Result<()> {
            unchanged($fp8, $kv8, $seed)
        }
    )*};
}
unchanged! {
    bf16_programs_are_unchanged(false, false, false);
    bf16_seed_programs_are_unchanged(false, false, true);
    bf16_programs_over_fp8_kv_are_unchanged(false, true, false);
    bf16_seed_programs_over_fp8_kv_are_unchanged(false, true, true);
    fp8_programs_are_unchanged(true, false, false);
    fp8_seed_programs_are_unchanged(true, false, true);
    fp8_programs_over_fp8_kv_are_unchanged(true, true, false);
    fp8_seed_programs_over_fp8_kv_are_unchanged(true, true, true);
}

#[test]
fn command_sets_are_unchanged() -> Result<()> {
    let mut now = vec![];
    for (fp8, kv8, tall) in [(false, false, false), (false, false, true), (true, false, true), (false, true, false), (false, true, true), (true, true, true)] {
        let value = print(|p| {
            for (prefix, images, encoder, groups) in [false, true].into_iter().flat_map(|prefix| {
                [(false, None), (true, None), (true, Some((32, 4096)))]
                    .into_iter()
                    .flat_map(move |(images, e)| [0, 3, 8, 16, 61].map(|groups| (prefix, images, e, groups)))
            }) {
                let profile = Profile { fp8, kv8, tall, prefix, images, encoder, park: 17, lanes: None, drafter: 0, counted: None, steer: false };
                match profile.for_context(groups) {
                    Ok(sets) => write!(p, "{sets:?}")?,
                    Err(e) => write!(p, "{e}")?,
                }
            }
            Ok(())
        })?;
        now.push(format!("commands {fp8} {kv8} {tall}: {value}"));
    }
    compare("commands ", &now);
    Ok(())
}
