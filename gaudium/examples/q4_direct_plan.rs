//! Build a Qwen4 decode plan using model metadata only.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "q4_direct_plan/trace.rs"]
mod trace;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use gaudium::engine::qwen4::direct::planner::DecodePlan;
    use gaudium::model_spec::ModelSpec;
    use std::collections::BTreeMap;
    let mut args = std::env::args_os().skip(1);
    let config = args
        .next()
        .ok_or("expected config.json and optional profile TSV")?;
    let trace = args.next();
    if args.next().is_some() {
        return Err("expected config.json and optional profile TSV".into());
    }
    let mut spec = ModelSpec::from_config_file(config)?;
    spec.moe_routed = true;
    let p = DecodePlan::build(&spec)?;
    println!(
        "Offline BF16 K=0, {} nodes, {} levels, {} logical views, {} scratch tensors",
        p.levels.iter().map(Vec::len).sum::<usize>()
            + p.views
            + p.tiles.iter().filter(|t| t.second.is_some()).count(),
        p.levels.len(),
        p.views,
        p.activations.len()
    );
    let mut groups = BTreeMap::new();
    for (name, span) in &p.hot {
        let group = if name.ends_with("_W_inj") {
            "HC injection"
        } else if name.ends_with("_W_ba") {
            "GDN BA"
        } else if name.ends_with("_W_router") {
            "router"
        } else {
            "norms and shared gates"
        };
        let e = groups.entry(group).or_insert((0, 0));
        e.0 += 1;
        e.1 += span.bytes();
    }
    for (name, (n, bytes)) in groups {
        println!("{name}: {n} tensors, {bytes} bytes");
    }
    println!(
        "Scratch {} bytes, free {} bytes",
        p.scratch_bytes, p.remaining
    );
    let mem = &p.storage;
    println!(
        "HBM data {} bytes, weights {}, KV {}, recurrent {} ({} pairs), step I/O {}",
        mem.bytes(),
        mem.weights,
        mem.kv,
        mem.recurrent,
        mem.state_pairs(),
        mem.step_io
    );
    println!("batch M K N transpose_B output total uncovered");
    for (s, count) in &p.shapes {
        println!(
            "{} {} {} {} {} {} {} {}",
            s.batch,
            s.m,
            s.k,
            s.n,
            s.transpose_b,
            s.output,
            count,
            p.unsupported.values().filter(|&v| v == s).count()
        );
    }
    println!(
        "{} tiles, {} routed",
        p.tiles.len(),
        p.tiles.iter().filter(|t| t.routed_slot.is_some()).count()
    );
    println!(
        "{} pairs",
        p.tiles.iter().filter(|t| t.second.is_some()).count()
    );
    println!(
        "{} attention nodes, {} FP32 products",
        p.attention.len(),
        p.attention.values().map(|a| a.shape.batch).sum::<u64>()
    );
    if let Err(reason) = p.require_complete() {
        println!("{reason}");
    }
    if let Some(path) = trace {
        trace::report(&p, std::path::Path::new(&path))?;
    }
    Ok(())
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    panic!("Direct-SCAL planning requires Linux x86-64");
}
