//! One complete MME activation per submission. Scratch addresses are reused
//! in graph order. Each captured row is staged only after the preceding drain.
use super::super::{
    hot::{selected, Replay},
    mme_page,
};
use super::*;
use g2cf_exec::arena::CACHE_LINE;
const TRIALS: usize = 15;

fn range(base: Span, item: Span) -> Result<std::ops::Range<usize>> {
    if !base.contains(item) {
        return Err("projection outside SRAM".into());
    }
    let i = (item.address() - base.address()) as usize;
    Ok(i..i + item.bytes() as usize)
}

// TODO(rusty-bends-overhaul): Output tail padding is inside the scratch reservation and cannot overwrite the input.
fn padded(scratch: Span, output: Span, input: Span) -> Result<Span> {
    if !scratch.contains(output)
        || !scratch.contains(input)
        || !output.address().is_multiple_of(CACHE_LINE)
    {
        return Err("invalid hot projection scratch".into());
    }
    let span = scratch
        .subspan(
            output.address() - scratch.address(),
            output.bytes().next_multiple_of(CACHE_LINE),
        )
        .map_err(error)?;
    if span.overlaps(input) {
        return Err("overlapping projection buffers".into());
    }
    Ok(span)
}

pub(in super::super) fn run(mut replay: Replay<'_>) -> Result<()> {
    let mut dev = Device::open()?;
    let memory = dev.memory();
    let hbm = super::chain::allocate(&mut dev.ctx, Pool::Weights, replay.hbm.len() as u64, PAGE)?;
    if [memory.pages, memory.weights, memory.sram]
        .iter()
        .any(|&s| s.overlaps(hbm))
    {
        return Err("aliased HBM for resident projection replay".into());
    }
    let mut totals = [[Duration::ZERO; TRIALS]; 2];
    let mut counts = [0; 2];
    let mut routes = 0;
    let mut values = 0;
    super::chain::verified(&mut dev, memory.sram, &replay.sram)?;
    super::chain::verified(&mut dev, hbm, &replay.hbm)?;

    for (i, sample) in replay.samples.iter().enumerate() {
        let t = sample.tile;
        let bank = hbm.subspan(sample.offset, sample.size).map_err(error)?;
        let out = padded(replay.scratch, t.output, t.input)?;
        let input_range = range(memory.sram, t.input)?;
        let guard_range = range(memory.sram, out)?;
        let result_range = range(memory.sram, t.output)?;
        if sample.input.len() != input_range.len() || sample.expected.len() != result_range.len() {
            return Err("inconsistent hot activation length".into());
        }
        replay.sram[input_range].copy_from_slice(sample.input);
        replay.sram[result_range].copy_from_slice(sample.expected);
        let expected = &replay.sram[guard_range];
        let mut poison = expected.to_vec();
        for b in &mut poison[..sample.expected.len()] {
            *b = !*b;
        }
        super::chain::verified(&mut dev, t.input, sample.input)?;
        let mut commands = Vec::new();
        for (j, b) in std::iter::once(bank).chain(t.resident).enumerate() {
            let page = memory.pages.subspan(j as u64 * PAGE, PAGE).map_err(error)?;
            let gemm = t.bind(b, None)?;
            let (job, image) = mme_page(page, &gemm, dev.mme_signals())?;
            super::chain::verified(&mut dev, page, &image)?;
            commands.push((page, job, image));
        }
        // Only compare the projections with two distinct placements.
        let paired = commands.len() == 2;
        counts[usize::from(paired)] += 1;
        values += sample.expected.len() / 2;
        routes += usize::from(sample.ids.is_some()) * super::super::EXPERTS;
        for trial in 0..=if paired { TRIALS } else { 0 } {
            for offset in 0..commands.len() {
                let arm = (i + trial + offset) % commands.len();
                let (_, job, _) = &commands[arm];
                dev.upload(out, &poison)?;
                let elapsed = dev.queues[0].run(&mut dev.ctx, 1, |ccb, cg| {
                    ccb.compute(cg.index, cg, std::slice::from_ref(job))
                })?;
                let actual = dev.download(out)?;
                if actual != expected {
                    let pos = actual.iter().zip(expected).position(|(a, b)| a != b);
                    return Err(format!(
                        "{} arm {arm} trial {trial} output or tail differs at byte {pos:?}",
                        t.node
                    ));
                }
                if let Some(ids) = sample.ids {
                    if selected(&actual[..sample.expected.len()])?
                        .map(u32::to_le_bytes)
                        .concat()
                        != ids
                    {
                        return Err(format!("{} route selection differs", t.node));
                    }
                }
                if trial != 0 {
                    totals[arm][trial - 1] += elapsed;
                }
            }
        }
        for (page, _, image) in commands {
            if dev.transfer_from(page)? != image {
                return Err("projection program changed".into());
            }
        }
        // Detect stray writes before another layer reuses the same scratch.
        if dev.download(replay.scratch)? != replay.sram[range(memory.sram, replay.scratch)?] {
            return Err(format!("{} changed scratch outside its result", t.node));
        }
    }
    if dev.download(memory.sram)? != replay.sram || dev.transfer_from(hbm)? != replay.hbm {
        return Err("projection replay changed weights or guards".into());
    }
    dev.close()?;
    println!("PASS {} resident and {} HBM-only projections, {values} exact BF16 results and {routes} expert IDs, SRAM and HBM intact",counts[1],counts[0]);
    for (name, mut trials) in ["HBM", "SRAM"].into_iter().zip(totals) {
        trials.sort_unstable();
        println!(
            "{name} median sum of {} submit-to-drain intervals, {TRIALS} trials, {:.3} us",
            counts[1],
            trials[TRIALS / 2].as_secs_f64() * 1e6
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_result_padding_cannot_touch_an_input_or_escape_scratch() {
        let full = Arena::sram(SRAM_BYTES).unwrap().backing();
        let scratch = full.subspan(0, 3 * CACHE_LINE).unwrap();
        let result = scratch.subspan(0, 2).unwrap();
        let input = scratch.subspan(CACHE_LINE, CACHE_LINE).unwrap();
        assert_eq!(
            padded(scratch, result, input).unwrap(),
            scratch.subspan(0, CACHE_LINE).unwrap()
        );
        assert!(padded(scratch, result, scratch.subspan(2, 2).unwrap()).is_err());
        assert!(padded(scratch, scratch.subspan(2, 2).unwrap(), input).is_err());
        let short = scratch.subspan(0, 2 * CACHE_LINE + 2).unwrap();
        assert!(padded(short, short.subspan(2 * CACHE_LINE, 2).unwrap(), input).is_err());
    }
}
