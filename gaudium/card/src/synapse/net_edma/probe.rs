//! `--probe-park-copy`: checks the network DMA copies on the card before any model uses them.

use crate::synapse::comm_layer;

/// `gaudium --probe-park-copy [GiB]`: validates this transport on the card before any model
/// uses it, and measures it against ordinary device-to-device copies on the same ranges.
///
/// Every copy is checked: the destination region is filled with a marker first, and read back
/// whole afterwards, so a byte that was not copied, copied wrong or written outside a range
/// shows. The cases: the range sets of a parked prefix (128 runs of K/V rows and one state
/// extent, for three prefix lengths); word-aligned ranges at odd offsets and sizes; one range
/// larger than a command copies; and enough commands to wrap the command ring several times,
/// in many submissions and in one. Lines that start `PARKCOPY,` are a CSV of the timed copies.
pub fn probe(gib: u64) -> Result<(), String> {
    use crate::synapse::device::HpuDevice;
    use crate::synapse::ffi::SynapseApi;
    use crate::decisions::HbmCat;
    use std::sync::Arc;
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;
    let gib = gib.clamp(2, 8);
    let region = (gib << 30) / 2;
    let api = Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
    let mut dev =
        HpuDevice::open_gaudi2(Arc::clone(&api)).map_err(|e| format!("open Gaudi 2: {e}"))?;
    let (free, total) = dev.memory_info().map_err(|e| format!("memory info: {e}"))?;
    println!(
        "park-copy probe: {gib} GiB of device memory; card free {:.2} of {:.2} GiB; communication layer {}",
        free as f64 / (1u64 << 30) as f64,
        total as f64 / (1u64 << 30) as f64,
        if comm_layer::is_off() { "off" } else { "on" }
    );
    let base = dev
        .dmalloc(2 * region, HbmCat::CatScratch, "park_copy_probe")
        .map_err(|e| format!("allocate {gib} GiB of device memory: {e}"))?;
    dev.seal_with_shared_workspace(0)
        .map_err(|e| format!("seal: {e}"))?;
    let (src, dst) = (base, base + region);
    let edma = match dev.enable_net_edma(src, dst, true) {
        Ok(n) => {
            println!("network engines: in use, {n} completion signals per command");
            true
        }
        Err(e) => {
            println!("network engines: NOT in use ({e}); only ordinary copies are measured");
            false
        }
    };

    // the source: a pattern of every bit combination over the whole region used
    let used = (region - MIB).min(1280 * MIB);
    let chunk = 32 * MIB;
    let mut pattern = vec![0u8; used as usize];
    let mut x = 0x2545_f491_4f6c_dd1du64;
    for w in pattern.chunks_exact_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        w.copy_from_slice(&x.to_le_bytes());
    }
    let put = |dev: &HpuDevice, addr: u64, bytes: &[u8]| -> Result<(), String> {
        for (i, c) in bytes.chunks(chunk as usize).enumerate() {
            dev.copy_h2d_sync(c, addr + i as u64 * chunk)
                .map_err(|e| format!("write device memory: {e}"))?;
        }
        Ok(())
    };
    let get = |dev: &HpuDevice, addr: u64, bytes: &mut [u8]| -> Result<(), String> {
        for (i, c) in bytes.chunks_mut(chunk as usize).enumerate() {
            dev.copy_d2h_sync(addr + i as u64 * chunk, c)
                .map_err(|e| format!("read device memory: {e}"))?;
        }
        Ok(())
    };
    put(&dev, src, &pattern)?;
    const MARK: u8 = 0xa5;

    // one checked copy of `ranges` (offsets into the two regions), all inside `span` bytes
    let run = |dev: &mut HpuDevice,
                   name: &str,
                   ranges: &[(u64, u64, u64)],
                   span: u64,
                   use_edma: bool,
                   repeat: i64|
     -> Result<bool, String> {
        let mark = vec![MARK; span as usize];
        put(dev, dst, &mark)?;
        let abs: Vec<(u64, u64, u64)> = ranges.iter().map(|&(s, d, n)| (src + s, dst + d, n)).collect();
        let st = dev
            .hbm_copy(&abs, use_edma)
            .map_err(|e| format!("{name}: copy: {e}"))?;
        let mut want = mark;
        for &(s, d, n) in ranges {
            want[d as usize..(d + n) as usize].copy_from_slice(&pattern[s as usize..(s + n) as usize]);
        }
        let mut got = vec![0u8; span as usize];
        get(dev, dst, &mut got)?;
        if got != want {
            let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
            return Err(format!(
                "{name}: DATA WRONG by {} at destination offset {at} (repeat {repeat})",
                if st.edma { "edma" } else { "d2d" }
            ));
        }
        if repeat >= 0 {
            println!(
                "PARKCOPY,{name},{},{},{repeat},{},{:.6},{:.6},{:.6},{}",
                ranges.len(),
                st.bytes,
                if st.edma { "edma" } else { "d2d" },
                st.wall_s * 1e3,
                st.submit_s * 1e3,
                st.wait_s * 1e3,
                st.commands
            );
        }
        Ok(st.edma)
    };
    println!("PARKCOPY,case,ranges,bytes,repeat,transport,wall_ms,submit_ms,wait_ms,commands");

    // 1. the range sets of a parked prefix
    for rows in [512u64, 1024, 1536, 4096] {
        let mut ranges = Vec::new();
        let mut end = 0u64;
        for _ in 0..128 {
            ranges.push((end, end, rows * 512));
            end += rows * 512 + 4 * KIB;
        }
        ranges.push((end, end, 156_893_184));
        end += 156_893_184 + 4 * KIB;
        if end > used {
            continue;
        }
        for repeat in -2i64..12 {
            for arm in 0..2 {
                let use_edma = edma && (arm + repeat.rem_euclid(2)) % 2 == 0;
                if !edma && arm == 1 {
                    continue;
                }
                let went = run(&mut dev, &format!("prefix{rows}"), &ranges, end, use_edma, repeat)?;
                if use_edma && !went {
                    return Err("a copy asked for on the network engines went the ordinary way".into());
                }
            }
        }
    }
    if edma {
        // 2. word-aligned ranges at odd offsets and sizes (source and destination offsets differ)
        let mut ranges = Vec::new();
        let (mut s, mut d) = (4u64, 12u64);
        for k in 0..64u64 {
            let n = 4096 + 4 * (k * 37 % 1021);
            ranges.push((s, d, n));
            s += n + 4 * (1 + k % 5);
            d += n + 4 * (2 + k % 7);
        }
        run(&mut dev, "odd-offsets", &ranges, d.max(s) + 4 * KIB, true, 0)?;
        println!("odd offsets and sizes: 64 ranges right, nothing written between them");

        // 3. one range larger than a command copies
        if used >= 1024 * MIB + 8 * KIB {
            let n = 1024 * MIB + 4 * KIB;
            run(&mut dev, "over-1GiB", &[(0, 0, n)], n + 4 * KIB, true, 0)?;
            println!("one range of 1 GiB + 4 KiB: right (cut into commands)");
        }

        // 4. the command ring wraps: many submissions, then one copy of more commands than the
        //    ring holds
        let small: Vec<(u64, u64, u64)> = (0..129u64).map(|k| (k * 8 * KIB, k * 8 * KIB, 4 * KIB)).collect();
        let span = 129 * 8 * KIB;
        for i in 0..200 {
            run(&mut dev, "wrap-many", &small, span, true, if i % 50 == 0 { i } else { -1 })?;
        }
        println!("ring wrap: 200 submissions of 129 commands (25,800 commands, a ring of 8,192) right");
        let many: Vec<(u64, u64, u64)> = (0..20_000u64).map(|k| (k * 8 * KIB, k * 8 * KIB, 4 * KIB)).collect();
        if 20_000 * 8 * KIB <= used {
            run(&mut dev, "wrap-one", &many, 20_000 * 8 * KIB, true, 0)?;
            println!("ring wrap: one copy of 20,000 commands (three submissions) right");
        }
    }
    println!(
        "park-copy probe done; transport {}",
        match dev.net_edma_live_dead() {
            Some(why) => format!("DEAD WITH A COPY POSSIBLY RUNNING: {why}"),
            None if edma && dev.net_edma_usable() => "in use and idle".to_string(),
            None if edma => "out of use".to_string(),
            None => "not opened".to_string(),
        }
    );
    Ok(())
}
