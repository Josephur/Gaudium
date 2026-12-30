//! `--nic-selftest`: the engine's firmware on the NIC cores, checked on the card against the
//! engine's own model of it, at the shapes of a real model. No model is loaded.
//!
//! The mode opens the device, puts test data in device memory, and asks the two cores with a
//! role for what the features ask them: summaries of key chunks (two-byte, one-byte and packed
//! 8-bit rows, of 256 positions and of the longest summaries; one chunk laid across the end of an
//! address window), scores of query rows against the summaries, and probe products of
//! hidden-state rows. Every summary byte, score and product must equal the model's
//! ([`super::twin`]). It prints the cycles each request took on
//! its core (976 MHz), which is what the features' time on a core is made of.

use std::sync::Arc;

use super::cores::CoreLink;
use super::layout as fw;
use super::twin::{self, KeyRun, RadarShape, Summary};
use super::wire::{self, Piece, ProbeSetup, RadarSetup, WatchdogSetup};
use crate::fp8::{e4m3_to_f32, f32_to_bf16_rne};
use crate::synapse::device::HpuDevice;
use crate::synapse::ffi::SynapseApi;
use crate::decisions::{self as v, HbmCat};

/// The command-line mode.
pub const FLAG: &str = "--nic-selftest";

/// A NIC core's clock: TIMER0 counts per second (measured on the card).
pub const CORE_HZ: f64 = 976.0e6;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A value of ordinary size, now and then a small or a large one.
    fn value(&mut self) -> f32 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
        let x = (u - 0.5) * 6.0;
        match self.next() % 16 {
            0 => x * 0.01,
            1 => x * 40.0,
            _ => x,
        }
    }
    fn bf16(&mut self, n: usize) -> Vec<u8> {
        (0..n).flat_map(|_| f32_to_bf16_rne(self.value()).to_le_bytes()).collect()
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 32) as u8).collect()
    }
}

fn ms(cycles: u32) -> f64 {
    f64::from(cycles) / CORE_HZ * 1e3
}

/// The value of each `fp8_143` code as the radar's fixed-point integer (2^-9 units).
pub fn fp8_lut() -> Vec<i32> {
    (0..=255u8)
        .map(|c| {
            let x = e4m3_to_f32(c);
            if x.is_finite() {
                (f64::from(x) * 512.0).round() as i32
            } else {
                0
            }
        })
        .collect()
}

/// How a test's key rows are stored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Keys {
    Bf16,
    OneByte,
    /// Signed codes in an order of the test's, and a BF16 step per row.
    Packed,
}

/// Device memory as the checks use it: whole transfers to and from addresses inside the test's own buffers.
pub trait Memory {
    /// Asked before every request to a core, when the one before is done: an error ends the test there.
    fn may_go_on(&mut self) -> Result<(), String>;
    fn write(&mut self, bytes: &[u8], addr: u64) -> Result<(), String>;
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String>;
}

/// The buffers of the test, in the order of [`Places`]: a name and the bytes of each. The keys' arena is wide
/// enough to hold the end of an address window. `watchdog`: with the rows the watchdog's core scans.
pub fn buffers(watchdog: bool) -> [(&'static str, u64); 6] {
    [
        ("keys", 2 * fw::WIN_SPAN),
        ("summaries", v::nc_rows_bytes(fw::MAX_CHUNKS, v::rd_row_bytes(4, 256, fw::EXP_PAD))),
        ("queries", 4 * 6 * 16 * 256 * 2),
        ("weights", 8 * 5120),
        ("hidden rows", 32 * 5120 * 2),
        ("logits", if watchdog { v::nc_rows_bytes(WD_ROWS, v::nc_bf16_row(WD_ELEMS)) } else { 0 }),
    ]
}

/// The address of each of [`buffers`].
pub type Places = [u64; 6];

/// Device memory of the radar's checks: the keys' arena, the summary buffer and the query block.
#[derive(Clone, Copy)]
struct Room {
    arena: u64,
    arena_bytes: u64,
    sum_addr: u64,
    qb_addr: u64,
}

/// Checks summaries of `pos` positions and the scores against them. `full`: also the time of a
/// step's scores with every summary of the table present.
fn radar_pass(mem: &mut dyn Memory, core: &mut CoreLink, keys: Keys, pos: usize, full: bool, room: Room, rng: &mut Rng) -> Result<(), String> {
    let Room { arena, arena_bytes, sum_addr, qb_addr } = room;
    let (nkv, dh, gq, trows) = (4usize, 256usize, 6usize, 16usize);
    let packed = keys == Keys::Packed;
    let elem = if keys == Keys::OneByte { 1 } else { 2 };
    let name = format!("{}, {pos} positions", match keys {
        Keys::Bf16 => "bf16",
        Keys::OneByte => "one-byte",
        Keys::Packed => "packed 8-bit",
    });
    let shape = RadarShape {
        nkv,
        dh,
        elem,
        gq,
        k_base: 122,
        hx: vec![0, 1, -1, 2],
        lut: match keys {
            Keys::Bf16 => vec![0; 256],
            Keys::OneByte => fp8_lut(),
            // any order of the channels will do (an odd factor gives each a byte of its own)
            Keys::Packed => (0..256).map(|c| (c * 167 + 13) % 256).collect(),
        },
        pos: pos as u64,
        packed,
    };
    let setup = RadarSetup { shape: shape.clone(), cap: fw::MAX_CHUNKS, sum_addr };
    mem.may_go_on()?;
    setup.configure(core)?;
    let row1 = if packed { dh } else { dh * elem };
    let (head_bytes, step_bytes) = (pos * row1, if packed { 2 * pos } else { 0 });
    let gen = |rng: &mut Rng| if keys == Keys::Bf16 { rng.bf16(pos * dh) } else { rng.bytes(pos * dh) };
    let cut = |addr: u64, steps: u64, g: usize| {
        if packed {
            wire::packed_pieces(addr, steps, pos as u64, g as u64, dh as u64)
        } else {
            wire::pieces(addr, head_bytes as u64, g as u64, dh as u64, elem as u64)
        }
        .ok_or("a key run could not be cut into pieces")
    };
    // the runs lie one after the other from the arena's start (8 chunks of nkv heads), their
    // steps after them; one head's rows of chunk 1 lie across a window end behind those
    let (rows_end, steps_end) = (arena + 8 * (nkv * head_bytes) as u64, arena + 8 * (nkv * (head_bytes + step_bytes)) as u64);
    let edge = (steps_end + 300).next_multiple_of(fw::WIN_SPAN);
    if edge + head_bytes as u64 > arena + arena_bytes {
        return Err("the test arena holds no window end with room before it".into());
    }
    let mut sums: Vec<Summary> = Vec::new();
    let (mut at, mut steps_at) = (arena, rows_end);
    let (mut cyc, mut crossed) = (0u64, 0usize);
    for chunk in 0..8u64 {
        let mut list: Vec<Piece> = Vec::new();
        let mut data: Vec<(usize, usize, Vec<u8>, Vec<u8>)> = Vec::new();
        for g in 0..nkv {
            let bytes = gen(rng);
            let across = chunk == 1 && g == 2;
            let addr = if across { edge - 300 } else { at };
            if !across {
                at += head_bytes as u64;
            }
            mem.write(&bytes, addr).map_err(|e| format!("upload keys: {e}"))?;
            // a step is a 127th of the largest value of its row
            let steps: Vec<u8> = (0..step_bytes / 2).flat_map(|_| f32_to_bf16_rne(rng.value().abs() / 24.0).to_le_bytes()).collect();
            if packed {
                mem.write(&steps, steps_at).map_err(|e| format!("upload steps: {e}"))?;
            }
            let ps = cut(addr, steps_at, g)?;
            crossed += if across { ps.len() - 1 } else { 0 };
            // the model sees the same pieces
            let mut off = 0usize;
            for p in &ps {
                let n = if packed { p.elems as usize } else { p.elems as usize * elem };
                let own = if packed { 2 * (off / dh)..2 * (off + n).div_ceil(dh) } else { 0..0 };
                data.push((g, p.chan as usize, bytes[off..off + n].to_vec(), steps[own].to_vec()));
                off += n;
            }
            steps_at += step_bytes as u64;
            list.extend(ps);
        }
        mem.may_go_on()?;
        let ack = wire::radar_chunk(core, chunk, &list)?;
        cyc += u64::from(ack.value);
        let runs: Vec<KeyRun> = data.iter().map(|(head, chan, bytes, steps)| KeyRun { head: *head, chan: *chan, bytes, steps }).collect();
        let (want, sat) = shape.summarise(&runs);
        if ack.extra != sat {
            return Err(format!("{name} chunk {chunk}: the core counted {} saturated elements, the model {sat}", ack.extra));
        }
        // the row the core wrote, read back from device memory
        let mut row = vec![0u8; shape.row_bytes() as usize];
        mem.read(sum_addr + v::nc_row_off(chunk, shape.row_bytes()), &mut row)
            .map_err(|e| format!("read a summary back: {e}"))?;
        let got: Vec<i8> = row[..nkv * dh].iter().map(|&b| b as i8).collect();
        if got != want.row || row[nkv * dh..nkv * dh + nkv] != want.exps[..] {
            let first = got.iter().zip(&want.row).position(|(a, b)| a != b);
            return Err(format!(
                "{name} chunk {chunk}: the summary in device memory differs from the model (first byte {first:?}, exponents {:?} vs {:?})",
                &row[nkv * dh..nkv * dh + nkv],
                want.exps
            ));
        }
        sums.push(want);
    }
    if crossed != 1 {
        return Err(format!("{name}: the run across a window end was cut {crossed} times, expected once"));
    }
    println!(
        "NIC SELFTEST radar {name}: 8 summaries of {pos} positions x {nkv} heads x {dh} equal the model, one across a window end; {:.3} ms per summary",
        ms((cyc / 8) as u32)
    );
    // queries: every row of a 16-row step
    let qb = if elem == 2 { rng.bf16(nkv * gq * trows * dh) } else { rng.bytes(nkv * gq * trows * dh) };
    mem.write(&qb, qb_addr).map_err(|e| format!("upload queries: {e}"))?;
    for rows in [vec![0u32], vec![3, 7, 15], (0..16).collect::<Vec<u32>>()] {
        mem.may_go_on()?;
        let (got, gmax, ack) = wire::radar_score(core, qb_addr, trows as u64, &rows, 10)?;
        let list: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
        let cs: Vec<Option<&Summary>> = (0..10).map(|c| sums.get(c)).collect();
        let (want, wmax, _) = shape.score(&qb, trows, &list, &cs);
        if got != want || gmax != wmax {
            return Err(format!(
                "{name} scores of rows {rows:?}: the core says {got:?} (exponent {gmax}), the model {want:?} (exponent {wmax})"
            ));
        }
        println!(
            "NIC SELFTEST radar {name}: scores of 10 chunks for {} step rows equal the model (2 chunks without a summary marked); {:.3} ms",
            rows.len(),
            ms(ack.value)
        );
    }
    if !full {
        return Ok(());
    }
    // the cost at a full context: every summary present, 16 step rows
    let mut list = Vec::new();
    for g in 0..nkv {
        list.extend(cut(arena + (g * head_bytes) as u64, rows_end + (g * step_bytes) as u64, g)?);
    }
    let t0 = std::time::Instant::now();
    for chunk in 8..fw::MAX_CHUNKS {
        mem.may_go_on()?;
        wire::radar_chunk(core, chunk, &list)?;
    }
    let fill_s = t0.elapsed().as_secs_f64();
    let rows: Vec<u32> = (0..16).collect();
    mem.may_go_on()?;
    let (_, _, a16) = wire::radar_score(core, qb_addr, trows as u64, &rows, fw::MAX_CHUNKS)?;
    mem.may_go_on()?;
    let (_, _, a1) = wire::radar_score(core, qb_addr, trows as u64, &[15], fw::MAX_CHUNKS)?;
    println!(
        "NIC SELFTEST radar {name}: {} more summaries in {fill_s:.2} s ({:.3} ms each with the host round trip); scores of all {} chunks: {:.3} ms for 16 step rows, {:.3} ms for one; {} elements saturated in all",
        fw::MAX_CHUNKS - 8,
        fill_s * 1e3 / (fw::MAX_CHUNKS - 8) as f64,
        fw::MAX_CHUNKS,
        ms(a16.value),
        ms(a1.value),
        core.saturated()
    );
    Ok(())
}

fn probe_pass(mem: &mut dyn Memory, core: &mut CoreLink, w_addr: u64, tap_addr: u64, rng: &mut Rng) -> Result<(), String> {
    let (probes, hidden, trows, x_base) = (8u64, 5120u64, 32usize, 128);
    let weights: Vec<u8> = rng.bytes((probes * hidden) as usize);
    mem.write(&weights, w_addr).map_err(|e| format!("upload weights: {e}"))?;
    let stride = v::nc_bf16_row(hidden);
    let tap = rng.bf16(trows * hidden as usize);
    mem.write(&tap, tap_addr).map_err(|e| format!("upload hidden rows: {e}"))?;
    let setup = ProbeSetup { probes, hidden, x_base, w_addr };
    mem.may_go_on()?;
    setup.configure(core)?;
    let w: Vec<i8> = weights.iter().map(|&b| b as i8).collect();
    for rows in [vec![0u32], vec![31, 2, 17], (0..16).collect::<Vec<u32>>(), (0..32).collect::<Vec<u32>>()] {
        mem.may_go_on()?;
        let (got, ack) = setup.step(core, tap_addr, stride, &rows)?;
        let xr: Vec<&[u8]> = rows
            .iter()
            .map(|&r| {
                let at = v::nc_row_off(u64::from(r), stride) as usize;
                &tap[at..at + stride as usize]
            })
            .collect();
        let (want, sat) = twin::probe_products(&xr, &w, hidden as usize, x_base);
        if got != want || ack.extra != sat {
            return Err(format!(
                "probe products of rows {rows:?} differ from the model (saturated {} vs {sat}; first row {:?} vs {:?})",
                ack.extra,
                got.first(),
                want.first()
            ));
        }
        println!(
            "NIC SELFTEST probes: {} rows x {probes} probes of {hidden} equal the model; {:.3} ms ({:.1} us per row and probe)",
            rows.len(),
            ms(ack.value),
            ms(ack.value) * 1e3 / (rows.len() as f64 * probes as f64)
        );
    }
    Ok(())
}

/// The watchdog's rows: logits of the served models' vocabulary (248,320 BF16 elements), one row
/// clean, the others with a NaN or an infinity planted at one element; every scan is checked
/// against the model and timed.
const WD_ELEMS: u64 = 248_320;
const WD_ROWS: u64 = 16;

fn watchdog_pass(mem: &mut dyn Memory, core: &mut CoreLink, addr: u64, rng: &mut Rng) -> Result<(), String> {
    let stride = v::nc_bf16_row(WD_ELEMS);
    let setup = WatchdogSetup { elems: WD_ELEMS, stride };
    let mut buf = rng.bf16((WD_ROWS * WD_ELEMS) as usize);
    // the test data has no infinity or NaN of its own: keep only finite values
    for c in buf.chunks_mut(2) {
        if (u16::from_le_bytes([c[0], c[1]]) >> 7) & 0xff == 0xff {
            c[1] &= 0x80;
        }
    }
    let plant = [(3usize, 0usize, 0x7fc0u16), (5, 248_319, 0xff80), (5, 17, 0x7f80), (9, 124_161, 0xffff)];
    for &(r, e, bits) in &plant {
        let at = r * WD_ELEMS as usize * 2 + 2 * e;
        buf[at..at + 2].copy_from_slice(&bits.to_le_bytes());
    }
    mem.write(&buf, addr).map_err(|e| format!("upload the watchdog's rows: {e}"))?;
    mem.may_go_on()?;
    setup.configure(core)?;
    for rows in [vec![0u32], vec![3], vec![1, 2, 4], vec![5], (0..WD_ROWS as u32).collect::<Vec<_>>()] {
        mem.may_go_on()?;
        let (found, ack) = setup.scan(core, addr, &rows)?;
        let data: Vec<&[u8]> = rows.iter().map(|&r| &buf[(r as u64 * stride) as usize..((r as u64 * stride) + 2 * WD_ELEMS) as usize]).collect();
        let (bad, first) = twin::nonfinite(&data, WD_ELEMS as usize);
        if (found.bad, found.first) != (bad, first) {
            return Err(format!("watchdog scan of rows {rows:?}: {} non-finite, first {:?}; the model says {bad}, {first:?}", found.bad, found.first));
        }
        println!(
            "NIC SELFTEST watchdog: rows {rows:?} of {WD_ELEMS} elements: {} non-finite (equal to the model); {:.3} ms ({:.3} ms per row)",
            found.bad,
            ms(ack.value),
            ms(ack.value) / rows.len() as f64
        );
    }
    Ok(())
}

/// Every check, on the cores of an open device whose firmware answered in the roles asked here. `at`: where the
/// buffers of [`buffers`] lie. The caller stops the cores and closes the device, also behind an error.
// TODO(proof #1217): no request names an address outside the device range that the firmware accepts.
pub fn check(mem: &mut dyn Memory, at: &Places, radar: &mut CoreLink, probes: &mut CoreLink, watchdog: Option<&mut CoreLink>) -> Result<(), String> {
    let sizes = buffers(watchdog.is_some());
    for ((what, bytes), &addr) in sizes.iter().zip(at) {
        if *bytes > 0 && !wire::in_device_range(addr, *bytes) {
            return Err(format!("the buffer of the {what} at {addr:#x} is outside the device range the firmware accepts"));
        }
    }
    let &[arena, sum_addr, qb_addr, w_addr, tap_addr, wd_addr] = at;
    println!(
        "NIC SELFTEST: device open, firmware answering on ARC {} and {}{}",
        fw::ARC_RADAR,
        fw::ARC_PROBES,
        if watchdog.is_some() { format!(" and {}", fw::ARC_WATCHDOG) } else { String::new() }
    );
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let room = Room { arena, arena_bytes: sizes[0].1, sum_addr, qb_addr };
    let (wide, packed) = (fw::CAP_RADAR_WIDE, fw::CAP_RADAR_PACKED);
    for (keys, pos, full, needs) in [
        (Keys::Bf16, 256, true, 0),
        (Keys::OneByte, 256, true, 0),
        (Keys::Packed, 256, true, packed),
        (Keys::Bf16, 2048, false, wide),
        (Keys::OneByte, 4096, false, wide),
        (Keys::Packed, 4096, false, wide | packed),
    ] {
        if radar.caps() & needs != needs {
            println!("NIC SELFTEST radar: {pos} positions{} skipped (an older image)", if keys == Keys::Packed { " of packed rows" } else { "" });
            continue;
        }
        radar_pass(mem, radar, keys, pos, full, room, &mut rng)?;
    }
    probe_pass(mem, probes, w_addr, tap_addr, &mut rng)?;
    match watchdog {
        Some(core) => watchdog_pass(mem, core, wd_addr, &mut rng)?,
        None => println!("NIC SELFTEST watchdog: skipped (ARC {} does not answer with the watchdog role)", fw::ARC_WATCHDOG),
    }
    Ok(())
}

impl Memory for &HpuDevice {
    // (this session has no grant of its own to ask)
    fn may_go_on(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8], addr: u64) -> Result<(), String> {
        self.copy_h2d_sync(bytes, addr).map_err(|e| e.to_string())
    }
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        self.copy_d2h_sync(addr, out).map_err(|e| e.to_string())
    }
}

/// Runs the self-check through the vendor's runtime. Needs `--no-comm-layer --nic-firmware <image>` in front.
pub fn run() -> Result<(), String> {
    if super::start::started().is_none() {
        return Err(format!("{FLAG} needs {} <image> (and --no-comm-layer) before it", super::start::FLAG));
    }
    let api = Arc::new(SynapseApi::load_default().map_err(|e| e.to_string())?);
    let mut dev = HpuDevice::open_gaudi2(api).map_err(|e| e.to_string())?;
    let cores = dev.nic_cores().cloned().ok_or("the engine's firmware does not answer on the NIC cores")?;
    let (radar, probes) = match (cores.radar, cores.probes) {
        (Some(r), Some(p)) => (r, p),
        _ => return Err("one of the two cores with a role does not answer".into()),
    };
    // planned, then allocated
    let sizes = buffers(cores.watchdog.is_some());
    let planned = sizes.iter().map(|b| b.1).sum::<u64>() + 4096;
    dev.check_plan_fits(planned, 64 << 20).map_err(|e| e.to_string())?;
    let mut at: Places = [0; 6];
    for (addr, (what, bytes)) in at.iter_mut().zip(sizes) {
        if bytes > 0 {
            *addr = dev.dmalloc(bytes, HbmCat::CatOther, what).map_err(|e| e.to_string())?;
        }
    }
    dev.seal_with_shared_workspace(4096).map_err(|e| e.to_string())?;
    {
        let mut radar = radar.lock().map_err(|_| "radar core lock")?;
        let mut probes = probes.lock().map_err(|_| "probe core lock")?;
        let mut watchdog = cores.watchdog.as_ref().map(|w| w.lock().map_err(|_| "watchdog core lock")).transpose()?;
        check(&mut &dev, &at, &mut radar, &mut probes, watchdog.as_deref_mut())?;
    }
    drop(dev); // stops the cores (windows back), frees the buffers, releases the device
    println!("NIC SELFTEST PASS");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Memory of a session that was told to stop while the request number `left` ran.
    struct Stopped(usize);

    impl Memory for Stopped {
        fn may_go_on(&mut self) -> Result<(), String> {
            self.0 = self.0.checked_sub(1).ok_or("told to stop")?;
            Ok(())
        }
        fn write(&mut self, _: &[u8], _: u64) -> Result<(), String> {
            Ok(())
        }
        fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn no_core_gets_a_request_after_a_stop() {
        let mut words = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let before = words.clone();
        let mut core = crate::nic::cores::tests::fake(&mut words);
        let (mut mem, mut rng) = (Stopped(0), Rng(1));
        let room = Room { arena: 0, arena_bytes: 2 * fw::WIN_SPAN, sum_addr: 0, qb_addr: 0 };
        for keys in [Keys::Bf16, Keys::OneByte, Keys::Packed] {
            assert_eq!(radar_pass(&mut mem, &mut core, keys, 256, true, room, &mut rng).unwrap_err(), "told to stop");
        }
        assert_eq!(probe_pass(&mut mem, &mut core, 0, 0, &mut rng).unwrap_err(), "told to stop");
        assert_eq!(watchdog_pass(&mut mem, &mut core, 0, &mut rng).unwrap_err(), "told to stop");
        std::mem::forget(core);
        assert_eq!(words, before, "a request was written");
    }

    #[test]
    fn every_request_asks_first_whether_to_go_on() {
        let source = include_str!("selftest.rs");
        let code = source.split_once("#[cfg(test)]").unwrap().0;
        let sends = ["setup.configure(core)", "wire::radar_chunk(core", "wire::radar_score(core", "setup.step(core", "setup.scan(core"];
        let lines: Vec<&str> = code.lines().collect();
        let sent: Vec<usize> = (0..lines.len()).filter(|&i| sends.iter().any(|s| lines[i].contains(s))).collect();
        assert_eq!(sent.len(), 10);
        for i in sent {
            assert_eq!(lines[i - 1].trim(), "mem.may_go_on()?;", "line {}: {}", i + 1, lines[i]);
        }
    }

    #[test]
    fn the_fp8_table_fits_the_firmware() {
        let lut = fp8_lut();
        assert_eq!(lut.len(), 256);
        assert!(lut.iter().all(|x| x.abs() < 1 << 20));
        // 1.0 and the largest finite value, in 2^-9 units
        assert!(lut.contains(&512) && lut.contains(&(240 * 512)) && lut.contains(&-(240 * 512)));
    }

    #[test]
    fn the_test_data_has_small_and_large_values() {
        let mut r = Rng(1);
        let v: Vec<f32> = (0..4096).map(|_| r.value()).collect();
        assert!(v.iter().any(|x| x.abs() > 20.0) && v.iter().any(|x| x.abs() < 0.01));
    }
}
