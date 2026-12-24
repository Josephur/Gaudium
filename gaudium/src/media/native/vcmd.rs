//! The command unit in front of each decoder core: command buffers, submission, completion.
//!
//! The kernel driver lets the process that holds the card map the command unit's register page
//! (evidence B, its source; A, done on the card). The decoder's own registers are reached through
//! the command buffer only. A command buffer writes registers, waits for the core's interrupt and
//! copies status registers to memory.

use std::sync::atomic::{fence, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::mem::{DmaBuf, Memory, Span};
use super::regs::Regs;
use super::thunk::Thunk;
use crate::synapse::hw_block::{map_hw_block, unmap_hw_block};

/// Command unit pages in the card's register space, by core number. The last two sit beside the
/// host interface.
const PAGES: [u64; 10] = [
    0x41e_0000, 0x41f_0000, 0x43e_0000, 0x43f_0000, 0x45e_0000, 0x45f_0000, 0x47e_0000, 0x47f_0000,
    0x4f0_0000, 0x4f1_0000,
];
const REGISTER_SPACE: u64 = 0x1000_007f_f800_0000;
const UNIT_ID: u32 = 0x4342;

// Command unit registers.
const EXEC_COUNT: usize = 3;
const EXEC_ADDR: usize = 4;
const STATE: usize = 15;
const CONTROL: usize = 16;
const IRQ_STATUS: usize = 17;
const IRQ_ENABLE: usize = 18;
const TIMEOUT: usize = 19;
const CMD_ADDR_LO: usize = 20;
const CMD_ADDR_HI: usize = 21;
const CMD_LEN: usize = 22;
const READY_COUNT: usize = 24;
const IRQ_GATE: usize = 25;
const CMD_ID: usize = 26;

const START: u32 = 1;
const STATE_MASK: u32 = 7;
const IDLE: u32 = 0;
const PENDING: u32 = 3;
/// Every interrupt except the unit's own time limit. The kernel driver resets the whole card when
/// that one fires, so the limit stays off and the host keeps the time.
const IRQS: u32 = 0x7f & !(1 << 2);

const JUMP: u32 = 0x19 << 27;
const JUMP_IRQ: u32 = 1 << 25;
const JUMP_READY: u32 = 1 << 26;

// Register pages as a command buffer sees them.
const DECODER: u32 = 0x1000;
const CACHE: u32 = 0x2000;

/// Bytes of one core's command buffer and of its status area.
const CMD_BYTES: usize = 8192;
/// Two command buffers in turn: the unit rests on the jump that ends the last one, and is sent on
/// by patching that jump, so the buffer after it needs its own memory.
const SLOTS: usize = 2;
const STATUS: usize = SLOTS * CMD_BYTES;
const STATUS_BYTES: usize = 1024;
/// Status words: a copy of the command unit's registers, then the decoder's.
const UNIT_WORDS: u32 = 27;
const DEC_STATUS: usize = 256;

/// A command buffer under construction.
struct Cmd {
    w: Vec<u32>,
}

impl Cmd {
    fn pad(&mut self) {
        if self.w.len() % 2 == 1 {
            self.w.push(0);
        }
    }

    // TODO(rusty-bends-overhaul): every packet writes only registers inside the page it names, and
    // is a whole number of 8-byte units long.
    fn write(&mut self, page: u32, reg: usize, v: &[u32]) {
        assert!(!v.is_empty() && v.len() < 1024 && reg + v.len() <= 1024);
        self.w.push(1 << 27 | (v.len() as u32) << 16 | (page + 4 * reg as u32));
        self.w.extend_from_slice(v);
        self.pad();
    }

    fn read(&mut self, page: u32, reg: usize, n: u32, to: Span) {
        assert!(to.len() == 4 * n as usize && reg + n as usize <= 1024);
        self.w.push(0x16 << 27 | n << 16 | (page + 4 * reg as u32));
        self.w.extend([to.va() as u32, (to.va() >> 32) as u32, 0]);
    }

    fn stall(&mut self, irqs: u32) {
        self.w.extend([9 << 27 | irqs, 0]);
    }

    /// Ends the buffer: interrupt, and rest here until the next submission patches this packet.
    fn finish(&mut self, id: u32) {
        self.w.extend([JUMP | JUMP_IRQ, 0, 0, id]);
    }
}

/// Set-up of the write packer, which joins the small writes of a reference frame into long ones.
pub(super) struct Packer {
    /// Rows of 8x8 blocks.
    pub rows: u32,
    /// Luma and chroma. A stride of zero leaves one out.
    pub lines: [PackedPlane; 2],
}

pub(super) struct PackedPlane {
    pub at: Span,
    /// Bytes of one line of 4x4 tiles.
    pub stride: u32,
    /// Measured with each codec's streams.
    pub wait: u32,
}

/// What a decoder core reported when it stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Status {
    pub irq: u32,
    pub cycles: u32,
    pub location: u32,
}

impl Status {
    const READY: u32 = 1 << 12;
    /// Abort, bus error, input ran out, slice order, stream error, time limits.
    const BAD: u32 = 1 << 11 | 1 << 13 | 1 << 14 | 1 << 15 | 1 << 16 | 1 << 18 | 1 << 21;

    pub fn ok(self) -> bool {
        self.irq & Self::READY != 0 && self.irq & Self::BAD == 0
    }

    pub fn describe(self) -> String {
        let names = [
            (11, "aborted"),
            (13, "bus error"),
            (14, "input ended early"),
            (15, "slice order"),
            (16, "stream error"),
            (18, "time limit"),
            (21, "memory time limit"),
        ];
        let found: Vec<&str> = names.iter().filter(|(b, _)| self.irq >> b & 1 == 1).map(|&(_, n)| n).collect();
        let what = if found.is_empty() { "no picture".into() } else { found.join(", ") };
        format!("{what} (status {:#x}, block {}x{})", self.irq, self.location >> 16, self.location & 0xffff)
    }
}

/// One decoder core, used by one owner at a time.
pub(super) struct Core {
    thunk: Arc<Thunk>,
    index: u32,
    page: *mut u32,
    page_bytes: u64,
    mem: DmaBuf,
    id: u32,
    /// Buffers handed over since the unit started, as its own counter has them.
    sent: u32,
    /// Where the unit rests: the slot and the byte offset of its last jump packet.
    rest: Option<(usize, usize)>,
    dead: bool,
}

// SAFETY: the page and the buffer belong to this value alone.
unsafe impl Send for Core {}

impl Core {
    pub fn open(memory: &Arc<Memory>, index: u32) -> Result<Self, String> {
        let thunk = &memory.thunk;
        let addr = PAGES.get(index as usize).ok_or("no such decoder core")? + REGISTER_SPACE;
        let mem = DmaBuf::new(memory, STATUS + STATUS_BYTES)?;
        let (page, page_bytes) = map_hw_block(thunk.fd, addr, 4 * (CMD_ID as u64 + 1))?;
        let mut core = Self { thunk: Arc::clone(thunk), index, page, page_bytes, mem, id: 0, sent: 0, rest: None, dead: false };
        let unit = core.get(0);
        if unit >> 16 != UNIT_ID {
            return Err(format!("decoder core {index}: register page answers {unit:#x}"));
        }
        // A unit starts once after the card opens; from then on it goes from buffer to buffer.
        // One that rests in the middle of another owner's chain cannot be started again (tried
        // on the card: neither a reset nor an end packet brings it back).
        if core.get(STATE) & STATE_MASK != IDLE || core.get(READY_COUNT) != 0 {
            core.dead = true;
            return Err(format!("decoder core {index} was used since the card was opened (state {:#x})", core.get(STATE)));
        }
        core.put(CONTROL, 0);
        core.put(IRQ_STATUS, core.get(IRQ_STATUS));
        core.put(IRQ_ENABLE, IRQS);
        core.put(TIMEOUT, 0);
        core.put(IRQ_GATE, u32::MAX);
        Ok(core)
    }

    pub fn index(&self) -> u32 {
        self.index
    }

    fn get(&self, r: usize) -> u32 {
        assert!(r <= CMD_ID);
        // SAFETY: inside the mapped page, which is at least this long (checked by `open`).
        unsafe { self.page.add(r).read_volatile() }
    }

    fn put(&self, r: usize, v: u32) {
        assert!(r <= CMD_ID);
        // SAFETY: as `get`.
        unsafe { self.page.add(r).write_volatile(v) }
    }

    fn resting(&self) -> bool {
        matches!(self.get(STATE) & STATE_MASK, IDLE | PENDING)
    }

    /// Runs an empty command buffer: the command unit reports, the decoder is not touched.
    pub fn ping(&mut self) -> Result<(), String> {
        self.run(Cmd { w: Vec::new() }, Duration::from_millis(500))
    }

    /// Checks the start and the hand-over from one buffer to the next.
    pub fn self_test(&mut self) -> Result<(), String> {
        (0..3).try_for_each(|_| self.ping())
    }

    /// The decoder's words 50 to 57, which say what it was built with.
    pub fn features(&mut self) -> Result<[u32; 8], String> {
        let mut c = Cmd { w: Vec::new() };
        c.read(DECODER, 50, 8, self.mem.span(STATUS + DEC_STATUS, 32)?);
        self.run(c, Duration::from_millis(500))?;
        let b = &self.mem.bytes()[STATUS + DEC_STATUS..][..32];
        Ok(std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..][..4].try_into().unwrap())))
    }

    /// Decodes one picture.
    pub fn decode(&mut self, regs: &Regs, pack: Option<&Packer>) -> Result<Status, String> {
        let w = regs.words()?;
        let mut c = Cmd { w: Vec::with_capacity(700) };
        c.write(CACHE, 0x204 / 4, &[0x80, 9]);
        c.write(CACHE, 0x204 / 4, &[0x81]);
        if let Some(p) = pack {
            let mut ch = [0; 84];
            // No limit on the time that a write may wait for its neighbours.
            ch[0] = 0xff00_0000;
            for (k, line) in p.lines.iter().enumerate().filter(|(_, l)| l.stride != 0) {
                ch[4 + 5 * k..][..4].copy_from_slice(&[
                    line.at.va() as u32 | 0b1001,
                    (line.at.va() >> 32) as u32,
                    line.stride / 8 << 16,
                    line.wait << 16 | p.rows,
                ]);
            }
            c.write(CACHE, 0x24 / 4, &ch);
            c.write(CACHE, 0x20 / 4, &[1]);
        }
        c.write(DECODER, 2, &w[2..]);
        // The product word is read only; the second word starts the core, and must come last.
        c.write(DECODER, 0, &[0x8001_8000, 1]);
        c.stall(1 << 8);
        let s = |off: usize, n: usize| self.mem.span(STATUS + DEC_STATUS + off, 4 * n);
        c.read(DECODER, 1, 1, s(0, 1)?);
        c.read(DECODER, 62, 2, s(128, 2)?);
        c.write(CACHE, 0x204 / 4, &[0, 0]);
        if pack.is_some() {
            // Off, then wait until everything it holds is in memory.
            c.write(CACHE, 0x20 / 4, &[0]);
            c.stall(1 << 10);
            c.w.extend([0x1a << 27 | 2 << 25 | (CACHE + 0x2c), 0xf]);
        }
        self.run(c, Duration::from_secs(3))?;
        let word = |off: usize| {
            let at = STATUS + DEC_STATUS + off;
            u32::from_le_bytes(self.mem.bytes()[at..at + 4].try_into().unwrap())
        };
        Ok(Status { irq: word(0), location: word(128), cycles: word(132) })
    }

    // TODO(rusty-bends-overhaul): the core is resting before a submission, and is resting or marked
    // dead after it, on every way out.
    fn run(&mut self, mut c: Cmd, limit: Duration) -> Result<(), String> {
        if self.dead || self.thunk.is_lost() {
            return Err(format!("decoder core {} is out of use after an earlier failure", self.index));
        }
        self.id = if self.id >= 0xffff { 1 } else { self.id + 1 };
        c.read(0, 0, UNIT_WORDS, self.mem.span(STATUS, 4 * UNIT_WORDS as usize)?);
        c.finish(self.id);
        let bytes = 4 * c.w.len();
        if bytes > CMD_BYTES || bytes % 8 != 0 {
            return Err(format!("decoder command buffer of {bytes} bytes"));
        }
        if !self.resting() {
            return Err(format!("decoder core {} is busy (state {:#x})", self.index, self.get(STATE)));
        }
        let slot = self.rest.map_or(0, |(s, _)| (s + 1) % SLOTS);
        let at = self.mem.span(slot * CMD_BYTES, bytes)?.va();
        let mem = self.mem.bytes_mut();
        mem[STATUS..].fill(0);
        for (d, w) in mem[slot * CMD_BYTES..].chunks_exact_mut(4).zip(&c.w) {
            d.copy_from_slice(&w.to_le_bytes());
        }
        fence(Ordering::SeqCst);
        let (lo, hi, units) = (at as u32, (at >> 32) as u32, bytes as u32 / 8);
        self.sent = self.sent.wrapping_add(1);
        match self.rest.replace((slot, slot * CMD_BYTES + bytes - 16)) {
            None => {
                self.put(CMD_ADDR_LO, lo);
                self.put(CMD_ADDR_HI, hi);
                self.put(CMD_LEN, units);
                self.put(CMD_ID, self.id);
                self.put(EXEC_COUNT, 0);
                self.put(READY_COUNT, self.sent);
                fence(Ordering::SeqCst);
                self.put(CONTROL, START);
            }
            Some((_, jump)) => {
                let mem = self.mem.bytes_mut();
                for (k, w) in [(1, lo), (2, hi), (3, self.id)] {
                    mem[jump + 4 * k..][..4].copy_from_slice(&w.to_le_bytes());
                }
                fence(Ordering::SeqCst);
                mem[jump..][..4].copy_from_slice(&(JUMP | JUMP_READY | units).to_le_bytes());
                fence(Ordering::SeqCst);
                self.put(READY_COUNT, self.sent);
            }
        }
        let done = self.mem.bytes()[STATUS + 4 * CMD_ID..].as_ptr().cast::<u64>();
        let end = Instant::now() + limit;
        let result = loop {
            let left = end.saturating_duration_since(Instant::now()).as_micros() as u64;
            match self.thunk.wait(done, u64::from(self.id), self.index, left.min(200_000)) {
                Ok(true) => break Ok(()),
                Ok(false) if left > 0 && self.get(IRQ_STATUS) & IRQS & !(1 << 6) == 0 => {}
                Ok(false) => {
                    break Err(format!(
                        "decoder core {} did not finish: state {:#x}, interrupts {:#x}, stopped at {:#x}{:08x}",
                        self.index,
                        self.get(STATE),
                        self.get(IRQ_STATUS),
                        self.get(EXEC_ADDR + 1),
                        self.get(EXEC_ADDR),
                    ))
                }
                Err(e) => break Err(e),
            }
        };
        fence(Ordering::SeqCst);
        match result {
            // The unit goes to its pending state right after the last packet.
            Ok(()) if self.settle(Duration::from_millis(100)) => Ok(()),
            Ok(()) => Err(self.stop(format!("decoder core {} did not come to rest", self.index))),
            Err(e) => Err(self.stop(e)),
        }
    }

    fn settle(&self, limit: Duration) -> bool {
        let end = Instant::now() + limit;
        while !self.resting() {
            if Instant::now() > end {
                return false;
            }
            std::thread::sleep(Duration::from_micros(20));
        }
        true
    }

    /// Takes the core out of use after a failure. It may still be running, so nothing it can reach
    /// is unmapped from here on; closing the card stops it.
    fn stop(&mut self, why: String) -> String {
        self.put(CONTROL, 0);
        self.dead = true;
        self.thunk.set_lost();
        format!("{why}; the core is out of use until the card is opened again")
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        // The unit rests on its last jump packet; the kernel driver stops it when the card closes.
        // SAFETY: mapped by `open`; nothing uses the page after this.
        unsafe { unmap_hw_block(self.page, self.page_bytes) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_match_what_the_command_unit_took() {
        let mut c = Cmd { w: Vec::new() };
        c.write(DECODER, 0, &[0x8001_8000, 1]);
        assert_eq!(c.w, [0x0802_1000, 0x8001_8000, 1, 0]);
        c.w.clear();
        c.write(CACHE, 0x204 / 4, &[0x81]);
        assert_eq!(c.w, [0x0801_2204, 0x81]);
        c.w.clear();
        c.stall(1 << 8);
        c.finish(7);
        assert_eq!(c.w, [0x4800_0100, 0, 0xca00_0000, 0, 0, 7]);
    }

    #[test]
    fn only_a_clean_finished_picture_counts() {
        let s = |irq| Status { irq, cycles: 0, location: 0 };
        assert!(s(1 << 12).ok());
        assert!(!s(0).ok());
        for bad in [11, 13, 14, 15, 16, 18, 21] {
            assert!(!s(1 << 12 | 1 << bad).ok(), "bit {bad}");
        }
        assert!(s(1 << 16).describe().contains("stream error"));
    }
}
