//! Native driver for the Gaudi 2 video decoder cores, on the kernel driver's interface alone.
//!
//! [`NativeVdec`] owns the cores of one open card. A [`NativeDecoder`] turns the packets of one
//! stream into frames. Every address a core gets comes from a checked span of memory that this
//! module mapped, and every submission ends with the core at rest or out of use.

pub(crate) mod bits;
pub(crate) mod h264;
pub(crate) mod h264_tables;
pub(crate) mod hevc;
pub(crate) mod jpeg;
pub mod loan;
mod mem;
pub(crate) mod picture;
mod regs;
mod thunk;
pub(crate) mod track;
mod vcmd;
mod vp9;
mod vp9_header;
mod vp9_probs;
mod vp9_tables;

use std::collections::VecDeque;
use std::ffi::c_int;
use std::os::fd::OwnedFd;
use std::sync::{Arc, Condvar, Mutex};

use self::mem::{DmaBuf, Memory, Span};
use self::picture::{Raster, Shape, Window, MAX_SIDE};
use self::regs::Regs;
use self::thunk::Thunk;
use self::vcmd::{Core, Packer};
pub(crate) use self::h264::refuse_cabac;
pub use self::h264::{check_h264, for_card as takes_h264};
pub use self::track::decode_track;
use super::{Colour, MediaCodec, MediaDecoder, MediaError, MediaFrame};

/// The most compressed bytes of one picture.
const MAX_STREAM: usize = 64 << 20;
/// Bytes past the end of a stream that a core may fetch.
const STREAM_PAD: usize = 512;

/// The decoder cores of one open card.
pub struct NativeVdec {
    mem: Arc<Memory>,
    idle: Mutex<Vec<Core>>,
    returned: Condvar,
    cores: usize,
}

/// A core on loan from [`NativeVdec`]; it goes back when this is dropped.
struct Loan<'a> {
    from: &'a NativeVdec,
    core: Option<Core>,
}

impl Drop for Loan<'_> {
    fn drop(&mut self) {
        if let Some(c) = self.core.take() {
            self.from.idle.lock().unwrap().push(c);
            self.from.returned.notify_one();
        }
    }
}

impl NativeVdec {
    /// Opens the card for decoding alone, with the cores of `mask`. The caller must hold the card.
    pub fn open(mask: u32) -> Result<Self, String> {
        Self::with(Thunk::open()?, mask)
    }

    /// Opens the card and leaves the cores to whoever borrows them from this process.
    pub fn open_idle() -> Result<impl Drop, String> {
        Thunk::open()
    }

    /// Uses a card this process has open. `fd` must stay open until this value and its decoders are
    /// gone.
    pub fn shared(fd: c_int, mask: u32) -> Result<Self, String> {
        Self::with(Thunk::shared(fd)?, mask)
    }

    fn with(thunk: Thunk, mask: u32) -> Result<Self, String> {
        let mem = Arc::new(Memory::new(thunk));
        let mut idle = Vec::new();
        for i in (0..32).filter(|i| mask >> i & 1 == 1) {
            idle.push(Core::open(&mem, i)?);
        }
        if idle.is_empty() {
            return Err("no decoder core is enabled".into());
        }
        Ok(Self { mem, cores: idle.len(), idle: Mutex::new(idle), returned: Condvar::new() })
    }

    /// Uses the open card that `fd`, a descriptor of its own, refers to.
    fn borrowed(fd: OwnedFd, mask: u32) -> Result<Self, String> {
        Self::with(Thunk::borrowed(fd)?, mask)
    }

    pub fn cores(&self) -> usize {
        self.cores
    }

    /// Whether a core did not stop. Nothing is decoded on this open card any more.
    pub fn failed(&self) -> bool {
        self.mem.thunk.is_lost()
    }

    fn core(&self) -> Result<Loan<'_>, String> {
        let mut idle = self.idle.lock().unwrap();
        loop {
            if let Some(core) = idle.pop() {
                return Ok(Loan { from: self, core: Some(core) });
            }
            idle = gaudium_both::threads::wait_for_signal(&self.returned, idle)
                .ok_or("decoder core wait stopped after a panic")?;
        }
    }

    /// What the first free core says it was built with (words 50 to 57 of its registers).
    pub fn features(&self) -> Result<[u32; 8], String> {
        self.core()?.core.as_mut().unwrap().features()
    }

    /// Runs empty command buffers on every core, one core after the other.
    pub fn check_cores(&self) -> Result<Vec<u32>, String> {
        let mut idle = self.idle.lock().unwrap();
        idle.iter_mut().map(|c| c.self_test().map(|()| c.index())).collect()
    }
}

/// The working memory of one stream, and the way to a core.
struct Host {
    dev: Arc<NativeVdec>,
    stream: Option<DmaBuf>,
    tables: Option<DmaBuf>,
    raster: Option<Raster>,
    edges: Option<DmaBuf>,
    /// Whether the caller will look at the picture that comes next.
    wanted: bool,
    /// The largest coded size, when the caller has one.
    most: Option<(u32, u32)>,
    pts: i64,
}

/// What the output unit writes, and what the samples mean.
struct Look {
    win: Window,
    depth: u32,
    grey: bool,
    colour: Colour,
}

/// Room for a codec's tables, and for the scaler table the output unit wants to be given even when
/// it does not scale.
const TABLE_ROOM: usize = 64 << 10;
const SCALER_ROOM: usize = 4096;

/// A picture that came out of a codec.
pub(crate) struct Coded<F = MediaFrame> {
    /// `None` when the stream says not to show it, or nobody looks at it.
    pub frame: Option<F>,
    /// Position in the order of showing, counted from the last picture that restarted it.
    pub order: i32,
    /// Everything before this picture is shown before it.
    pub first: bool,
    /// The count starts at this picture again: later ones compare with zero.
    pub restart_after: bool,
    /// How many pictures may wait for one that is shown earlier.
    pub reorder: usize,
}

impl Host {
    fn mem(&self) -> &Arc<Memory> {
        &self.dev.mem
    }

    /// Asked before the memory for pictures of a new size is taken.
    fn check_size(&self, s: &Shape, codec: &str, above: u32) -> Result<(), String> {
        s.check(codec, above, self.most)
    }

    /// Puts the units of one picture in memory, each behind a start code.
    fn stream<'a>(&mut self, units: impl Iterator<Item = &'a [u8]> + Clone) -> Result<Span, String> {
        const START: [u8; 4] = [0, 0, 0, 1];
        let len: usize = units.clone().map(|u| u.len() + START.len()).sum();
        let to = self.stream_room(len)?;
        let mut at = 0;
        for u in units {
            to[at..at + 4].copy_from_slice(&START);
            to[at + 4..at + 4 + u.len()].copy_from_slice(u);
            at += 4 + u.len();
        }
        self.stream.as_ref().unwrap().span(0, len)
    }

    /// The memory that the core reads the units from.
    fn sent(&self) -> &[u8] {
        self.stream.as_ref().map_or(&[], |b| b.bytes())
    }

    fn stream_room(&mut self, len: usize) -> Result<&mut [u8], String> {
        if len > MAX_STREAM {
            return Err(format!("a picture of {len} compressed bytes"));
        }
        if self.stream.as_ref().is_none_or(|b| b.len() < len + STREAM_PAD) {
            self.stream = None;
            self.stream = Some(DmaBuf::new(&self.dev.mem, (len + STREAM_PAD).next_multiple_of(1 << 20))?);
        }
        let b = self.stream.as_mut().unwrap().bytes_mut();
        b[len..len + STREAM_PAD].fill(0);
        Ok(b)
    }

    /// The table memory; the first `len` bytes are the caller's.
    fn tables(&mut self, len: usize) -> Result<&mut DmaBuf, String> {
        assert!(len <= TABLE_ROOM);
        if self.tables.is_none() {
            self.tables = Some(DmaBuf::new(&self.dev.mem, TABLE_ROOM + SCALER_ROOM)?);
        }
        Ok(self.tables.as_mut().unwrap())
    }

    /// Three working buffers of `len` bytes for filtering across tile columns.
    fn edges(&mut self, len: usize) -> Result<[Span; 3], String> {
        let len = len.next_multiple_of(4096);
        if self.edges.as_ref().is_none_or(|b| b.len() < 3 * len) {
            self.edges = None;
            self.edges = Some(DmaBuf::new(&self.dev.mem, 3 * len)?);
        }
        let b = self.edges.as_ref().unwrap();
        Ok([b.span(0, len)?, b.span(len, len)?, b.span(2 * len, len)?])
    }

    /// Adds the output picture to a register image, runs it on a free core and takes the picture
    /// if it is wanted.
    fn run(&mut self, r: &mut Regs, look: Look, pack: Option<&Packer>) -> Result<Option<MediaFrame>, String> {
        let raster = match self.raster.take() {
            Some(p) if p.fits(look.win, look.depth) => p,
            _ => Raster::new(&self.dev.mem, look.win, look.depth)?,
        };
        self.run_into(r, &raster, pack)?;
        let raster = self.raster.insert(raster);
        self.wanted.then(|| raster.frame(look.grey, look.colour)).transpose()
    }

    /// The same with the caller's own picture memory.
    fn run_into(&mut self, r: &mut Regs, raster: &Raster, pack: Option<&Packer>) -> Result<(), String> {
        let scaler = self.tables(0)?.span(TABLE_ROOM, SCALER_ROOM)?;
        regs::output(r, &raster.output(scaler)?);
        let mut loan = self.dev.core()?;
        let status = loan.core.as_mut().unwrap().decode(r, pack)?;
        if !status.ok() {
            return Err(status.describe());
        }
        Ok(())
    }
}

/// Puts pictures in the order of showing.
pub(crate) struct Reorder<F = MediaFrame> {
    waiting: Vec<(i32, F)>,
    ready: VecDeque<F>,
}

impl<F> Reorder<F> {
    pub fn new() -> Self {
        Self { waiting: Vec::new(), ready: VecDeque::new() }
    }

    pub fn release(&mut self, keep: usize) {
        while self.waiting.len() > keep {
            let i = (0..self.waiting.len()).min_by_key(|&i| self.waiting[i].0).unwrap();
            self.ready.push_back(self.waiting.remove(i).1);
        }
    }

    // TODO(rusty-bends-overhaul): every picture comes out exactly once.
    pub fn push(&mut self, c: Coded<F>) {
        if c.first {
            self.release(0);
        }
        if let Some(f) = c.frame {
            self.waiting.push((if c.restart_after { 0 } else { c.order }, f));
        }
        self.release(c.reorder);
    }

    /// The next picture to show.
    pub fn pull(&mut self) -> Option<F> {
        self.ready.pop_front()
    }
}

enum Codec {
    Jpeg,
    H264(Box<h264::Stream>),
    Hevc(Box<hevc::Stream>),
    Vp9(Box<vp9::Stream>),
}

/// Decoder for the packets of one stream: one picture per packet, Annex B units for H.264 and HEVC.
pub struct NativeDecoder {
    host: Host,
    codec: Codec,
    out: Reorder,
}

impl NativeDecoder {
    pub fn open(dev: Arc<NativeVdec>, codec: MediaCodec) -> Result<Self, MediaError> {
        let codec = match codec {
            MediaCodec::Jpeg => Codec::Jpeg,
            MediaCodec::H264 => Codec::H264(Box::new(h264::Stream::new())),
            MediaCodec::Hevc => Codec::Hevc(Box::new(hevc::Stream::new())),
            MediaCodec::Vp9 => Codec::Vp9(Box::new(vp9::Stream::new())),
        };
        let host = Host { dev, stream: None, tables: None, raster: None, edges: None, wanted: true, most: None, pts: 0 };
        Ok(Self { host, codec, out: Reorder::new() })
    }

    fn decode(&mut self, packet: &[u8]) -> Result<Option<Coded>, String> {
        match &mut self.codec {
            Codec::Jpeg => jpeg(&mut self.host, packet).map(Some),
            Codec::H264(s) => s.decode(&mut self.host, packet),
            Codec::Hevc(s) => s.decode(&mut self.host, packet),
            Codec::Vp9(s) => s.decode(&mut self.host, packet),
        }
    }

    /// Refuses pictures whose coded size is larger, before any memory is taken for them.
    pub fn at_most(mut self, width: u32, height: u32) -> Self {
        self.host.most = Some((width, height));
        self
    }

    /// Decodes the next packet and gives its picture at once, in stream order, if it is wanted and
    /// the stream shows it.
    fn picture(&mut self, packet: &[u8], wanted: bool) -> Result<Option<MediaFrame>, String> {
        self.host.wanted = wanted;
        let c = self.decode(packet);
        self.host.wanted = true;
        Ok(c?.and_then(|c| c.frame))
    }
}

fn jpeg(host: &mut Host, b: &[u8]) -> Result<Coded, String> {
    let h = jpeg::Header::parse(b)?;
    if h.width < 16 || h.height < 16 || h.width > MAX_SIDE || h.height > MAX_SIDE {
        return Err(format!("JPEG of {}x{}", h.width, h.height));
    }
    // The output unit writes whole chroma samples, so these would come out a pixel larger.
    if h.width % 2 != 0 || h.height % 2 != 0 {
        return Err("JPEG with an odd side".into());
    }
    let data = &b[h.scan..];
    host.stream_room(data.len())?[..data.len()].copy_from_slice(data);
    let stream = host.stream.as_ref().unwrap().span(0, data.len())?;
    let t = h.tables();
    let to = host.tables(jpeg::TABLE_BYTES)?;
    to.bytes_mut()[..t.len()].copy_from_slice(&t);
    let tables = to.span(0, t.len())?;
    let win = Window { x: 0, y: 0, width: h.width, height: h.height };
    let look = Look { win, depth: 8, grey: false, colour: Colour::JPEG };
    let frame = host.run(&mut h.regs(stream, tables), look, None)?;
    Ok(Coded { frame, order: 0, first: true, restart_after: false, reorder: 0 })
}

impl MediaDecoder for NativeDecoder {
    fn push_packet(&mut self, packet: &[u8]) -> Result<(), MediaError> {
        if let Some(c) = self.decode(packet).map_err(MediaError::Decode)? {
            self.out.push(c);
        }
        Ok(())
    }

    fn pull_frame(&mut self) -> Result<Option<MediaFrame>, MediaError> {
        let mut f = self.out.pull();
        if let Some(f) = &mut f {
            f.pts_ns = self.host.pts;
            self.host.pts += 1;
        }
        Ok(f)
    }

    fn flush(&mut self) -> Result<(), MediaError> {
        self.out.release(0);
        Ok(())
    }
}
