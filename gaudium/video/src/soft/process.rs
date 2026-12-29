//! Decoding in a process of its own. A file from outside may be built to break a decoder, so the
//! decoder runs where that costs nothing: this program starts itself again as a process that has one
//! socket to the server and nothing else. It cannot open a file, a device or a connection, start a
//! thread or a program, or use more memory and time than it was given. The server believes nothing
//! it says without checking, and ends it when it is late.

use std::io::{ErrorKind, Read, Write};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

use super::sandbox;
use gaudium_base::hostmem::HostMemory;
use crate::mp4::{Mp4VideoTrack, MAX_PACKET};
use crate::native::track::{self, Pictures};
use crate::surface::{nv12_to_rgb8, YuvMatrix};
use crate::{Colour, MediaCodec};
use gaudium_pictures::image::RgbImage;

/// The argument that makes this program a decoder process.
pub const ARGUMENT: &str = "--video-decoder";

/// Longest side of a picture.
const MAX_SIDE: u32 = 4096;
/// Memory beside the pictures: the program's own, one packet in both forms, one picture to send.
const ROOM: u64 = 256 << 20;
/// Pictures that a stream can hold: 16 references, the one it draws and the one it sends.
const PICTURES: u64 = 18;
/// Processes for one video. The video of one request is decoded at a time.
const WORKERS: usize = 4;
/// Longest wait for one picture, and for the process to be ready.
const PICTURE_LIMIT: Duration = Duration::from_secs(30);
const START_LIMIT: Duration = Duration::from_secs(10);
/// How often the server looks whether the request was given up while it waits.
const POLL: Duration = Duration::from_millis(50);

const READY: u8 = 0x5a;
const START: u8 = 1;
const PACKET: u8 = 2;
const WANTED: u8 = 3;
const NOTHING: u8 = 4;
const PICTURE: u8 = 5;
const FAILED: u8 = 6;

/// Whether the processor decodes this format; HEVC only when the server was told to.
// TODO(rusty-bends-overhaul): no decoder process gets HEVC without `--vdec-cpu-hevc`.
pub(crate) fn decodes(codec: MediaCodec, hevc: bool) -> bool {
    codec == MediaCodec::H264 || codec == MediaCodec::Hevc && hevc
}

/// What one process may use, from the largest picture it can get.
// TODO(rusty-bends-overhaul): the memory of all processes of a video is at most `WORKERS` times this.
fn memory((width, height): (u32, u32)) -> u64 {
    let pixels = u64::from(width.next_multiple_of(16)) * u64::from(height.next_multiple_of(16));
    // (two bytes a sample, and the vectors of a macroblock)
    PICTURES * (3 * pixels + pixels / 256 * 256) + ROOM
}

fn largest(track: &Mp4VideoTrack) -> (u32, u32) {
    let (w, h) = track.largest_picture();
    (w.min(MAX_SIDE), h.min(MAX_SIDE))
}

/// What the server says first: the largest picture, the memory to stay in, and the format.
fn hello(codec: MediaCodec, most: (u32, u32)) -> Vec<u8> {
    [&most.0.to_le_bytes()[..], &most.1.to_le_bytes(), &memory(most).to_le_bytes(), &[u8::from(codec == MediaCodec::Hevc)]].concat()
}

/// The program that becomes the decoder: the one that runs the engine's child entries, never
/// whichever program happens to hold this library.
#[cfg(not(test))]
fn program() -> Result<Command, String> {
    let mut c = gaudium_base::child_program::command()?;
    c.arg(ARGUMENT);
    Ok(c)
}

/// In a test the decoder is one of this test program's own tests.
#[cfg(test)]
fn program() -> Result<Command, String> {
    let mut c = Command::new("/proc/self/exe");
    tests::as_decoder(&mut c, "good");
    Ok(c)
}

/// The server's end of a decoder process, which is gone when this is.
struct Decoder {
    child: Child,
    link: UnixStream,
    most: (u32, u32),
    /// The size that the file's header gives.
    size: (u32, u32),
}

impl Drop for Decoder {
    // TODO(rusty-bends-overhaul): no decoder process outlives the request that started it.
    fn drop(&mut self) {
        #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
        gaudium_both::panic_guard::ended(self.child.id());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Decoder {
    fn spawn(mut program: Command, codec: MediaCodec, most: (u32, u32), size: (u32, u32), gone: &dyn Fn() -> bool) -> Result<Self, String> {
        let (ours, theirs) = UnixStream::pair().map_err(|e| e.to_string())?;
        for r in [ours.set_read_timeout(Some(POLL)), ours.set_write_timeout(Some(POLL))] {
            r.map_err(|e| e.to_string())?;
        }
        let child = program
            .env_clear()
            .stdin(Stdio::from(OwnedFd::from(theirs)))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start the video decoder: {e}"))?;
        drop(program);
        #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
        gaudium_both::panic_guard::started_a_helper(child.id());
        let mut d = Self { child, link: ours, most, size };
        let until = Instant::now() + START_LIMIT;
        d.send(&hello(codec, most), until, gone)?;
        match d.byte(until, gone)? {
            READY => Ok(d),
            _ => Err("the video decoder did not start".into()),
        }
    }

    /// Moves `n` bytes in steps, each of which may find that there is nothing to do yet.
    fn moved(n: usize, until: Instant, gone: &dyn Fn() -> bool, mut step: impl FnMut(usize) -> std::io::Result<usize>) -> Result<(), String> {
        let mut at = 0;
        while at < n {
            match step(at) {
                Ok(0) => return Err("the video decoder stopped: the file is damaged or needs too much memory".into()),
                Ok(k) => at += k,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {}
                Err(e) if matches!(e.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset) => {
                    return Err("the video decoder stopped: the file is damaged or needs too much memory".into());
                }
                Err(e) => return Err(e.to_string()),
            }
            if gone() {
                return Err("the video is not wanted any more".into());
            }
            if at < n && Instant::now() > until {
                return Err("the video decoder takes too long".into());
            }
        }
        Ok(())
    }

    fn send(&mut self, b: &[u8], until: Instant, gone: &dyn Fn() -> bool) -> Result<(), String> {
        let link = &mut self.link;
        Self::moved(b.len(), until, gone, |at| link.write(&b[at..]))
    }

    fn receive(&mut self, b: &mut [u8], until: Instant, gone: &dyn Fn() -> bool) -> Result<(), String> {
        let link = &mut self.link;
        Self::moved(b.len(), until, gone, |at| link.read(&mut b[at..]))
    }

    fn byte(&mut self, until: Instant, gone: &dyn Fn() -> bool) -> Result<u8, String> {
        let mut b = [0];
        self.receive(&mut b, until, gone)?;
        Ok(b[0])
    }

    /// Waits for the answer to a packet.
    // TODO(rusty-bends-overhaul): no more memory is taken for an answer than the largest picture needs.
    fn answer(&mut self, until: Instant, gone: &dyn Fn() -> bool) -> Result<Option<RgbImage>, String> {
        match self.byte(until, gone)? {
            NOTHING => Ok(None),
            PICTURE => {
                let mut head = [0; 10];
                self.receive(&mut head, until, gone)?;
                let [w, h] = [0, 4].map(|i| u32::from_le_bytes(head[i..i + 4].try_into().unwrap()));
                let matrix = match head[8] {
                    0 => YuvMatrix::Bt601,
                    1 => YuvMatrix::Bt709,
                    2 => YuvMatrix::Bt2020,
                    _ => return Err("the video decoder gave a wrong answer".into()),
                };
                if w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 || w > self.most.0 || h > self.most.1 {
                    return Err("the video decoder gave a wrong answer".into());
                }
                let (w, h) = (w as usize, h as usize);
                let mut samples = vec![0; w * h * 3 / 2];
                self.receive(&mut samples, until, gone)?;
                let rgb = nv12_to_rgb8(&samples, w, h, w, Colour { matrix, full: head[9] == 1 })?;
                Ok(Some(track::trimmed(RgbImage::from_raw(w, h, rgb)?, self.size.0, self.size.1)))
            }
            FAILED => {
                let len = usize::from(self.byte(until, gone)?);
                let mut text = vec![0; len];
                self.receive(&mut text, until, gone)?;
                let text: String = text.iter().map(|&b| if (b' '..=b'~').contains(&b) { char::from(b) } else { '?' }).collect();
                Err(text)
            }
            _ => Err("the video decoder gave a wrong answer".into()),
        }
    }
}

impl Pictures for Decoder {
    fn start(&mut self) -> Result<(), String> {
        self.send(&[START], Instant::now() + START_LIMIT, &|| false)
    }

    fn picture(&mut self, packet: &[u8], wanted: bool, gone: &dyn Fn() -> bool) -> Result<Option<RgbImage>, String> {
        if packet.len() > MAX_PACKET {
            return Err(format!("a picture of {} compressed bytes", packet.len()));
        }
        let until = Instant::now() + PICTURE_LIMIT;
        let mut head = [if wanted { WANTED } else { PACKET }, 0, 0, 0, 0];
        head[1..].copy_from_slice(&(packet.len() as u32).to_le_bytes());
        self.send(&head, until, gone)?;
        self.send(packet, until, gone)?;
        self.answer(until, gone)
    }
}

/// Most memory for the processes of one video.
const ALL: u64 = 3 << 30;

/// How many processes a video gets, when each may use `one` byte of the `free` ones.
// TODO(rusty-bends-overhaul): the processes of a video use at most `ALL` and half of what is free, or
// there is one, which fits in what is free.
fn processes(one: u64, free: u64, threads: usize) -> Result<usize, String> {
    if one > free {
        return Err(format!("the video needs {} MiB of host memory, and {} MiB are free", one >> 20, free >> 20));
    }
    Ok(WORKERS.min(threads.div_ceil(4)).min((ALL.min(free / 2) / one.max(1)) as usize).max(1))
}

/// Held while a video is decoded.
static ONE: Mutex<()> = Mutex::new(());

/// The leave to decode a video, or `None` when nobody waits for it any more.
pub(crate) fn turn(gone: &dyn Fn() -> bool) -> Option<MutexGuard<'static, ()>> {
    loop {
        match ONE.try_lock() {
            Ok(g) => return Some(g),
            Err(TryLockError::Poisoned(p)) => return Some(p.into_inner()),
            Err(TryLockError::WouldBlock) if gone() => return None,
            Err(TryLockError::WouldBlock) => std::thread::sleep(POLL),
        }
    }
}

/// [`track::decode_track`] on the processor, by whoever has the [`turn`].
pub(crate) fn decode_track<T: Clone + Send>(
    track: &Mp4VideoTrack,
    file: &[u8],
    kept: &[usize],
    take: &(dyn Fn(RgbImage) -> Result<T, String> + Sync),
    stop: &dyn Fn() -> Option<String>,
) -> Result<Vec<T>, String> {
    let open = |gone: &dyn Fn() -> bool| -> Result<Box<dyn Pictures>, String> {
        Ok(Box::new(Decoder::spawn(program()?, track.codec, largest(track), (track.width, track.height), gone)?))
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let workers = processes(memory(largest(track)), HostMemory::read().available(), threads)?;
    track::decode_parts_or_in_order(workers, track, file, kept, take, stop, &open)
}

/// The decoder process: does not return.
pub fn serve() -> ! {
    // Nothing to say to anybody but the server, which notices the end.
    let _ = work(|_| {});
    std::process::exit(0)
}

fn work(before: impl FnOnce(&mut UnixStream)) -> std::io::Result<()> {
    let link = std::io::stdin().as_fd().try_clone_to_owned()?;
    sandbox::close_all_but(&link)?;
    let mut link = UnixStream::from(link);
    let mut head = [0; 17];
    link.read_exact(&mut head)?;
    let [w, h] = [0, 4].map(|i| u32::from_le_bytes(head[i..i + 4].try_into().unwrap()));
    sandbox::enter(u64::from_le_bytes(head[8..16].try_into().unwrap()))?;
    let codec = if head[16] == 1 { MediaCodec::Hevc } else { MediaCodec::H264 };
    let new = || super::Decoder::new(codec, (w, h)).ok_or(ErrorKind::Unsupported);
    before(&mut link);
    link.write_all(&[READY])?;
    let mut dec = new()?;
    let mut packet = Vec::new();
    loop {
        let mut kind = [0];
        link.read_exact(&mut kind)?;
        if kind[0] == START {
            dec = new()?;
            continue;
        }
        let mut len = [0; 4];
        link.read_exact(&mut len)?;
        packet.resize(u32::from_le_bytes(len) as usize, 0);
        link.read_exact(&mut packet)?;
        match dec.picture(&packet, kind[0] == WANTED) {
            Ok(None) => link.write_all(&[NOTHING])?,
            Ok(Some(f)) => {
                let mut head = vec![PICTURE];
                head.extend(f.width.to_le_bytes());
                head.extend(f.height.to_le_bytes());
                head.extend([f.colour.matrix as u8, u8::from(f.colour.full)]);
                link.write_all(&head)?;
                link.write_all(&f.samples)?;
            }
            Err(e) => {
                let e = &e.as_bytes()[..e.len().min(255)];
                link.write_all(&[&[FAILED, e.len() as u8], e].concat())?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn as_decoder(c: &mut Command, how: &str) {
        c.args(["--exact", "soft::process::tests::as_a_process", "--nocapture", "--test-threads=1", "--ignored", how]);
    }

    /// This test binary as a decoder process. `how` is what the process does before its first answer.
    fn started(how: &str) -> Result<Decoder, String> {
        let mut c = Command::new("/proc/self/exe");
        as_decoder(&mut c, how);
        Decoder::spawn(c, MediaCodec::H264, (1920, 1088), (1920, 1080), &|| false)
    }

    /// The child of the tests below.
    #[test]
    #[ignore = "started by the other tests of this module"]
    fn as_a_process() {
        let args: Vec<String> = std::env::args().collect();
        let how = args.last().unwrap().clone();
        let _ = work(|link| match how.as_str() {
            "hang" => loop {
                std::hint::spin_loop();
            },
            "file" => drop(std::fs::File::open("/etc/hostname")),
            "connect" => drop(std::net::TcpStream::connect("127.0.0.1:9")),
            "thread" => drop(std::thread::Builder::new().spawn(|| {})),
            "program" => drop(Command::new("/bin/true").spawn()),
            "memory" => {
                let mut all = Vec::new();
                for _ in 0..64 {
                    all.push(vec![1u8; 64 << 20]);
                }
                let _ = link.write_all(&[READY, all.len() as u8]);
            }
            "wrong" => drop(link.write_all(&[READY, PICTURE, 0xff, 0xff, 0xff, 0x7f, 0xff, 0xff, 0xff, 0x7f, 0, 0])),
            _ => {}
        });
        std::process::exit(0);
    }

    fn is_there(pid: u32) -> bool {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    }

    #[test]
    fn a_process_that_leaves_its_room_ends() {
        assert!(started("good").is_ok());
        for how in ["file", "connect", "thread", "program", "memory"] {
            assert!(started(how).is_err_and(|e| e.contains("stopped")), "{how}");
        }
    }

    #[test]
    fn a_process_that_hangs_is_ended_and_really_gone() {
        let t = Instant::now();
        let (ours, theirs) = UnixStream::pair().unwrap();
        ours.set_read_timeout(Some(POLL)).unwrap();
        let mut c = Command::new("/proc/self/exe");
        c.args(["--exact", "soft::process::tests::as_a_process", "--nocapture", "--test-threads=1", "--ignored", "hang"]);
        let child = c.stdin(Stdio::from(OwnedFd::from(theirs))).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let pid = child.id();
        let mut d = Decoder { child, link: ours, most: (64, 64), size: (64, 64) };
        d.send(&hello(MediaCodec::H264, (64, 64)), Instant::now() + START_LIMIT, &|| false).unwrap();
        assert!(d.byte(Instant::now() + Duration::from_secs(1), &|| false).unwrap_err().contains("too long"));
        assert!(d.byte(Instant::now() + START_LIMIT, &|| true).unwrap_err().contains("not wanted"));
        assert!(is_there(pid));
        drop(d);
        assert!(!is_there(pid));
        assert!(t.elapsed() < Duration::from_secs(9));
    }

    #[test]
    fn a_video_is_decoded_in_a_process_of_its_own() {
        use crate::soft::{small_video, CAVLC};
        let (track, mut file) = small_video([90, 60], &CAVLC);
        let grey = |y: u8| nv12_to_rgb8(&[vec![y; 1024], vec![128; 512]].concat(), 32, 32, 32, Colour { matrix: YuvMatrix::Bt601, full: false }).unwrap();
        let _turn = turn(&|| false).unwrap();
        let all = decode_track(&track, &file, &[1, 0], &Ok, &|| None).unwrap();
        assert_eq!(all.iter().map(|p| (p.width, p.height)).collect::<Vec<_>>(), [(32, 32); 2]);
        assert!(all[0].data == grey(60) && all[1].data == grey(90));
        // Given up, and damaged: the other key frame can still be had.
        assert_eq!(decode_track(&track, &file, &[0], &Ok, &|| Some("enough".into())).unwrap_err(), "enough");
        // (the slice header: samples may have any value)
        file[5..14].fill(0);
        assert!(decode_track(&track, &file, &[0], &Ok, &|| None).unwrap_err().starts_with("frame 0: "));
        assert!(decode_track(&track, &file, &[1], &Ok, &|| None).unwrap()[0].data == grey(60));
        // The same in HEVC.
        let (track, mut file) = crate::soft::small_hevc([90, 60]);
        let all = decode_track(&track, &file, &[1, 0], &Ok, &|| None).unwrap();
        assert!(all.len() == 2 && all[0].data == grey(60) && all[1].data == grey(90));
        file[6..12].fill(0);
        assert!(decode_track(&track, &file, &[0], &Ok, &|| None).unwrap_err().starts_with("frame 0: "));
    }

    // TODO(rusty-bends-overhaul): see `decodes`.
    #[test]
    fn hevc_is_for_the_processor_only_when_asked_for() {
        assert!(!crate::VdecConfig::default().cpu_hevc);
        assert!(!decodes(MediaCodec::Hevc, false) && decodes(MediaCodec::Hevc, true));
        for hevc in [false, true] {
            assert!(decodes(MediaCodec::H264, hevc) && !decodes(MediaCodec::Vp9, hevc));
        }
    }

    // TODO(rusty-bends-overhaul): see `processes`.
    #[test]
    fn a_video_gets_as_many_processes_as_there_is_room_for() {
        const GIB: u64 = 1 << 30;
        assert_eq!(processes(GIB / 4, 64 * GIB, 32), Ok(4));
        assert_eq!(processes(GIB / 4, 64 * GIB, 3), Ok(1));
        assert_eq!(processes(GIB / 4, GIB, 32), Ok(2));
        // Two of the largest pictures; one more would be too much, and one always may.
        assert_eq!(processes(memory((4096, 4096)), 64 * GIB, 32), Ok(2));
        assert_eq!(processes(4 * GIB, 5 * GIB, 32), Ok(1));
        assert!(processes(GIB, GIB - 1, 32).is_err());
    }

    #[test]
    fn a_wrong_answer_is_not_believed() {
        let mut d = started("wrong").unwrap();
        assert!(d.answer(Instant::now() + START_LIMIT, &|| false).unwrap_err().contains("wrong answer"));
    }

    #[test]
    fn no_handle_of_the_server_goes_along() {
        // A handle that is not marked to be closed: what a library of the server might leave open.
        let path = std::env::temp_dir().join(format!("gaudium-decoder-lock-{}", std::process::id()));
        let file = std::fs::File::create(&path).unwrap();
        sandbox::keep_on_exec(&file).unwrap();
        file.lock().unwrap();
        let d = started("good").unwrap();
        drop(file);
        // The lock is free although the decoder is still there. (A process that another test starts at this
        // moment has it until it closes its handles, too.)
        let (again, t) = (std::fs::File::open(&path).unwrap(), Instant::now());
        while again.try_lock().is_err() {
            assert!(t.elapsed() < START_LIMIT, "the decoder holds the lock");
            std::thread::sleep(POLL);
        }
        std::fs::remove_file(&path).unwrap();
        drop(d);
    }
}
