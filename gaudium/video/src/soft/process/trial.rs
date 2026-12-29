//! Real decoder processes, and what the server makes of them when they do something else than decode. A
//! program that calls these is its own decoder, as the engine is: `tests/decoder_process.rs`.

use std::ffi::c_int;
use std::os::fd::AsRawFd;

use super::*;

/// Private subcommand of the test executable. The next argument selects the
/// behavior to exercise before the first decoder response.
pub const ARGUMENT: &str = "decoder-trial";

unsafe extern "C" {
    fn fcntl(fd: c_int, command: c_int, ...) -> c_int;
}

/// Such a process: does not return.
pub fn serve(how: &str) -> ! {
    let _ = work(|link| match how {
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
    std::process::exit(0)
}

/// This program as such a process.
fn trial(how: &str) -> Command {
    let mut c = program(ARGUMENT).unwrap();
    c.arg(how);
    c
}

fn started(how: &str) -> Result<Decoder, String> {
    Decoder::spawn(trial(how), MediaCodec::H264, (1920, 1088), (1920, 1080), &|| false)
}

fn is_there(pid: u32) -> bool {
    std::path::Path::new(&format!("/proc/{pid}")).exists()
}

pub fn a_process_that_leaves_its_room_ends() {
    assert!(started("good").is_ok());
    for how in ["file", "connect", "thread", "program", "memory"] {
        assert!(started(how).is_err_and(|e| e.contains("stopped")), "{how}");
    }
}

pub fn a_process_that_hangs_is_ended_and_really_gone() {
    let t = Instant::now();
    let (ours, theirs) = UnixStream::pair().unwrap();
    ours.set_read_timeout(Some(POLL)).unwrap();
    let child = trial("hang").stdin(Stdio::from(OwnedFd::from(theirs))).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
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

fn grey(y: u8) -> Vec<u8> {
    nv12_to_rgb8(
        &[vec![y; 1024], vec![128; 512]].concat(), 32, 32, 32,
        Colour { matrix: YuvMatrix::Bt601, full: false },
    ).unwrap()
}

/// Exercise the actual executable's decoder entry point under the production
/// memory and syscall limits. The test fixtures stay in the client process.
pub fn linked_decoder(executable: &str) {
    use crate::soft::{small_hevc, small_video, CAVLC};
    use std::sync::atomic::{AtomicU32, Ordering};

    let _turn = turn(&|| false).unwrap();
    for (track, file) in [small_video([90, 60], &CAVLC), small_hevc([90, 60])] {
        let pid = AtomicU32::new(0);
        let open = |gone: &dyn Fn() -> bool| -> Result<Box<dyn Pictures>, String> {
            let mut child = Command::new(executable);
            child.arg(super::ARGUMENT);
            let decoder = Decoder::spawn(child, track.codec, largest(&track), (track.width, track.height), gone)?;
            pid.store(decoder.child.id(), Ordering::Relaxed);
            Ok(Box::new(decoder))
        };
        let pixels = track::decode_parts_or_in_order(
            1, &track, &file, &[1, 0], &Ok, &|| None, &open,
        ).unwrap();
        let child = pid.load(Ordering::Relaxed);
        assert_ne!(child, 0);
        assert!(!is_there(child));
        assert_eq!(pixels.len(), 2);
        for (image, level) in pixels.iter().zip([60, 90]) {
            assert_eq!((image.width, image.height), (32, 32));
            assert!(image.data == grey(level), "wrong decoded samples");
        }
    }
}

pub fn a_video_is_decoded_in_a_process_of_its_own() {
    use crate::soft::{small_video, CAVLC};
    let (track, mut file) = small_video([90, 60], &CAVLC);
    let _turn = turn(&|| false).unwrap();
    let all = decode_track(&track, &file, &[1, 0], &Ok, &|| None).unwrap();
    assert_eq!(all.iter().map(|p| (p.width, p.height)).collect::<Vec<_>>(), [(32, 32); 2]);
    assert!(all[0].data == grey(60) && all[1].data == grey(90));
    // Given up, and damaged: the other key frame can still be had.
    assert_eq!(decode_track(&track, &file, &[0], &Ok, &|| Some("enough".into())).unwrap_err(), "enough");
    // (the slice header: samples may have any value)
    file[5..14].fill(0);
    // The decoder says why and goes on: it did not end over it.
    assert_eq!(decode_track(&track, &file, &[0], &Ok, &|| None).unwrap_err(), "frame 0: Exp-Golomb code too long");
    assert!(decode_track(&track, &file, &[1], &Ok, &|| None).unwrap()[0].data == grey(60));
    // The same in HEVC.
    let (track, mut file) = crate::soft::small_hevc([90, 60]);
    let all = decode_track(&track, &file, &[1, 0], &Ok, &|| None).unwrap();
    assert!(all.len() == 2 && all[0].data == grey(60) && all[1].data == grey(90));
    file[6..12].fill(0);
    assert_eq!(decode_track(&track, &file, &[0], &Ok, &|| None).unwrap_err(), "frame 0: a picture without its first slice");
}

// TODO(rusty-bends-overhaul): see `Decoder::answer` and `Pictures::picture`: neither side takes more than was agreed.
pub fn a_picture_or_a_packet_above_the_limit_is_refused() {
    use crate::soft::{small_hevc, small_video, CAVLC};
    let _turn = turn(&|| false).unwrap();
    // Pictures of 32x32 in a process that was told of 16x16: refused where their size is read.
    for ((track, file), why) in [
        (small_video([90, 60], &CAVLC), "frame 0: H.264 of 32x32 pixels; the file allows 16x16"),
        (small_hevc([90, 60]), "frame 0: HEVC of 32x32 pixels; the file allows 16x16"),
    ] {
        let open = |gone: &dyn Fn() -> bool| -> Result<Box<dyn Pictures>, String> {
            Ok(Box::new(Decoder::spawn(program(ARGUMENT)?, track.codec, (16, 16), (16, 16), gone)?))
        };
        assert_eq!(track::decode_parts_or_in_order(1, &track, &file, &[0], &Ok, &|| None, &open).unwrap_err(), why);
    }
    // More compressed bytes than one picture may have: the server sends none of them.
    let mut d = started("good").unwrap();
    assert_eq!(d.picture(&vec![0; MAX_PACKET + 1], true, &|| false).unwrap_err(), format!("a picture of {} compressed bytes", MAX_PACKET + 1));
    assert_eq!(d.picture(&[], false, &|| false), Ok(None));
}

pub fn a_wrong_answer_is_not_believed() {
    let mut d = started("wrong").unwrap();
    assert!(d.answer(Instant::now() + START_LIMIT, &|| false).unwrap_err().contains("wrong answer"));
}

pub fn no_handle_of_the_server_goes_along() {
    // A handle that is not marked to be closed: what a library of the server might leave open.
    let path = std::env::temp_dir().join(format!("gaudium-decoder-lock-{}", std::process::id()));
    let file = std::fs::File::create(&path).unwrap();
    // SAFETY: F_SETFD without FD_CLOEXEC on an open handle.
    assert_eq!(unsafe { fcntl(file.as_raw_fd(), 2, 0 as c_int) }, 0);
    file.lock().unwrap();
    let d = started("good").unwrap();
    drop(file);
    // The lock is free although the decoder is still there.
    let (again, t) = (std::fs::File::open(&path).unwrap(), Instant::now());
    while again.try_lock().is_err() {
        assert!(t.elapsed() < START_LIMIT, "the decoder holds the lock");
        std::thread::sleep(POLL);
    }
    std::fs::remove_file(&path).unwrap();
    drop(d);
}

pub fn an_error_of_the_c_library_has_its_number() {
    // SAFETY: a question about a descriptor that is not there.
    assert_eq!(unsafe { fcntl(-1, 1, 0 as c_int) }, -1);
    assert_eq!(gaudium_both::c_error::last().raw_os_error(), Some(9));
}
