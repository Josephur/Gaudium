//! The server and its decoder processes in one program, as the engine is: it starts itself again. Cargo
//! builds this file as a test without a harness, and OpenRattle as a program of its own, so that the same
//! checks run on what either compiler makes of the decoder, its room and its end.
//!
//! A decoder may map little more than its pictures, and what the program maps as it starts counts. So an
//! OpenRattle link of a program that decodes gives the tables of generic code less room than its default
//! of 256 MiB (`--table-space 16777216`); with the default no decoder gets its first byte of memory, and
//! the first check here says so.
use gaudium_video::soft::process::{self, trial};
use gaudium_video::soft::small_file;
use gaudium_video::MediaRuntime;

/// The way of a request without a card: a file from outside, read and decoded.
fn a_file_is_decoded_or_refused_with_its_reason() {
    let decode = |file: &[u8], hevc| MediaRuntime::decode_on_processor(hevc, file, &[0, 1], &|p| Ok((p.width, p.height, p.data[0])), &|| false);
    let mut file = small_file([90, 60], false);
    let all = decode(&file, false).unwrap();
    assert_eq!(all.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(), [(32, 32); 2]);
    assert!(all[0].2 > all[1].2, "{all:?}");
    assert_eq!(decode(&file, true).unwrap(), all);
    // Nobody waits for it any more.
    let gone = MediaRuntime::decode_on_processor(false, &file, &[0], &|_| Ok(()), &|| true);
    assert!(gone.is_err(), "{gone:?}");
    // A file that is not one, and one whose first picture is damaged (its slice header: samples may have
    // any value): the other picture can still be had.
    assert!(decode(b"not a video", false).is_err());
    let slice = [0x65, 0x88, 0x84, 0x86, 0x80];
    let at = file.windows(slice.len()).position(|w| w == slice).unwrap();
    file[at + 1..at + 10].fill(0);
    let one = |kept| MediaRuntime::decode_on_processor(false, &file, &[kept], &|p| Ok(p.data[0]), &|| false);
    assert_eq!(one(0).unwrap_err(), "frame 0: Exp-Golomb code too long");
    assert_eq!(one(1), Ok(vec![all[1].2]));
    // HEVC only where the server was told so.
    let file = small_file([90, 60], true);
    assert!(decode(&file, false).unwrap_err().contains("--vdec-cpu-hevc"));
    assert_eq!(decode(&file, true).unwrap().len(), 2);
}

fn main() {
    // (this program is its own decoder)
    gaudium_base::child_program::serves_children();
    let arguments: Vec<String> = std::env::args().collect();
    match arguments.get(1).map(String::as_str) {
        Some(process::ARGUMENT) => process::serve(),
        Some("--engine") => {
            assert_eq!(arguments.len(), 3, "expected --engine /path/to/gaudium");
            trial::linked_decoder(&arguments[2]);
            println!("engine decoder passed H.264, HEVC and child teardown");
            return;
        }
        Some(trial::ARGUMENT) => trial::serve(arguments.get(2).map_or("", String::as_str)),
        _ => {}
    }
    let checks: [(&str, fn()); 8] = [
        ("a video is decoded in a process of its own", trial::a_video_is_decoded_in_a_process_of_its_own),
        ("a file is decoded or refused with its reason", a_file_is_decoded_or_refused_with_its_reason),
        ("a picture or a packet above the limit is refused", trial::a_picture_or_a_packet_above_the_limit_is_refused),
        ("a process that leaves its room ends", trial::a_process_that_leaves_its_room_ends),
        ("a process that hangs is ended and really gone", trial::a_process_that_hangs_is_ended_and_really_gone),
        ("a wrong answer is not believed", trial::a_wrong_answer_is_not_believed),
        ("no handle of the server goes along", trial::no_handle_of_the_server_goes_along),
        ("an error of the C library has its number", trial::an_error_of_the_c_library_has_its_number),
    ];
    for (name, check) in checks {
        check();
        println!("ok: {name}");
    }
    println!("decoder process checks passed");
}
