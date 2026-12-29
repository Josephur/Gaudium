//! No test harness threads. Each case runs in a fresh CPU process with a
//! known initial environment and observes libc independently of the engine.
use gaudium_both::{environment, process::Command};
use std::ffi::{c_char, CStr, CString, OsStr};
use std::os::unix::ffi::OsStrExt;

const CONFIG: &str = "SCAL_CFG_OVERRIDE_PATH";
const IMAGES: &str = "HABANA_SCAL_BIN_PATH";
const DEBUG: &str = "HABANA_SCAL_DEBUG_BIN_PATH";

unsafe extern "C" {
    fn getenv(name: *const c_char) -> *const c_char;
}

fn libc_value(key: &str) -> Option<Vec<u8>> {
    let name = CString::new(key).unwrap();
    // SAFETY: single-threaded, copy the result before any mutation.
    let p = unsafe { getenv(name.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(p) }.to_bytes().to_vec())
    }
}

fn check(key: &str, expected: Option<&[u8]>) {
    assert_eq!(
        std::env::var_os(key).as_deref().map(OsStr::as_bytes),
        expected
    );
    assert_eq!(libc_value(key).as_deref(), expected);
}

fn install(settings: &[(&str, &OsStr)]) -> Result<(), String> {
    // SAFETY: this executable runs without a harness or any other threads.
    unsafe { environment::install(settings) }
}

fn exercise() {
    // Negative control for the pinned native library, positive for Cargo.
    let raw = "ENV_CONTRACT_RAW";
    unsafe { std::env::set_var(raw, "updated") };
    assert_eq!(
        std::env::var_os(raw).as_deref(),
        Some(OsStr::new("updated"))
    );
    #[cfg(not(test))]
    assert_eq!(libc_value(raw), None);
    #[cfg(test)]
    assert_eq!(libc_value(raw).as_deref(), Some(b"updated".as_slice()));

    let raw_before = libc_value(raw);
    assert!(install(&[(raw, OsStr::new("temporary")), ("", OsStr::new(""))]).is_err());
    assert_eq!(libc_value(raw), raw_before);
    assert_eq!(
        std::env::var_os(raw).as_deref(),
        Some(OsStr::new("updated"))
    );
    install(&[(raw, OsStr::new("updated"))]).unwrap();
    check(raw, Some(b"updated"));

    check(CONFIG, Some(b"original\xff"));
    check(IMAGES, None);
    check(DEBUG, Some(b""));
    let patch = OsStr::new("profile/config.json");
    let images = OsStr::new("profile/images");
    for (key, value) in [
        ("", "x"),
        ("BAD=KEY", "x"),
        ("BAD\0KEY", "x"),
        ("BAD", "x\0y"),
    ] {
        assert!(install(&[
            (CONFIG, patch),
            (IMAGES, images),
            (DEBUG, images),
            (CONFIG, images),
            (key, OsStr::new(value))
        ])
        .is_err());
        check(CONFIG, Some(b"original\xff"));
        check(IMAGES, None);
        check(DEBUG, Some(b""));
    }
    install(&[(CONFIG, patch), (IMAGES, images)]).unwrap();
    check(CONFIG, Some(patch.as_bytes()));
    check(IMAGES, Some(images.as_bytes()));
    let mut worker = Command::new("/proc/self/exe");
    let status = worker
        .arg("worker")
        .env_remove(DEBUG)
        .env(IMAGES, OsStr::from_bytes(b"child\xff"))
        .status()
        .unwrap();
    assert!(status.success());
    check(DEBUG, Some(b""));
    check(IMAGES, Some(images.as_bytes()));
    environment::ScalImages::for_graph(".", false)
        .freeze_for_server()
        .unwrap();
    install(&[(CONFIG, patch)]).unwrap();
    assert!(install(&[(CONFIG, images)]).is_err());
    check(CONFIG, Some(patch.as_bytes()));
}

// Use a real directory on every host, even without an installed SDK.
fn mixed_server(stock_in_process: bool) {
    let images = environment::ScalImages::for_graph(".", stock_in_process);
    let mut settings = vec![("GC_KERNEL_PATH", OsStr::new("graph"))];
    if let Some(setting) = images.graph_default() {
        settings.push(setting);
    }
    install(&settings).unwrap();
    images.freeze_for_server().unwrap();
    let lazy = environment::ScalImages::for_graph(".", false);
    assert_eq!(lazy.graph_default(), images.graph_default());
    install(&settings).unwrap();
    let expected = if stock_in_process {
        None
    } else {
        Some(b".".as_slice())
    };
    check(IMAGES, expected);
    check(CONFIG, Some(b"stock.json"));
    for allowlist in [false, true] {
        let mut child = Command::new("/proc/self/exe");
        if allowlist {
            child.env_clear();
            for key in [CONFIG, IMAGES] {
                if let Some(value) = std::env::var_os(key) {
                    child.env(key, value);
                }
            }
        }
        environment::ScalImages::restore_for_stock(&mut child);
        assert!(child.arg("stock").status().unwrap().success());
        check(IMAGES, expected);
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("explicit") => {
            let images = environment::ScalImages::for_graph(".", false);
            assert!(images.graph_default().is_none());
            images.freeze_for_server().unwrap();
            let mut child = Command::new("/proc/self/exe");
            environment::ScalImages::restore_for_stock(&mut child);
            assert!(child.arg("inherited").status().unwrap().success());
        }
        Some("inherited") => check(IMAGES, Some(b".")),
        Some("mixed") => mixed_server(false),
        Some("images") => mixed_server(true),
        Some("stock") => {
            check(CONFIG, Some(b"stock.json"));
            check(IMAGES, None);
            check(DEBUG, None);
        }
        Some("worker") => {
            check(CONFIG, Some(b"profile/config.json"));
            check(IMAGES, Some(b"child\xff"));
            check(DEBUG, None);
        }
        Some("exercise") => exercise(),
        _ => {
            let status = Command::new("/proc/self/exe")
                .arg("exercise")
                .env_clear()
                .env(CONFIG, OsStr::from_bytes(b"original\xff"))
                .env(DEBUG, "")
                .status()
                .unwrap();
            assert!(status.success());
            assert!(Command::new("/proc/self/exe")
                .arg("explicit")
                .env_clear()
                .env(IMAGES, ".")
                .status()
                .unwrap()
                .success());
            for mode in ["mixed", "images"] {
                let status = Command::new("/proc/self/exe")
                    .arg(mode)
                    .env_clear()
                    .env(CONFIG, "stock.json")
                    .status()
                    .unwrap();
                assert!(status.success());
            }
            println!("environment contract passed");
        }
    }
}
