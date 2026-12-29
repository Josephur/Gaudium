//! Host memory that several processes of one server share: an anonymous memory file that one makes and the
//! others open by its place. It knows no model.
//!
//! A process started for it inherits it ([`pass`]), so a launcher that shuts its programs off from each other
//! is no obstacle. Where a launcher closes what it inherits, the maker's own entry in /proc leads to it.
//!
//! The file is sparse: it takes memory only where it was written, and [`Admitted`] leave is needed for that,
//! so every byte is counted once, where it is written. It has no name in a file system, so nothing stays
//! behind: the system takes the memory back when the last process that has it open or mapped is gone, however
//! that process ended.
use crate::hostmem::Admitted;
use std::ffi::{c_char, c_void, CStr};
use std::fs::{File, OpenOptions};
use std::io::Error;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::MetadataExt;
#[cfg(not(feature = "openrattle-native"))]
use std::os::unix::process::CommandExt;
use gaudium_base::process::Command;

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;
const MFD_CLOEXEC: u32 = 1;
/// Keep the size, take the pages out.
const PUNCH: i32 = 1 | 2;

unsafe extern "C" {
    fn memfd_create(name: *const c_char, flags: u32) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn fallocate(fd: i32, mode: i32, off: i64, len: i64) -> i32;
    fn getpagesize() -> i32;
    fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32;
}

const F_SETFD: i32 = 2;
const FD_CLOEXEC: i32 = 1;

/// A place in parts: the maker's path to its descriptor, the number of that, and which file it is.
fn parts(place: &str) -> Option<(&str, i32, &str)> {
    let (path, id) = place.split_once('#')?;
    Some((path, path.rsplit('/').next()?.parse().ok()?, id))
}

fn id(file: &File) -> std::io::Result<String> {
    file.metadata().map(|m| format!("{}-{}", m.dev(), m.ino()))
}

/// The memory of `place` as this process holds it under the maker's number, if it does.
// TODO(rusty-bends-overhaul): a descriptor of the same number that is another file is never taken for it.
fn held(place: &str) -> Option<(File, i32)> {
    let (_, fd, want) = parts(place)?;
    let file = OpenOptions::new().read(true).write(true).open(format!("/proc/self/fd/{fd}")).ok()?;
    (id(&file).ok()? == want).then_some((file, fd))
}

/// Lets the process `cmd` starts inherit what this process made at `place`. No other process gets it.
pub fn pass(cmd: &mut Command, place: &str) {
    if let Some((_, fd)) = held(place) {
        // SAFETY: the owner retains the mapping's file through this launch.
        // The spawn action clears CLOEXEC only for the requested child.
        #[cfg(feature = "openrattle-native")]
        unsafe { cmd.inherit_fd(fd) }
        #[cfg(not(feature = "openrattle-native"))]
        // SAFETY: only a call that is allowed between fork and exec. It changes the child's descriptor alone.
        unsafe {
            cmd.pre_exec(move || {
                fcntl(fd, F_SETFD, 0);
                Ok(())
            });
        }
    }
}

/// Ranges of shared memory begin at multiples of this, and are taken and given back in whole ones.
pub fn page() -> u64 {
    // SAFETY: no arguments, no side effects.
    u64::try_from(unsafe { getpagesize() }).unwrap_or(4096)
}

/// Memory of `bytes` that this process made ([`Self::make`]) or opened ([`Self::open`]).
#[derive(Debug)]
pub struct SharedMem {
    file: File,
    bytes: u64,
}

impl SharedMem {
    /// Makes one. Nothing is taken of the host's memory yet.
    pub fn make(name: &CStr, bytes: u64) -> Result<Self, String> {
        let say = |e: Error| format!("shared memory {name:?} of {bytes} bytes: {e}");
        // SAFETY: `name` ends with a NUL.
        let fd = unsafe { memfd_create(name.as_ptr(), MFD_CLOEXEC) };
        if fd < 0 {
            return Err(say(Error::last_os_error()));
        }
        // SAFETY: a descriptor made just now that nobody else owns.
        let file = unsafe { File::from_raw_fd(fd) };
        file.set_len(bytes).map_err(say)?;
        Ok(Self { file, bytes })
    }

    /// What another process of this user opens it by, as long as this value lives. One word without commas.
    pub fn place(&self) -> String {
        let id = id(&self.file).unwrap_or_default();
        format!("/proc/{}/fd/{}#{id}", std::process::id(), self.file.as_raw_fd())
    }

    /// Opens what another process made at `place`, which must have `bytes`.
    pub fn open(place: &str, bytes: u64) -> Result<Self, String> {
        let shared = Self::at(place)?;
        if shared.bytes != bytes {
            return Err(format!("shared memory {place} has {} bytes, {bytes} expected", shared.bytes));
        }
        Ok(shared)
    }

    /// [`Self::open`] for one whose size the maker chose.
    pub fn at(place: &str) -> Result<Self, String> {
        let say = |e: Error| format!("shared memory {place}: {e}");
        let file = match held(place) {
            Some((file, fd)) => {
                // SAFETY: a descriptor of this process. Programs it starts itself have no use for it.
                unsafe { fcntl(fd, F_SETFD, FD_CLOEXEC) };
                file
            }
            None => {
                let (path, _, want) = parts(place).ok_or_else(|| format!("{place:?} is no place of shared memory"))?;
                let file = OpenOptions::new().read(true).write(true).open(path).map_err(|e| {
                    format!("{} (this process did not inherit it, and its launcher lets it open no memory of the server)", say(e))
                })?;
                if id(&file).map_err(say)? != want {
                    return Err(format!("shared memory {place}: its maker has let go of it"));
                }
                file
            }
        };
        let bytes = file.metadata().map_err(say)?.len();
        Ok(Self { file, bytes })
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Whether `at` to `at + bytes` can be mapped, and its length.
    // TODO(rusty-bends-overhaul): a range that is mapped or given back begins at a page and lies in the file.
    fn range(&self, at: u64, bytes: u64) -> Result<usize, String> {
        at.checked_add(bytes)
            .filter(|&end| bytes > 0 && at.is_multiple_of(page()) && end <= self.bytes)
            .and_then(|_| usize::try_from(bytes).ok())
            .ok_or_else(|| format!("{bytes} bytes at {at} are no range of {} bytes of shared memory", self.bytes))
    }

    fn mapped(&self, at: u64, bytes: u64, prot: i32) -> Result<(*mut u8, usize), String> {
        let len = self.range(at, bytes)?;
        // SAFETY: a fresh mapping of a range inside the file, at an address the system picks.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, prot, MAP_SHARED, self.file.as_raw_fd(), at as i64) };
        if ptr as isize == -1 || ptr.is_null() {
            return Err(format!("map {bytes} bytes of shared memory: {}", Error::last_os_error()));
        }
        Ok((ptr.cast(), len))
    }

    /// Maps a range to write it, with leave for the whole pages it takes.
    pub fn map(&self, at: u64, bytes: u64, leave: &mut Admitted) -> Result<SharedMap, String> {
        self.range(at, bytes)?;
        leave.draw(bytes.next_multiple_of(page()))?;
        self.mapped(at, bytes, PROT_READ | PROT_WRITE).map(|(ptr, len)| SharedMap { ptr, len })
    }

    /// Maps a range to read it only. It needs no leave: whoever writes it has one.
    pub fn look(&self, at: u64, bytes: u64) -> Result<SharedView, String> {
        self.mapped(at, bytes, PROT_READ).map(|(ptr, len)| SharedView(SharedMap { ptr, len }))
    }

    /// Gives the memory of a range back to the system. Whoever still maps it reads zeros from now on, so
    /// nobody may.
    pub fn give_back(&self, at: u64, bytes: u64) -> Result<(), String> {
        self.range(at, bytes)?;
        // SAFETY: a range inside this file.
        match unsafe { fallocate(self.file.as_raw_fd(), PUNCH, at as i64, bytes as i64) } {
            0 => Ok(()),
            _ => Err(format!("give back {bytes} bytes of shared memory: {}", Error::last_os_error())),
        }
    }
}

/// A range this process may write. Other processes see the same bytes: its owner agrees with them who writes
/// and reads when.
#[derive(Debug)]
pub struct SharedMap {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain memory that belongs to this value; nothing in it is tied to a thread.
unsafe impl Send for SharedMap {}
unsafe impl Sync for SharedMap {}

impl SharedMap {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: readable for `len` bytes while `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: writable for `len` bytes, and this process has no other reference to them.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// The range as words that all processes may read and write at any time.
    pub fn words(&self) -> &[std::sync::atomic::AtomicU64] {
        // SAFETY: page aligned, writable, and every bit pattern is a word.
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.len / 8) }
    }
}

impl Drop for SharedMap {
    fn drop(&mut self) {
        // SAFETY: this value's own mapping.
        unsafe { munmap(self.ptr.cast(), self.len) };
    }
}

/// A range this process can only read: writing it would end the process.
#[derive(Debug)]
pub struct SharedView(SharedMap);

impl SharedView {
    pub fn as_ptr(&self) -> *const u8 {
        self.0.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }

    /// Word `i` of the range, which the maker may change at any time.
    pub fn word(&self, i: usize) -> u64 {
        assert!(i < self.0.len / 8);
        // SAFETY: inside the mapping and aligned. A relaxed or acquiring load of a word does not write.
        unsafe { (*self.0.ptr.cast::<std::sync::atomic::AtomicU64>().add(i)).load(std::sync::atomic::Ordering::Acquire) }
    }
}

/// Starts `cmd` in a sandbox of its own, as a launcher may that shows a worker one card alone: the kernel then
/// lets it look into no process outside. False where the kernel has none.
#[cfg(test)]
pub(crate) fn sandboxed(cmd: &mut Command) -> bool {
    use std::ffi::c_long;
    unsafe extern "C" {
        fn syscall(n: c_long, ...) -> c_long;
        fn prctl(what: i32, ...) -> i32;
    }
    const CREATE: c_long = 444;
    const RESTRICT: c_long = 446;
    // SAFETY: asks for the version of Landlock.
    if unsafe { syscall(CREATE, std::ptr::null::<u64>(), 0usize, 1u32) } < 1 {
        eprintln!("NOT TESTED in a sandbox: the kernel of this host has no Landlock");
        return false;
    }
    // SAFETY: system calls only, on a value of this frame.
    unsafe {
        cmd.pre_exec(|| {
            let no_block_devices = 1u64 << 11;
            let rules = syscall(CREATE, &raw const no_block_devices, 8usize, 0u32);
            if rules < 0 || prctl(38, 1usize, 0usize, 0usize, 0usize) != 0 || syscall(RESTRICT, rules as i32, 0u32) != 0 {
                return Err(Error::last_os_error());
            }
            Ok(())
        });
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    /// Only a process it is passed to has it in a sandbox, and a number alone opens nothing.
    #[test]
    fn a_process_in_a_sandbox_inherits_what_it_was_passed() {
        let made = SharedMem::make(c"test", page()).unwrap();
        made.map(0, page(), &mut leave(1)).unwrap().as_mut_slice()[..4].copy_from_slice(b"here");
        let place = made.place();
        let (path, fd, _) = parts(&place).unwrap();
        let read = |path: &str, passed: bool| {
            let mut c = Command::new("head");
            c.args(["-c", "4", path]).stderr(std::process::Stdio::null());
            if passed {
                pass(&mut c, &place);
            }
            sandboxed(&mut c).then(|| c.output().unwrap().stdout)
        };
        let inherited = format!("/proc/self/fd/{fd}");
        if let Some(got) = read(&inherited, true) {
            assert_eq!(got, b"here");
            assert_eq!(read(&inherited, false).unwrap(), b"");
            assert_eq!(read(path, false).unwrap(), b"", "a sandbox keeps the maker's /proc shut");
        }
        let other = File::open("/dev/null").unwrap();
        let wrong = format!("{}#{}", path.replace(&fd.to_string(), &other.as_raw_fd().to_string()), id(&made.file).unwrap());
        assert!(held(&wrong).is_none() && SharedMem::at(&wrong).is_err());
        drop(made);
        assert!(SharedMem::at(&place).is_err());
    }

    fn leave(pages: u64) -> Admitted {
        Admitted::ask(pages * page(), 1 << 40).unwrap()
    }

    #[test]
    fn what_one_writes_the_other_reads_and_only_written_pages_take_memory() {
        let made = SharedMem::make(c"test", 100 * page()).unwrap();
        let there = SharedMem::open(&made.place(), 100 * page()).unwrap();
        let taken = |m: &SharedMem| std::os::unix::fs::MetadataExt::blocks(&m.file.metadata().unwrap()) * 512;
        assert_eq!(taken(&made), 0);
        let mut left = leave(2);
        let mut map = made.map(3 * page(), 5000, &mut left).unwrap();
        assert_eq!(left.left(), 2 * page() - 5000u64.next_multiple_of(page()));
        let view = there.look(3 * page(), 5000).unwrap();
        map.as_mut_slice().fill(7);
        assert!(view.as_slice().iter().all(|&b| b == 7));
        assert_eq!(taken(&there), 5000u64.next_multiple_of(page()));
        map.words()[1].store(9, Ordering::Release);
        assert_eq!((view.word(1), view.word(0)), (9, u64::from_le_bytes([7; 8])));
        drop(made); // (the memory lives on in the one that opened it)
        assert_eq!(view.word(1), 9);
        there.give_back(3 * page(), 2 * page()).unwrap();
        assert_eq!((taken(&there), view.word(0)), (0, 0));
    }

    #[test]
    fn a_range_outside_or_without_leave_is_refused() {
        let made = SharedMem::make(c"test", 4 * page()).unwrap();
        for (at, bytes) in [(0, 0), (1, 8), (3 * page(), page() + 1), (u64::MAX - page() + 1, page()), (4 * page(), 1)] {
            assert!(made.look(at, bytes).is_err() && made.give_back(at, bytes).is_err(), "{at} {bytes}");
        }
        assert!(made.map(0, 2 * page(), &mut leave(1)).unwrap_err().contains("not admitted"));
        assert!(SharedMem::open(&made.place(), 5 * page()).unwrap_err().contains("expected"));
        assert!(SharedMem::at("/proc/self/fd/none").is_err());
    }
}
