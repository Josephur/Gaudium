//! Whether a child of this process is still there, asked without its number's entry in procfs.
use crate::process::Child;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::sync::Arc;

unsafe extern "C" {
    fn waitid(kind: i32, id: u32, info: *mut [u64; 16], flags: i32) -> i32;
}

#[cfg(not(feature = "openrattle-native"))]
const P_PID: i32 = 1;
const P_PIDFD: i32 = 3;
const ECHILD: i32 = 10;

/// What tells whether one child is there, also once its owner has let go of the [`Child`].
#[derive(Clone, Debug)]
pub struct Presence(By);

#[derive(Clone, Debug)]
enum By {
    /// A handle that names this child only.
    Handle(Arc<File>),
    /// No descriptor was free for a handle. The number is the child's until somebody waits for it.
    #[cfg(not(feature = "openrattle-native"))]
    Number(u32),
    /// It had already been waited for.
    #[cfg(feature = "openrattle-native")]
    Gone,
}

impl Presence {
    /// Of a child that its owner has not waited for.
    #[cfg(feature = "openrattle-native")]
    pub fn of(child: &Child) -> Self {
        // (the handle of the launch: it takes no descriptor and stays bound to this child)
        Self(child.handle().map_or(By::Gone, By::Handle))
    }

    /// Of a child that its owner has not waited for.
    #[cfg(not(feature = "openrattle-native"))]
    pub fn of(child: &Child) -> Self {
        use std::os::fd::FromRawFd;
        const PIDFD_OPEN: i64 = 434;
        unsafe extern "C" {
            fn syscall(number: i64, ...) -> i64;
        }
        // SAFETY: two integers. The result is a new descriptor, closed on exec, or none.
        let fd = unsafe { syscall(PIDFD_OPEN, child.id() as i32, 0u32) };
        if fd < 0 {
            return Self(By::Number(child.id()));
        }
        // SAFETY: nobody else has this new descriptor.
        Self(By::Handle(Arc::new(unsafe { File::from_raw_fd(fd as i32) })))
    }

    /// Whether the child has not ended, down to its last thread. It takes no descriptor and leaves the child to
    /// whoever waits for it.
    // TODO(rusty-bends-overhaul): only the kernel's word that the child has ended, or is none of this process's,
    // makes it gone. Every other answer counts as a child that is there.
    pub fn there(&self) -> bool {
        match self.look() {
            Look::Error(e) => e != Some(ECHILD),
            Look::There => true,
            Look::Ended { .. } => false,
        }
    }

    /// Whether the child has ended by a signal or with another code than 0, for as long as nobody has waited for it.
    pub fn failed(&self) -> bool {
        matches!(self.look(), Look::Ended { well: false })
    }

    /// The child's kernel `pidfd` when available: becomes readable (`POLLIN`) once the child exits,
    /// without reaping it.
    pub fn raw_fd(&self) -> Option<i32> {
        match &self.0 {
            By::Handle(handle) => Some(handle.as_raw_fd()),
            #[cfg(not(feature = "openrattle-native"))]
            By::Number(_) => None,
            #[cfg(feature = "openrattle-native")]
            By::Gone => None,
        }
    }

    fn look(&self) -> Look {
        // WNOHANG | WEXITED | WNOWAIT | __WALL
        const LOOK: i32 = 1 | 4 | 0x0100_0000 | 0x4000_0000;
        const CLD_EXITED: u32 = 1;
        let (kind, id) = match &self.0 {
            By::Handle(handle) => (P_PIDFD, handle.as_raw_fd() as u32),
            #[cfg(not(feature = "openrattle-native"))]
            By::Number(pid) => (P_PID, *pid),
            #[cfg(feature = "openrattle-native")]
            By::Gone => return Look::Error(Some(ECHILD)),
        };
        // The kernel's `siginfo_t`: at byte 8 how the child ended, at 16 its number, 0 for none, at 24 its code.
        let mut info = [0u64; 16];
        // SAFETY: `info` has the 128 bytes of a `siginfo_t`.
        if unsafe { waitid(kind, id, &mut info, LOOK) } != 0 {
            Look::Error(crate::c_error::last().raw_os_error())
        } else if info[2] as u32 == 0 {
            Look::There
        } else {
            Look::Ended { well: info[1] as u32 == CLD_EXITED && info[3] as u32 == 0 }
        }
    }
}

/// What the kernel says about a child.
enum Look {
    There,
    Ended { well: bool },
    Error(Option<i32>),
}
