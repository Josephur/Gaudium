//! The calls of the vendor's SCAL library that the network DMA transport needs, resolved at run time.

use super::*;

// ---- the runtime's scheduler-access library (the copy the runtime already loaded) ----

pub(super) type Handle = *mut c_void;

/// Room after each structure the library fills: a newer library whose structure grew writes
/// into the padding, not past it.
const PAD: usize = 512;

#[repr(C)]
pub(super) struct StreamInfo {
    pub(super) name: *const c_char,
    pub(super) scheduler: Handle,
    pub(super) index: c_uint,
    pub(super) kind: c_uint,
    pub(super) current_pi: c_uint,
    pub(super) control_core_buffer: Handle,
    pub(super) submission_alignment: c_uint,
    pub(super) command_alignment: c_uint,
    pub(super) priority: c_uint,
    pub(super) direct_mode: bool,
    pub(super) fence_counter_address: u64,
    pub(super) _pad: [u8; PAD],
}

#[repr(C)]
pub(super) struct BufferInfo {
    pub(super) pool: Handle,
    pub(super) core_address: u32,
    pub(super) host_address: *mut c_void,
    pub(super) device_address: u64,
    pub(super) _pad: [u8; PAD],
}

#[repr(C)]
pub(super) struct CoreInfo {
    pub(super) scal: Handle,
    pub(super) name: *const c_char,
    pub(super) idx: c_uint,
    pub(super) dccm_message_queue_address: u64,
    pub(super) _pad: [u8; PAD],
}

#[repr(C)]
pub(super) struct SoPoolInfo {
    pub(super) scal: Handle,
    pub(super) sm_index: c_uint,
    pub(super) sm_base_addr: u64,
    pub(super) name: *const c_char,
    pub(super) size: c_uint,
    pub(super) base_idx: c_uint,
    pub(super) dcore_index: c_uint,
    pub(super) _pad: [u8; PAD],
}

#[repr(C)]
pub(super) struct SmInfo {
    pub(super) idx: c_uint,
    pub(super) objs: *mut u32,
    pub(super) glbl: *mut u32,
    pub(super) _pad: [u8; PAD],
}

pub(super) struct Scal {
    pub(super) lib: Handle,
    pub(super) get_handle_from_fd: unsafe extern "C" fn(c_int, *mut Handle) -> c_int,
    pub(super) get_pool_handle_by_name: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> c_int,
    pub(super) control_core_get_info: unsafe extern "C" fn(Handle, *mut CoreInfo) -> c_int,
    pub(super) get_stream_handle_by_name: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> c_int,
    pub(super) stream_set_commands_buffer: unsafe extern "C" fn(Handle, Handle) -> c_int,
    pub(super) stream_submit: unsafe extern "C" fn(Handle, c_uint, c_uint) -> c_int,
    pub(super) stream_get_info: unsafe extern "C" fn(Handle, *mut StreamInfo) -> c_int,
    pub(super) get_so_pool_handle_by_name: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> c_int,
    pub(super) so_pool_get_info: unsafe extern "C" fn(Handle, *mut SoPoolInfo) -> c_int,
    pub(super) get_sm_info: unsafe extern "C" fn(Handle, c_uint, *mut SmInfo) -> c_int,
    pub(super) allocate_buffer: unsafe extern "C" fn(Handle, u64, *mut Handle) -> c_int,
    pub(super) free_buffer: unsafe extern "C" fn(Handle) -> c_int,
    pub(super) buffer_get_info: unsafe extern "C" fn(Handle, *mut BufferInfo) -> c_int,
    pub(super) write_mapped_reg: unsafe extern "C" fn(*mut u32, u32),
    pub(super) read_mapped_reg: unsafe extern "C" fn(*mut u32) -> u32,
}

const RTLD_NOW: c_int = 2;
const RTLD_NOLOAD: c_int = 4;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

impl Scal {
    pub(super) fn load() -> Result<Self, String> {
        let name = CString::new("libscal.so").unwrap();
        // SAFETY: RTLD_NOLOAD only returns the copy the runtime already loaded; nothing new runs.
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_NOLOAD) };
        if lib.is_null() {
            return Err("the runtime's scheduler-access library is not loaded".into());
        }
        fn sym<T: Copy>(lib: Handle, name: &str) -> Result<T, String> {
            let c = CString::new(name).unwrap();
            // SAFETY: valid handle and symbol name.
            let p = unsafe { dlsym(lib, c.as_ptr()) };
            if p.is_null() {
                return Err(format!("{name} not found in the scheduler-access library"));
            }
            debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
            // SAFETY: `T` is a function pointer type of the library's documented signature.
            Ok(unsafe { std::mem::transmute_copy(&p) })
        }
        let load = || -> Result<Self, String> {
            Ok(Self {
                lib,
                get_handle_from_fd: sym(lib, "scal_get_handle_from_fd")?,
                get_pool_handle_by_name: sym(lib, "scal_get_pool_handle_by_name")?,
                control_core_get_info: sym(lib, "scal_control_core_get_info")?,
                get_stream_handle_by_name: sym(lib, "scal_get_stream_handle_by_name")?,
                stream_set_commands_buffer: sym(lib, "scal_stream_set_commands_buffer")?,
                stream_submit: sym(lib, "scal_stream_submit")?,
                stream_get_info: sym(lib, "scal_stream_get_info")?,
                get_so_pool_handle_by_name: sym(lib, "scal_get_so_pool_handle_by_name")?,
                so_pool_get_info: sym(lib, "scal_so_pool_get_info")?,
                get_sm_info: sym(lib, "scal_get_sm_info")?,
                allocate_buffer: sym(lib, "scal_allocate_buffer")?,
                free_buffer: sym(lib, "scal_free_buffer")?,
                buffer_get_info: sym(lib, "scal_buffer_get_info")?,
                write_mapped_reg: sym(lib, "scal_write_mapped_reg")?,
                read_mapped_reg: sym(lib, "scal_read_mapped_reg")?,
            })
        };
        load().inspect_err(|_| {
            // SAFETY: matches the dlopen above (a reference count only).
            unsafe { dlclose(lib) };
        })
    }
}

impl Drop for Scal {
    fn drop(&mut self) {
        // SAFETY: matches the dlopen in `load` (a reference count only).
        unsafe { dlclose(self.lib) };
    }
}
