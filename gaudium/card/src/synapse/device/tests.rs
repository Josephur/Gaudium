use super::*;
use crate::synapse::ffi::*;
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_uint};

#[derive(Default)]
pub struct MockLog {
    pub synced_streams: Vec<usize>,
    pub fail_stream_sync: Vec<(usize, SynStatus)>,
    pub fail_event_sync: Option<SynStatus>,
    pub fail_mem_copy: Option<SynStatus>,
    pub mem_copy_calls: usize,
    pub fail_mem_copy_on_call: Option<(usize, SynStatus)>,
    pub host_allocs: Vec<Vec<u8>>,
    pub device_frees: usize,
    pub stream_destroys: usize,
    pub device_releases: usize,
    pub syn_destroys: usize,
    pub host_frees: usize,
    pub host_unmaps: usize,
    pub event_destroys: usize,
    pub recipe_destroys: usize,
    pub launch_calls: usize,
    pub fail_launch_on_call: Option<(usize, SynStatus)>,
    /// The streams `synStreamQuery` was called for, in order ([`mock_api_with_query`]).
    pub queried_streams: Vec<usize>,
    pub event_queries: usize,
    pub event_syncs: usize,
    /// What the query calls return (`None`: `synSuccess`).
    pub query_status: Option<SynStatus>,
}

thread_local! {
    pub static MOCK: RefCell<MockLog> = RefCell::new(MockLog::default());
}

unsafe extern "C" fn stub_ok0() -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_syn_destroy() -> SynStatus {
    MOCK.with(|m| m.borrow_mut().syn_destroys += 1);
    SYN_SUCCESS
}
unsafe extern "C" fn stub_driver_ver(_: *mut c_char, _: c_int) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_acq(_: *mut SynDeviceId, _: u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_release(_: SynDeviceId) -> SynStatus {
    MOCK.with(|m| m.borrow_mut().device_releases += 1);
    SYN_SUCCESS
}
unsafe extern "C" fn stub_mem_info(_: SynDeviceId, _: *mut u64, _: *mut u64) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_dmalloc(_: SynDeviceId, _: u64, _: u64, _: u32, _: *mut u64) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_dfree(_: SynDeviceId, _: u64, _: u32) -> SynStatus {
    MOCK.with(|m| m.borrow_mut().device_frees += 1);
    SYN_SUCCESS
}
unsafe extern "C" fn stub_host_map(_: SynDeviceId, _: u64, _: *const c_void) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_host_unmap(_: SynDeviceId, _: *const c_void) -> SynStatus {
    MOCK.with(|m| m.borrow_mut().host_unmaps += 1);
    SYN_SUCCESS
}
unsafe extern "C" fn stub_host_malloc(
    _: SynDeviceId,
    size: u64,
    _: u32,
    out: *mut *mut c_void,
) -> SynStatus {
    if !out.is_null() {
        let n = usize::try_from(size).unwrap_or(0).max(1);
        let mut buf = vec![0x5Au8; n];
        let ptr = buf.as_mut_ptr() as *mut c_void;
        MOCK.with(|m| m.borrow_mut().host_allocs.push(buf));
        // SAFETY: `out` is a valid caller slot and `buf` lives in `MOCK` until reset.
        unsafe {
            *out = ptr;
        }
    }
    SYN_SUCCESS
}
unsafe extern "C" fn stub_host_free(_: SynDeviceId, _: *const c_void, _: u32) -> SynStatus {
    MOCK.with(|m| m.borrow_mut().host_frees += 1);
    SYN_SUCCESS
}
unsafe extern "C" fn stub_stream_create(_: *mut SynStreamHandle, _: SynDeviceId, _: u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_stream_destroy(_: SynStreamHandle) -> SynStatus {
    MOCK.with(|m| m.borrow_mut().stream_destroys += 1);
    SYN_SUCCESS
}
unsafe extern "C" fn stub_stream_sync(s: SynStreamHandle) -> SynStatus {
    let id = s as usize;
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        st.synced_streams.push(id);
        st.fail_stream_sync
            .iter()
            .find(|&&(target, _)| target == id)
            .map_or(SYN_SUCCESS, |&(_, code)| code)
    })
}
unsafe extern "C" fn stub_stream_wait(_: SynStreamHandle, _: SynEventHandle, _: u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_ev_create(out: *mut SynEventHandle, _: SynDeviceId, _: u32) -> SynStatus {
    if !out.is_null() {
        // SAFETY: Valid caller output slot in tests; `stub_ev_destroy` never dereferences it.
        unsafe {
            *out = 1usize as SynEventHandle;
        }
    }
    SYN_SUCCESS
}
unsafe extern "C" fn stub_ev_destroy(_: SynEventHandle) -> SynStatus {
    MOCK.with(|m| m.borrow_mut().event_destroys += 1);
    SYN_SUCCESS
}
unsafe extern "C" fn stub_ev_record(_: SynEventHandle, _: SynStreamHandle) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_ev_sync(_: SynEventHandle) -> SynStatus {
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        st.event_syncs += 1;
        st.fail_event_sync.unwrap_or(SYN_SUCCESS)
    })
}
unsafe extern "C" fn stub_stream_query(s: SynStreamHandle) -> SynStatus {
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        st.queried_streams.push(s as usize);
        st.query_status.unwrap_or(SYN_SUCCESS)
    })
}
unsafe extern "C" fn stub_ev_query(_: SynEventHandle) -> SynStatus {
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        st.event_queries += 1;
        st.query_status.unwrap_or(SYN_SUCCESS)
    })
}
unsafe extern "C" fn stub_ev_elapsed(_: *mut u64, _: SynEventHandle, _: SynEventHandle) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_memcpy(_: SynStreamHandle, _: u64, _: u64, _: u64, _: u32) -> SynStatus {
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        st.mem_copy_calls += 1;
        let call = st.mem_copy_calls;
        if let Some((target_call, code)) = st.fail_mem_copy_on_call {
            if call == target_call {
                return code;
            }
        }
        st.fail_mem_copy.unwrap_or(SYN_SUCCESS)
    })
}
unsafe extern "C" fn stub_memset(_: u64, _: u32, _: usize, _: SynStreamHandle) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_g_create(_: *mut SynGraphHandle, _: u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_g_destroy(_: SynGraphHandle) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_g_compile(
    out: *mut SynRecipeHandle,
    _: SynGraphHandle,
    _: *const c_char,
    _: *const c_char,
) -> SynStatus {
    if !out.is_null() {
        // SAFETY: Valid caller output slot in tests; `stub_r_destroy` never dereferences it.
        unsafe {
            *out = 1usize as SynRecipeHandle;
        }
    }
    SYN_SUCCESS
}
unsafe extern "C" fn stub_g_attr(_: SynGraphHandle, _: *const u32, _: *const u64, _: u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_sec_create(_: *mut SynSectionHandle, _: u64, _: SynGraphHandle) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_sec_bool(_: SynSectionHandle, _: bool) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_sec_destroy(_: SynSectionHandle) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_t_create(
    _: *mut SynTensor,
    _: SynGraphHandle,
    _: u32,
    _: *const c_char,
) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_t_assign(_: SynTensor, _: SynSectionHandle, _: u64) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_t_geom(_: SynTensor, _: *const SynTensorGeometry, _: u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_t_dtype(_: SynTensor, _: u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_t_layout(_: SynTensor, _: *const SynTensorDeviceFullLayout) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_t_perm(_: SynTensor, _: i8) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_t_destroy(_: SynTensor) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_node_create(
    _: SynGraphHandle,
    _: *const SynTensor,
    _: *const SynTensor,
    _: u32,
    _: u32,
    _: *const c_void,
    _: c_uint,
    _: *const c_char,
    _: *const c_char,
    _: *mut SynNodeId,
    _: *const *const c_char,
    _: *const *const c_char,
) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_node_dep(
    _: SynGraphHandle,
    _: *const SynNodeId,
    _: *const SynNodeId,
    _: u32,
    _: u32,
) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_r_path(_: SynRecipeHandle, _: *const c_char) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_r_deser(_: *mut SynRecipeHandle, _: *const c_char) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_r_destroy(_: SynRecipeHandle) -> SynStatus {
    MOCK.with(|m| m.borrow_mut().recipe_destroys += 1);
    SYN_SUCCESS
}
unsafe extern "C" fn stub_r_attr(
    _: *mut u64,
    _: *const u32,
    _: c_uint,
    _: SynRecipeHandle,
) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_ws_size(_: *mut u64, _: SynRecipeHandle) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_ret_amt(_: SynRecipeHandle, _: *mut u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_ret_ids(_: SynRecipeHandle, _: *mut u64, _: u32) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_ret_info(
    _: SynRecipeHandle,
    _: u32,
    _: *mut SynRetrievedLaunchTensorInfoExt,
) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_launch(
    _: SynStreamHandle,
    _: *const SynLaunchTensorInfoExt,
    _: u32,
    _: u64,
    _: SynRecipeHandle,
    _: *mut SynEventHandle,
    _: u32,
    _: u32,
) -> SynStatus {
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        st.launch_calls += 1;
        if let Some((target, code)) = st.fail_launch_on_call {
            if st.launch_calls == target {
                return code;
            }
        }
        SYN_SUCCESS
    })
}
unsafe extern "C" fn stub_cfg_set(_: *const c_char, _: *const c_char) -> SynStatus {
    SYN_SUCCESS
}
unsafe extern "C" fn stub_cfg_get(_: *const c_char, _: *mut c_char, _: u64) -> SynStatus {
    SYN_SUCCESS
}

/// [`mock_api`] is a runtime without the query calls (`None`, the zeroed fields); this one
/// has them, for the `--busy-wait` tests.
pub fn mock_api_with_query() -> Arc<SynapseApi> {
    let mut api = mock_api();
    let a = Arc::get_mut(&mut api).expect("a fresh mock");
    a.syn_stream_query = Some(stub_stream_query);
    a.syn_event_query = Some(stub_ev_query);
    api
}

pub fn mock_api() -> Arc<SynapseApi> {
    let mut slot = std::mem::MaybeUninit::<SynapseApi>::zeroed();
    let p = slot.as_mut_ptr();
    // SAFETY: All `pub` fields are initialized below; the sole private `handle` pointer
    // remains null, which `SynapseApi::drop` checks before calling `dlclose`.
    unsafe {
        std::ptr::addr_of_mut!((*p).syn_initialize).write(stub_ok0);
        std::ptr::addr_of_mut!((*p).syn_destroy).write(stub_syn_destroy);
        std::ptr::addr_of_mut!((*p).syn_driver_get_version).write(stub_driver_ver);
        std::ptr::addr_of_mut!((*p).syn_device_acquire_by_type).write(stub_acq);
        std::ptr::addr_of_mut!((*p).syn_device_release).write(stub_release);
        std::ptr::addr_of_mut!((*p).syn_device_get_memory_info).write(stub_mem_info);
        std::ptr::addr_of_mut!((*p).syn_device_malloc).write(stub_dmalloc);
        std::ptr::addr_of_mut!((*p).syn_device_free).write(stub_dfree);
        std::ptr::addr_of_mut!((*p).syn_host_map).write(stub_host_map);
        std::ptr::addr_of_mut!((*p).syn_host_unmap).write(stub_host_unmap);
        std::ptr::addr_of_mut!((*p).syn_host_malloc).write(stub_host_malloc);
        std::ptr::addr_of_mut!((*p).syn_host_free).write(stub_host_free);
        std::ptr::addr_of_mut!((*p).syn_stream_create_generic).write(stub_stream_create);
        std::ptr::addr_of_mut!((*p).syn_stream_destroy).write(stub_stream_destroy);
        std::ptr::addr_of_mut!((*p).syn_stream_synchronize).write(stub_stream_sync);
        std::ptr::addr_of_mut!((*p).syn_stream_wait_event).write(stub_stream_wait);
        std::ptr::addr_of_mut!((*p).syn_event_create).write(stub_ev_create);
        std::ptr::addr_of_mut!((*p).syn_event_destroy).write(stub_ev_destroy);
        std::ptr::addr_of_mut!((*p).syn_event_record).write(stub_ev_record);
        std::ptr::addr_of_mut!((*p).syn_event_synchronize).write(stub_ev_sync);
        std::ptr::addr_of_mut!((*p).syn_event_elapsed_time).write(stub_ev_elapsed);
        std::ptr::addr_of_mut!((*p).syn_mem_copy_async).write(stub_memcpy);
        std::ptr::addr_of_mut!((*p).syn_memset_d32_async).write(stub_memset);
        std::ptr::addr_of_mut!((*p).syn_graph_create).write(stub_g_create);
        std::ptr::addr_of_mut!((*p).syn_graph_destroy).write(stub_g_destroy);
        std::ptr::addr_of_mut!((*p).syn_graph_compile).write(stub_g_compile);
        std::ptr::addr_of_mut!((*p).syn_graph_set_attribute).write(stub_g_attr);
        std::ptr::addr_of_mut!((*p).syn_section_create).write(stub_sec_create);
        std::ptr::addr_of_mut!((*p).syn_section_set_persistent).write(stub_sec_bool);
        std::ptr::addr_of_mut!((*p).syn_section_set_rmw).write(stub_sec_bool);
        std::ptr::addr_of_mut!((*p).syn_section_destroy).write(stub_sec_destroy);
        std::ptr::addr_of_mut!((*p).syn_tensor_handle_create).write(stub_t_create);
        std::ptr::addr_of_mut!((*p).syn_tensor_assign_to_section).write(stub_t_assign);
        std::ptr::addr_of_mut!((*p).syn_tensor_set_geometry).write(stub_t_geom);
        std::ptr::addr_of_mut!((*p).syn_tensor_set_device_data_type).write(stub_t_dtype);
        std::ptr::addr_of_mut!((*p).syn_tensor_set_device_full_layout).write(stub_t_layout);
        std::ptr::addr_of_mut!((*p).syn_tensor_set_allow_permutation).write(stub_t_perm);
        std::ptr::addr_of_mut!((*p).syn_tensor_destroy).write(stub_t_destroy);
        std::ptr::addr_of_mut!((*p).syn_node_create_with_id).write(stub_node_create);
        std::ptr::addr_of_mut!((*p).syn_node_dependency_set).write(stub_node_dep);
        std::ptr::addr_of_mut!((*p).syn_node_set_user_programmability).write(None);
        std::ptr::addr_of_mut!((*p).syn_recipe_serialize).write(stub_r_path);
        std::ptr::addr_of_mut!((*p).syn_recipe_deserialize).write(stub_r_deser);
        std::ptr::addr_of_mut!((*p).syn_recipe_destroy).write(stub_r_destroy);
        std::ptr::addr_of_mut!((*p).syn_recipe_get_attribute).write(stub_r_attr);
        std::ptr::addr_of_mut!((*p).syn_workspace_get_size).write(stub_ws_size);
        std::ptr::addr_of_mut!((*p).syn_tensor_retrieve_launch_amount).write(stub_ret_amt);
        std::ptr::addr_of_mut!((*p).syn_tensor_retrieve_launch_ids).write(stub_ret_ids);
        std::ptr::addr_of_mut!((*p).syn_tensor_retrieve_launch_info_by_id_ext).write(stub_ret_info);
        std::ptr::addr_of_mut!((*p).syn_launch_with_external_events_ext).write(stub_launch);
        std::ptr::addr_of_mut!((*p).syn_configuration_set).write(stub_cfg_set);
        std::ptr::addr_of_mut!((*p).syn_configuration_get).write(stub_cfg_get);
        Arc::new(slot.assume_init())
    }
}

pub fn mock_device(api: Arc<SynapseApi>, extra_stream: usize) -> HpuDevice {
    let mut guard = DeviceGuard::new();
    guard.transition(DevEvent::EvSynInit).unwrap();
    guard.transition(DevEvent::EvDevAcquire).unwrap();
    guard.transition(DevEvent::EvStreamsCreate).unwrap();
    HpuDevice {
        live: Arc::new(crate::live_report::LiveReporter::disabled()),
        api,
        guard,
        dev_id: 0,
        compute: 1usize as SynStreamHandle,
        compute2: 2usize as SynStreamHandle,
        h2d: 3usize as SynStreamHandle,
        d2h: 4usize as SynStreamHandle,
        extra: if extra_stream == 0 {
            Vec::new()
        } else {
            vec![extra_stream as SynStreamHandle]
        },
        ledger: HbmLedgerGuard::new(),
        allocs: vec![HbmAllocRecord {
            addr: 0x1000,
            bytes: 4096,
            category: HbmCat::CatOther,
            label: "test".into(),
        }],
        shared_ws_addr: 0,
        shared_ws_size: 0,
        open: Arc::new(AtomicBool::new(true)),
        net_edma: None,
        flight: None,
        nic: None,
        mme: None,
        undrained: Arc::new(AtomicBool::new(false)),
        teardown_err: Arc::new(std::sync::Mutex::new(None)),
    }
}

#[test]
fn hbm_arena_suballocates_aligned_and_checks_bounds() {
    let mut arena = HbmArena::new(0x1000_0000, 8192);
    let (a0, o0) = arena.suballoc(100, 128).unwrap();
    assert_eq!((a0, o0), (0x1000_0000, 0));
    let (a1, o1) = arena.suballoc(4096, 4096).unwrap();
    assert_eq!((a1, o1), (0x1000_1000, 4096));
    assert!(arena.suballoc(1, 128).is_err()); // 4096 + 4096 == 8192 full!
}

#[test]
fn pinned_buf_leak_for_teardown_keeps_slices_sound_and_skips_free() {
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let api = mock_api();
    let mut backing = vec![0xABu8; 64];
    let mut pinned = PinnedBuf {
        api: Arc::clone(&api),
        dev_id: 0,
        ptr: backing.as_mut_ptr(),
        len: backing.len(),
        leaked: AtomicBool::new(false),
    };
    assert_eq!(pinned.len(), 64);
    assert_eq!(pinned.as_slice().len(), 64);
    pinned.leak_for_device_teardown();
    assert!(pinned.is_empty());
    assert_eq!(pinned.as_slice(), &[]);
    assert_eq!(pinned.as_mut_slice(), &[]);
    drop(pinned);
    assert_eq!(MOCK.with(|m| m.borrow().host_frees), 0);

    // Normal PinnedBuf frees on drop.
    let normal = PinnedBuf {
        api,
        dev_id: 0,
        ptr: backing.as_mut_ptr(),
        len: backing.len(),
        leaked: AtomicBool::new(false),
    };
    drop(normal);
    assert_eq!(MOCK.with(|m| m.borrow().host_frees), 1);
}

#[test]
fn sync_all_visits_every_stream_even_after_failures() {
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(1, 11), (3, 33)];
        *m.borrow_mut() = st;
    });
    let api = mock_api();
    let dev = mock_device(api, 5);
    let err = dev.sync_all().unwrap_err();
    assert_eq!(
        err,
        SynapseError::Status {
            op: "synStreamSynchronize",
            code: 11
        }
    );
    assert!(dev.is_undrained());
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        assert_eq!(st.synced_streams, vec![1, 2, 3, 4, 5]);
        // Clear injected failure so `Drop` takes the clean path here.
        st.fail_stream_sync.clear();
    });
    drop(dev);
}

/// `--busy-wait`: the blocking wait is called once per wait whatever the spin saw, and its
/// status is the wait's, so a failed device is reported and poisoned as without the option.
#[test]
fn busy_wait_keeps_the_blocking_wait_and_its_errors() {
    // the budget is process-wide; a runtime without the query calls (every other test's
    // `mock_api`) never polls, so setting it here changes no other test
    crate::synapse::wait_poll::configure(2_000);

    // 1. the work has finished at the first poll: one query, then the blocking call
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let api = mock_api_with_query();
    let dev = mock_device(Arc::clone(&api), 0);
    unsafe { dev.sync_stream(dev.compute_stream()) }.unwrap();
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.queried_streams, vec![1]);
        assert_eq!(st.synced_streams, vec![1]);
    });

    // 2. a device that never finishes: the spin ends at the budget and the blocking call's
    // failure is the wait's, with its own operation name and code
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        *st = MockLog::default();
        st.query_status = Some(SYN_BUSY);
        st.fail_stream_sync = vec![(1, 17)];
    });
    let t0 = std::time::Instant::now();
    let err = unsafe { dev.sync_stream(dev.compute_stream()) }.unwrap_err();
    assert!(t0.elapsed() >= std::time::Duration::from_micros(2_000));
    assert_eq!(
        err,
        SynapseError::Status {
            op: "synStreamSynchronize",
            code: 17
        }
    );
    assert!(dev.is_undrained());
    MOCK.with(|m| {
        let st = m.borrow();
        assert!(st.queried_streams.len() > 1);
        assert_eq!(st.synced_streams, vec![1]);
    });

    // 3. the device is now undrained: later waits block without a poll
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        st.queried_streams.clear();
        st.synced_streams.clear();
    });
    assert!(unsafe { dev.sync_stream(dev.compute_stream()) }.is_err());
    let ev = dev.create_event(false).unwrap();
    ev.synchronize().unwrap();
    MOCK.with(|m| {
        let st = m.borrow();
        assert!(st.queried_streams.is_empty());
        assert_eq!(st.event_queries, 0);
        assert_eq!(st.synced_streams, vec![1]);
        assert_eq!(st.event_syncs, 1);
    });
    drop(ev);
    drop(dev);

    // 4. an event wait: a failing query is called once, and the blocking call's failure
    // is the wait's
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        *st = MockLog::default();
        st.query_status = Some(17);
        st.fail_event_sync = Some(SYN_FAIL);
    });
    let dev = mock_device(Arc::clone(&api), 0);
    let ev = dev.create_event(false).unwrap();
    assert_eq!(
        ev.synchronize().unwrap_err(),
        SynapseError::Status {
            op: "synEventSynchronize",
            code: SYN_FAIL
        }
    );
    MOCK.with(|m| {
        let mut st = m.borrow_mut();
        assert_eq!(st.event_queries, 1);
        assert_eq!(st.event_syncs, 1);
        st.fail_event_sync = None;
        st.query_status = None;
    });
    // a finished event: one query, one blocking call
    ev.synchronize().unwrap();
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.event_queries, 2);
        assert_eq!(st.event_syncs, 2);
    });
    drop(ev);
    drop(dev);
}

#[test]
fn device_drop_skips_frees_and_stream_destroys_when_undrained_or_sync_fails() {
    // Case 1: upper layer marks undrained even though stream sync returns 0.
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let api = mock_api();
    let dev = mock_device(Arc::clone(&api), 0);
    dev.mark_undrained();
    drop(dev);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.device_frees, 0);
        assert_eq!(st.stream_destroys, 0);
        assert_eq!(st.device_releases, 1);
        assert_eq!(st.syn_destroys, 1);
    });

    // Case 2: `synStreamSynchronize` fails on one stream during `drain_all()`.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(1, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev2 = mock_device(Arc::clone(&api), 0);
    drop(dev2);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.synced_streams, vec![1, 2, 3, 4]);
        assert_eq!(st.device_frees, 0);
        assert_eq!(st.stream_destroys, 0);
        assert_eq!(st.device_releases, 1);
        assert_eq!(st.syn_destroys, 1);
    });

    // Case 3: healthy drain frees HBM allocations and destroys all streams.
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let dev3 = mock_device(api, 0);
    drop(dev3);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.synced_streams, vec![1, 2, 3, 4]);
        assert_eq!(st.device_frees, 1);
        assert_eq!(st.stream_destroys, 4);
        assert_eq!(st.device_releases, 1);
        assert_eq!(st.syn_destroys, 1);
    });
}

#[test]
fn dma_helpers_preserve_staging_and_mark_undrained_on_sync_failure() {
    let api = mock_api();

    // 1a. `copy_h2d_sync`: enqueue failure frees temp stage without marking undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_mem_copy = Some(SYN_FAIL);
        *m.borrow_mut() = st;
    });
    let dev1 = mock_device(Arc::clone(&api), 0);
    assert!(dev1.copy_h2d_sync(&[1, 2, 3, 4], 0x1000).is_err());
    assert!(!dev1.is_undrained());
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 1));
    drop(dev1);

    // 1b. `copy_h2d_sync`: post-enqueue sync failure preserves temp stage and marks undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev2 = mock_device(Arc::clone(&api), 0);
    assert!(dev2.copy_h2d_sync(&[1, 2, 3, 4], 0x1000).is_err());
    assert!(dev2.is_undrained());
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev2);

    // 2a. `copy_d2h_sync`: enqueue failure frees temp stage without marking undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_mem_copy = Some(SYN_FAIL);
        *m.borrow_mut() = st;
    });
    let dev3 = mock_device(Arc::clone(&api), 0);
    let mut out3 = [0x11u8; 4];
    assert!(dev3.copy_d2h_sync(0x1000, &mut out3).is_err());
    assert!(!dev3.is_undrained());
    assert_eq!(out3, [0x11u8; 4]);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 1));
    drop(dev3);

    // 2b. `copy_d2h_sync`: post-enqueue sync failure preserves temp stage, leaves `dst` untouched,
    // and marks undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(4, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev4 = mock_device(Arc::clone(&api), 0);
    let mut out4 = [0x22u8; 4];
    assert!(dev4.copy_d2h_sync(0x1000, &mut out4).is_err());
    assert!(dev4.is_undrained());
    assert_eq!(out4, [0x22u8; 4]);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev4);

    // 3. `upload_h2d_chunked`: post-enqueue H2D sync failure leaks `stage` and marks undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev5 = mock_device(Arc::clone(&api), 0);
    let mut stage5 = dev5.alloc_pinned(64).unwrap();
    assert!(dev5.upload_h2d_chunked(&[7u8; 16], 0x2000, &mut stage5).is_err());
    assert!(dev5.is_undrained());
    assert!(stage5.is_empty());
    drop(stage5);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev5);

    // 4. `zero_hbm_chunked`: compute sync failure marks undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(1, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev6 = mock_device(Arc::clone(&api), 0);
    let zero_stage = dev6.alloc_pinned(64).unwrap();
    assert!(dev6.zero_hbm_chunked(0x3000, 16, &zero_stage).is_err());
    assert!(dev6.is_undrained());
    drop(zero_stage);
    drop(dev6);

    // 5. `copy_h2d_pinned_sync`: post-enqueue H2D sync failure leaks `src`, rejects reuse,
    // and skips `synHostFree` on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev7 = mock_device(Arc::clone(&api), 0);
    let mut buf7 = dev7.alloc_pinned(64).unwrap();
    assert!(dev7.copy_h2d_pinned_sync(&buf7, 8, 0x4000).is_err());
    assert!(dev7.is_undrained());
    assert!(buf7.is_empty());
    assert!(matches!(
        dev7.copy_h2d_pinned_sync(&buf7, 4, 0x4000),
        Err(SynapseError::InvalidArg(_))
    ));
    assert!(matches!(
        dev7.upload_h2d_chunked(&[1u8; 8], 0x4000, &mut buf7),
        Err(SynapseError::InvalidArg(_))
    ));
    assert!(dev7.upload_h2d_chunked(&[], 0x4000, &mut buf7).is_ok());
    drop(buf7);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev7);

    // 6a. `copy_h2d_pinned_batch_sync`: mid-batch enqueue failure with failing H2D prefix drain
    // marks undrained, leaks `src`, and skips `synHostFree` on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_mem_copy_on_call = Some((2, SYN_FAIL));
        st.fail_stream_sync = vec![(3, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev8 = mock_device(Arc::clone(&api), 0);
    let buf8 = dev8.alloc_pinned(64).unwrap();
    assert!(matches!(
        dev8.copy_h2d_pinned_batch_sync(&buf8, &[(0, 4, 0x5000), (8, 4, 0x5010)]),
        Err(SynapseError::Guard(_))
    ));
    assert!(dev8.is_undrained());
    assert!(buf8.is_empty());
    drop(buf8);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev8);

    // 6b. `copy_h2d_pinned_batch_sync`: mid-batch enqueue failure with clean H2D prefix drain
    // does NOT mark undrained and frees `src` on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_mem_copy_on_call = Some((2, SYN_FAIL));
        *m.borrow_mut() = st;
    });
    let dev9 = mock_device(Arc::clone(&api), 0);
    let buf9 = dev9.alloc_pinned(64).unwrap();
    assert!(matches!(
        dev9.copy_h2d_pinned_batch_sync(&buf9, &[(0, 4, 0x5000), (8, 4, 0x5010)]),
        Err(SynapseError::Status { .. })
    ));
    assert!(!dev9.is_undrained());
    assert!(!buf9.is_empty());
    drop(buf9);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 1));
    drop(dev9);

    // 6c. `copy_h2d_pinned_batch_sync`: final H2D sync failure marks undrained and skips
    // `synHostFree` on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev10 = mock_device(Arc::clone(&api), 0);
    let buf10 = dev10.alloc_pinned(64).unwrap();
    assert!(
        dev10
            .copy_h2d_pinned_batch_sync(&buf10, &[(0, 4, 0x5000), (8, 4, 0x5010)])
            .is_err()
    );
    assert!(dev10.is_undrained());
    assert!(buf10.is_empty());
    drop(buf10);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev10);

    // 7. `copy_d2h_pinned_sync`: post-enqueue D2H sync failure marks undrained, leaks `dst`,
    // rejects reuse, and skips `synHostFree` on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(4, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev11 = mock_device(Arc::clone(&api), 0);
    let mut buf11 = dev11.alloc_pinned(64).unwrap();
    assert!(dev11.copy_d2h_pinned_sync(0x6000, &mut buf11, 8).is_err());
    assert!(dev11.is_undrained());
    assert!(buf11.is_empty());
    assert!(matches!(
        dev11.copy_d2h_pinned_sync(0x6000, &mut buf11, 4),
        Err(SynapseError::InvalidArg(_))
    ));
    drop(buf11);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev11);

    // 8. `zero_hbm_chunked` H2D tail: compute sync succeeds, H2D tail sync fails -> undrained,
    // `zero_stage` leaked, and `synHostFree` skipped on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev12 = mock_device(Arc::clone(&api), 0);
    let zero_stage12 = dev12.alloc_pinned(64).unwrap();
    assert!(dev12.zero_hbm_chunked(0x7000, 6, &zero_stage12).is_err());
    assert!(dev12.is_undrained());
    assert!(zero_stage12.is_empty());
    drop(zero_stage12);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev12);

    // 9. `DeviceEvent`: healthy drop destroys event; undrained drop (including via panic
    // unwind) skips `synEventDestroy`.
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let dev13 = mock_device(Arc::clone(&api), 0);
    let ev13 = dev13.create_event(false).unwrap();
    drop(ev13);
    MOCK.with(|m| assert_eq!(m.borrow().event_destroys, 1));
    drop(dev13);

    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let dev14 = mock_device(Arc::clone(&api), 0);
    let ev14 = dev14.create_event(false).unwrap();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ev = ev14;
        dev14.mark_undrained();
        panic!("simulated logprob unwind");
    }));
    assert!(res.is_err());
    MOCK.with(|m| assert_eq!(m.borrow().event_destroys, 0));
    drop(dev14);

    // 10. `enqueue_h2d_compute_batch`: refuses a leaked `PinnedBuf` before issuing any DMA.
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let dev15 = mock_device(Arc::clone(&api), 0);
    let buf15 = dev15.alloc_pinned(64).unwrap();
    buf15.mark_leaked_for_device_teardown();
    assert!(matches!(
        dev15.enqueue_h2d_compute_batch(&buf15, &[(0, 4, 0x8000)]),
        Err(SynapseError::InvalidArg(_))
    ));
    MOCK.with(|m| {
        let log = m.borrow();
        assert_eq!(log.mem_copy_calls, 0);
        assert_eq!(log.host_frees, 0);
    });
    drop(buf15);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev15);

    // 11a. `enqueue_h2d_compute_batch`: mid-batch failure after an earlier enqueue drains the
    // compute stream; when drain succeeds, `src` remains usable and frees normally on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_mem_copy_on_call = Some((2, SYN_FAIL));
        *m.borrow_mut() = st;
    });
    let dev16 = mock_device(Arc::clone(&api), 0);
    let buf16 = dev16.alloc_pinned(64).unwrap();
    assert!(matches!(
        dev16.enqueue_h2d_compute_batch(&buf16, &[(0, 4, 0x8000), (8, 4, 0x8010)]),
        Err(SynapseError::Status { .. })
    ));
    MOCK.with(|m| assert_eq!(m.borrow().synced_streams, vec![1]));
    assert!(!dev16.is_undrained());
    assert_eq!(buf16.len(), 64);
    drop(buf16);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 1));
    drop(dev16);

    // 11b. `enqueue_h2d_compute_batch`: mid-batch failure with failing compute drain marks
    // device undrained, leaks `src`, and skips `synHostFree` on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_mem_copy_on_call = Some((2, SYN_FAIL));
        st.fail_stream_sync = vec![(1, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev17 = mock_device(api, 0);
    let buf17 = dev17.alloc_pinned(64).unwrap();
    assert!(matches!(
        dev17.enqueue_h2d_compute_batch(&buf17, &[(0, 4, 0x8000), (8, 4, 0x8010)]),
        Err(SynapseError::Guard(_))
    ));
    MOCK.with(|m| assert_eq!(m.borrow().synced_streams, vec![1]));
    assert!(dev17.is_undrained());
    assert!(buf17.is_empty());
    drop(buf17);
    MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
    drop(dev17);
}

#[test]
fn device_drop_skips_free_when_undrained_or_edma_active() {
    assert!(should_free_device_memory(true, false, false));
    assert!(!should_free_device_memory(false, false, false));
    assert!(!should_free_device_memory(true, true, false));
    assert!(!should_free_device_memory(false, true, false));
    assert!(!should_free_device_memory(true, false, true));

    let slot = std::sync::Mutex::new(None);
    assert!(record_teardown_outcome(
        &slot,
        true,
        false,
        true,
        false,
        None,
        Ok(()),
        Ok(())
    ));
    assert!(slot.lock().unwrap().is_none());

    assert!(!record_teardown_outcome(
        &slot,
        true,
        false,
        true,
        false,
        None,
        Err(SynapseError::Status {
            op: "synDeviceRelease",
            code: -1,
        }),
        Ok(())
    ));
    let msg = slot.lock().unwrap().take().unwrap();
    assert!(msg.contains("synDeviceRelease"), "{msg}");

    assert!(!record_teardown_outcome(
        &slot,
        true,
        true,
        true,
        false,
        None,
        Ok(()),
        Ok(())
    ));
    let msg2 = slot.lock().unwrap().take().unwrap();
    assert!(msg2.contains("streams did not drain"), "{msg2}");

    // Partial open: destroys streams strictly BEFORE synDeviceRelease and synDestroy.
    let mut s1 = 1u8;
    let mut s2 = 2u8;
    let ops = std::cell::RefCell::new(Vec::<&'static str>::new());
    finish_partial_open_cleanup(
        &[
            &mut s1 as *mut u8 as SynStreamHandle,
            std::ptr::null_mut(),
            &mut s2 as *mut u8 as SynStreamHandle,
        ],
        |h| {
            let tag = if std::ptr::eq(h, (&mut s1) as *mut u8 as SynStreamHandle) {
                "stream:1"
            } else {
                "stream:2"
            };
            ops.borrow_mut().push(tag);
            Ok(())
        },
        || {
            ops.borrow_mut().push("release");
            Ok(())
        },
        || {
            ops.borrow_mut().push("destroy");
            Ok(())
        },
        &slot,
    );
    assert_eq!(*ops.borrow(), vec!["stream:1", "stream:2", "release", "destroy"]);
    assert!(slot.lock().unwrap().is_none());

    // Acquire/destroy failure before streams exist still populates teardown slot.
    ops.borrow_mut().clear();
    finish_partial_open_cleanup(
        &[],
        |_| {
            ops.borrow_mut().push("stream");
            Ok(())
        },
        || {
            ops.borrow_mut().push("release");
            Ok(())
        },
        || {
            ops.borrow_mut().push("destroy");
            Err(SynapseError::Status {
                op: "synDestroy",
                code: -2,
            })
        },
        &slot,
    );
    assert_eq!(*ops.borrow(), vec!["release", "destroy"]);
    let msg3 = slot.lock().unwrap().take().unwrap();
    assert!(msg3.contains("synDestroy"), "{msg3}");

    // Failing synStreamDestroy still destroys remaining streams, releases device, destroys
    // Synapse in exact order, and latches teardown failure.
    ops.borrow_mut().clear();
    finish_partial_open_cleanup(
        &[
            &mut s1 as *mut u8 as SynStreamHandle,
            &mut s2 as *mut u8 as SynStreamHandle,
        ],
        |h| {
            if std::ptr::eq(h, (&mut s1) as *mut u8 as SynStreamHandle) {
                ops.borrow_mut().push("stream:1");
                Err(SynapseError::Status {
                    op: "synStreamDestroy",
                    code: -4,
                })
            } else {
                ops.borrow_mut().push("stream:2");
                Ok(())
            }
        },
        || {
            ops.borrow_mut().push("release");
            Ok(())
        },
        || {
            ops.borrow_mut().push("destroy");
            Ok(())
        },
        &slot,
    );
    assert_eq!(*ops.borrow(), vec!["stream:1", "stream:2", "release", "destroy"]);
    let msg4 = slot.lock().unwrap().take().unwrap();
    assert!(msg4.contains("synStreamDestroy"), "{msg4}");

    // Stream-creation abort with failed release still runs release before destroy.
    ops.borrow_mut().clear();
    finish_partial_open_cleanup(
        &[&mut s1 as *mut u8 as SynStreamHandle],
        |_| {
            ops.borrow_mut().push("stream:1");
            Ok(())
        },
        || {
            ops.borrow_mut().push("release");
            Err(SynapseError::Status {
                op: "synDeviceRelease",
                code: -3,
            })
        },
        || {
            ops.borrow_mut().push("destroy");
            Ok(())
        },
        &slot,
    );
    assert_eq!(*ops.borrow(), vec!["stream:1", "release", "destroy"]);
    let msg5 = slot.lock().unwrap().take().unwrap();
    assert!(msg5.contains("synDeviceRelease"), "{msg5}");

    // Live mock HpuDevice::drop records teardown failure and skips freeing allocations/streams
    // when flagged via `mark_undrained()` or when `drain_all()` sees a stream sync error.
    let api = mock_api();
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let dev_marked = mock_device(Arc::clone(&api), 0);
    let td_marked = dev_marked.teardown_status_handle();
    dev_marked.mark_undrained();
    drop(dev_marked);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.device_frees, 0);
        assert_eq!(st.stream_destroys, 0);
        assert_eq!(st.device_releases, 1);
        assert_eq!(st.syn_destroys, 1);
    });
    assert!(td_marked
        .lock()
        .unwrap()
        .as_deref()
        .is_some_and(|s| s.contains("streams did not drain")));

    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(1, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let dev_drain_fail = mock_device(api, 0);
    let td_drain_fail = dev_drain_fail.teardown_status_handle();
    drop(dev_drain_fail);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.device_frees, 0);
        assert_eq!(st.stream_destroys, 0);
        assert_eq!(st.device_releases, 1);
        assert_eq!(st.syn_destroys, 1);
    });
    assert!(td_drain_fail
        .lock()
        .unwrap()
        .as_deref()
        .is_some_and(|s| s.contains("streams did not drain")));
}
