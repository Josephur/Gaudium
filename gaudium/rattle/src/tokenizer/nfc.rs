//! Safe Rust border for Unicode NFC normalization in `gaudium/rattle/rt/src/tokenizer/nfc.rt`.
use std::borrow::Cow;
use std::mem::MaybeUninit;

const NFC_BORROWED: u8 = 0;
const NFC_OK: u8 = 1;
const NFC_NEED_ROOM: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DecompEntry {
    pub cp: u32,
    pub a: u32,
    pub b: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompEntry {
    pub a: u32,
    pub b: u32,
    pub out: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NfcResult {
    status: u8,
    n_cps: usize,
    n_out: usize,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_nfc(
        input: *const u8,
        input_len: usize,
        ccc: *const u32,
        ccc_len: usize,
        decomp: *const DecompEntry,
        decomp_len: usize,
        comp: *const CompEntry,
        comp_len: usize,
        cps: *mut u32,
        cps_len: usize,
        cc: *mut u8,
        cc_len: usize,
        scratch_cps: *mut u32,
        scratch_cps_len: usize,
        scratch_cc: *mut u8,
        scratch_cc_len: usize,
        out: *mut u8,
        out_len: usize,
        res: *mut NfcResult,
    );
}

/// Normalizes valid UTF-8 `text` to Unicode NFC using the caller's packed tables.
/// Returns `Cow::Borrowed(text)` whenever every scalar is `< U+0300`.
// TODO(rusty-bends-overhaul): `gr_nfc` reads only within input/table bounds, writes at most
// `out.len()` valid UTF-8 bytes when returning `NFC_OK`, and returns exact required capacities
// on `NFC_NEED_ROOM`.
pub fn nfc<'a>(
    text: &'a str,
    ccc_packed: &[u32],
    decomp: &[DecompEntry],
    comp: &[CompEntry],
) -> Cow<'a, str> {
    let b = text.as_bytes();
    const SMALL: usize = 256;

    // Fast stack path for short strings (zero heap allocations on borrowed or small outputs).
    if b.len() <= SMALL {
        let mut cps = [const { MaybeUninit::<u32>::uninit() }; SMALL];
        let mut cc = [const { MaybeUninit::<u8>::uninit() }; SMALL];
        let mut sc_cps = [const { MaybeUninit::<u32>::uninit() }; SMALL];
        let mut sc_cc = [const { MaybeUninit::<u8>::uninit() }; SMALL];
        let mut out = [const { MaybeUninit::<u8>::uninit() }; SMALL * 2];
        let mut res = MaybeUninit::<NfcResult>::uninit();
        // SAFETY: all pointers match their slice lengths and `gr_nfc` writes only within bounds.
        let r = unsafe {
            gr_nfc(
                b.as_ptr(),
                b.len(),
                ccc_packed.as_ptr(),
                ccc_packed.len(),
                decomp.as_ptr(),
                decomp.len(),
                comp.as_ptr(),
                comp.len(),
                cps.as_mut_ptr().cast(),
                cps.len(),
                cc.as_mut_ptr().cast(),
                cc.len(),
                sc_cps.as_mut_ptr().cast(),
                sc_cps.len(),
                sc_cc.as_mut_ptr().cast(),
                sc_cc.len(),
                out.as_mut_ptr().cast(),
                out.len(),
                res.as_mut_ptr(),
            );
            res.assume_init()
        };
        if r.status == NFC_BORROWED {
            return Cow::Borrowed(text);
        }
        if r.status == NFC_OK {
            assert!(r.n_out <= out.len(), "gr_nfc n_out exceeded stack buffer");
            // SAFETY: `gr_nfc` wrote `r.n_out` valid UTF-8 bytes into `out[..r.n_out]`.
            let slice = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), r.n_out) };
            return Cow::Owned(
                String::from_utf8(slice.to_vec()).expect("gr_nfc emits valid UTF-8"),
            );
        }
        assert_eq!(r.status, NFC_NEED_ROOM, "valid &str cannot fail UTF-8 check");
        return nfc_heap(text, ccc_packed, decomp, comp, r.n_cps, r.n_out);
    }

    nfc_heap(text, ccc_packed, decomp, comp, b.len(), b.len().saturating_mul(2))
}

fn nfc_heap<'a>(
    text: &'a str,
    ccc_packed: &[u32],
    decomp: &[DecompEntry],
    comp: &[CompEntry],
    mut cps_cap: usize,
    mut out_cap: usize,
) -> Cow<'a, str> {
    let b = text.as_bytes();
    const RUN_SCRATCH: usize = 256;
    let mut sc_cps = [const { MaybeUninit::<u32>::uninit() }; RUN_SCRATCH];
    let mut sc_cc = [const { MaybeUninit::<u8>::uninit() }; RUN_SCRATCH];
    for _ in 0..3 {
        let mut cps: Vec<u32> = Vec::with_capacity(cps_cap);
        let mut cc: Vec<u8> = Vec::with_capacity(cps_cap);
        let mut out: Vec<u8> = Vec::with_capacity(out_cap);
        let mut res = MaybeUninit::<NfcResult>::uninit();
        // SAFETY: capacities match passed lengths; `gr_nfc` writes only within bounds.
        let r = unsafe {
            gr_nfc(
                b.as_ptr(),
                b.len(),
                ccc_packed.as_ptr(),
                ccc_packed.len(),
                decomp.as_ptr(),
                decomp.len(),
                comp.as_ptr(),
                comp.len(),
                cps.as_mut_ptr(),
                cps_cap,
                cc.as_mut_ptr(),
                cps_cap,
                sc_cps.as_mut_ptr().cast(),
                RUN_SCRATCH,
                sc_cc.as_mut_ptr().cast(),
                RUN_SCRATCH,
                out.as_mut_ptr(),
                out_cap,
                res.as_mut_ptr(),
            );
            res.assume_init()
        };
        match r.status {
            NFC_BORROWED => return Cow::Borrowed(text),
            NFC_OK => {
                assert!(r.n_out <= out_cap, "gr_nfc n_out exceeded output capacity");
                // SAFETY: `gr_nfc` wrote `r.n_out` valid UTF-8 bytes into `out[..r.n_out]`.
                unsafe { out.set_len(r.n_out) };
                return Cow::Owned(String::from_utf8(out).expect("gr_nfc emits valid UTF-8"));
            }
            NFC_NEED_ROOM => {
                cps_cap = cps_cap.max(r.n_cps);
                out_cap = out_cap.max(r.n_out);
            }
            other => panic!("unexpected gr_nfc status {other} on valid &str"),
        }
    }
    panic!("gr_nfc did not converge after buffer resize")
}
