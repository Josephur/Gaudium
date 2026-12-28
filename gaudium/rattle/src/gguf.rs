//! The head of a GGUF file, read by the library in Rattle.
use std::mem::MaybeUninit;

/// Bytes of the file. The library checked each one it gives: it lies in the file, and a name or a string is UTF-8.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub at: usize,
    pub len: usize,
}

/// The weights and the bytes of a block of a tensor's type. No weights: there is no such type.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Type {
    pub weights: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Kv {
    pub name: Span,
    pub kind: u32,
    /// Of an array.
    pub elem: u32,
    pub count: u64,
    /// A number, widened to 64 bits.
    pub bits: u64,
    /// A string, or the elements of an array.
    pub body: Span,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Tensor {
    pub name: Span,
    pub kind: u32,
    /// Of `dims`, 1 to 4.
    pub rank: u32,
    pub dims: [u64; 4],
    pub n_elems: u64,
    pub offset: u64,
    pub nbytes: u64,
    pub abs: u64,
}

/// What was being read, as in `gguf.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct What {
    pub kind: u8,
    pub name: Span,
    pub index: u64,
}

/// What is wrong; the codes and their numbers are in `gguf.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Wrong {
    pub code: u8,
    pub what: What,
    pub a: u64,
    pub b: u64,
    pub c: u64,
}

#[repr(C)]
struct Answer {
    version: u32,
    n_kvs: usize,
    n_tensors: usize,
    alignment: u64,
    data_start: u64,
    wrong: Wrong,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_gguf(b: *const u8, n: usize, types: *const Type, n_types: usize, kvs: *mut Kv, kv_room: usize, tensors: *mut Tensor, tensor_room: usize) -> Answer;
}

pub struct Head<'a> {
    pub version: u32,
    pub alignment: u64,
    pub data_start: u64,
    pub kvs: &'a [Kv],
    pub tensors: &'a [Tensor],
}

/// Room for the keys and the tensors of a tiny file, which needs no memory of the heap, and of any other.
pub struct Room {
    few: ([MaybeUninit<Kv>; 16], [MaybeUninit<Tensor>; 8]),
    many: (Vec<Kv>, Vec<Tensor>),
}

impl Room {
    #[inline(always)]
    pub fn new() -> Self {
        Self { few: ([const { MaybeUninit::uninit() }; 16], [const { MaybeUninit::uninit() }; 8]), many: (Vec::new(), Vec::new()) }
    }
}

/// `types`: what a tensor may be, by its number. The keys read so far come with the error.
// TODO(rusty-bends-overhaul): no more of the two buffers is read than the library filled.
pub fn head<'a>(b: &[u8], types: &[Type], room: &'a mut Room) -> Result<Head<'a>, (Wrong, &'a [Kv])> {
    /// Of `ALIGNMENT`, the one error that is about a key it has read: every key is written then.
    const ALIGNMENT: u8 = 15;
    let ask = |kvs: &mut [MaybeUninit<Kv>], tensors: &mut [MaybeUninit<Tensor>]| {
        // SAFETY: the library reads `b` and `types` and writes no more than the length of each buffer, during the
        // call only. It reads of them only what it wrote.
        unsafe { gr_gguf(b.as_ptr(), b.len(), types.as_ptr(), types.len(), kvs.as_mut_ptr().cast(), kvs.len(), tensors.as_mut_ptr().cast(), tensors.len()) }
    };
    let (mut kvs, mut tensors) = (&mut room.few.0[..], &mut room.few.1[..]);
    let mut a = ask(kvs, tensors);
    if a.wrong.code == 0 && (a.n_kvs > kvs.len() || a.n_tensors > tensors.len()) {
        // that turn only counted
        room.many = (Vec::with_capacity(a.n_kvs), Vec::with_capacity(a.n_tensors));
        (kvs, tensors) = (room.many.0.spare_capacity_mut(), room.many.1.spare_capacity_mut());
        a = ask(kvs, tensors);
        assert!(a.n_kvs <= kvs.len() && a.n_tensors <= tensors.len(), "the same file has as many keys and tensors as before");
    }
    let read = if a.wrong.code == 0 || a.wrong.code == ALIGNMENT { a.n_kvs } else { 0 };
    // SAFETY: there was room for all of it, so all keys were written, also before their alignment was looked for; and
    // with no error all tensors.
    unsafe {
        let kvs = kvs[..read].assume_init_ref();
        if a.wrong.code != 0 {
            return Err((a.wrong, kvs));
        }
        Ok(Head { version: a.version, alignment: a.alignment, data_start: a.data_start, kvs, tensors: tensors[..a.n_tensors].assume_init_ref() })
    }
}
