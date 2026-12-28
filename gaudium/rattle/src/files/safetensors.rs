//! The header of a safetensors file, read by the library in Rattle.
use crate::json::{message, Node, Parsed, Text};

#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    name: Node,
    dtype: Node,
    first_dim: usize,
    n_dims: usize,
    begin: u64,
    end: u64,
}

#[repr(C)]
struct Bad {
    code: u8,
    name: Node,
    begin: u64,
    end: u64,
}

#[repr(C)]
struct Answer {
    parsed: Parsed,
    n_tensors: usize,
    n_dims: usize,
    bad: Bad,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_safetensors(b: *const u8, n: usize, utf8: bool, avail: u64, nodes: *mut Node, room: usize, text: *mut u8, text_room: usize, tensors: *mut Entry, tensor_room: usize, dims: *mut u64, dim_room: usize) -> Answer;
}

pub enum Wrong {
    /// Its offset and its message.
    Json(usize, String),
    NotAnObject,
    /// The name of a tensor and what is wrong with it.
    Tensor(String, &'static str),
    Range { name: String, begin: u64, end: u64 },
}

/// The tensors of a header, in its order.
pub struct Header<'a> {
    input: Text<'a>,
    text: Vec<u8>,
    tensors: Vec<Entry>,
    dims: Vec<u64>,
}

pub struct Tensor<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [u64],
    pub begin: u64,
    pub end: u64,
}

impl<'a> Header<'a> {
    /// `avail`: the bytes of the file behind the header.
    // TODO(rusty-bends-overhaul): no more of the four buffers is read than the library counted and had room for.
    pub fn of(json: &'a [u8], avail: u64) -> Result<Self, Wrong> {
        let input = Text::of(json);
        // enough for the headers of ordinary files: where it is not, the library reads the text again
        let mut nodes = Vec::<Node>::with_capacity(json.len() / 4 + 8);
        let mut text = Vec::<u8>::with_capacity(json.len());
        let mut tensors = Vec::<Entry>::with_capacity(json.len() / 48 + 8);
        let mut dims = Vec::<u64>::with_capacity(json.len() / 16 + 8);
        loop {
            // SAFETY: the library reads `json` and writes no more than the capacity of each buffer, during the call
            // only. Of the nodes and the text it reads only what it wrote.
            let a = unsafe {
                gr_safetensors(json.as_ptr(), json.len(), matches!(input, Text::Checked(_)), avail, nodes.as_mut_ptr(), nodes.capacity(), text.as_mut_ptr(), text.capacity(), tensors.as_mut_ptr(), tensors.capacity(), dims.as_mut_ptr(), dims.capacity())
            };
            if a.parsed.wrong.code != 0 {
                return Err(Wrong::Json(a.parsed.wrong.offset, message(&a.parsed.wrong)));
            }
            if a.parsed.n_nodes > nodes.capacity() || a.parsed.n_text > text.capacity() {
                nodes.reserve(a.parsed.n_nodes);
                text.reserve(a.parsed.n_text);
                continue;
            }
            // SAFETY: there was room for all of it, so all of it was written.
            unsafe { text.set_len(a.parsed.n_text) };
            if a.bad.code == 1 {
                return Err(Wrong::NotAnObject);
            }
            if a.bad.code != 0 {
                let name = a.bad.name.string(input, &text).to_owned();
                return Err(match a.bad.code {
                    2 => Wrong::Tensor(name, "missing dtype for"),
                    3 => Wrong::Tensor(name, "missing shape for"),
                    4 => Wrong::Tensor(name, "bad data_offsets for"),
                    5 => Wrong::Tensor(name, "non-u64 begin offset for"),
                    6 => Wrong::Tensor(name, "non-u64 end offset for"),
                    7 => Wrong::Range { name, begin: a.bad.begin, end: a.bad.end },
                    _ => Wrong::Tensor(name, "bad dim in"),
                });
            }
            if a.n_tensors > tensors.capacity() || a.n_dims > dims.capacity() {
                tensors.reserve(a.n_tensors);
                dims.reserve(a.n_dims);
                text.clear();
                continue;
            }
            // SAFETY: as above.
            unsafe {
                tensors.set_len(a.n_tensors);
                dims.set_len(a.n_dims);
            }
            return Ok(Self { input, text, tensors, dims });
        }
    }

    pub fn tensors(&self) -> impl ExactSizeIterator<Item = Tensor<'_>> {
        self.tensors.iter().map(|t| Tensor {
            name: t.name.string(self.input, &self.text),
            dtype: t.dtype.string(self.input, &self.text),
            shape: &self.dims[t.first_dim..][..t.n_dims],
            begin: t.begin,
            end: t.end,
        })
    }
}
