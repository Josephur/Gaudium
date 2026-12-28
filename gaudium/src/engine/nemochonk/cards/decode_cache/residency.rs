//! Offline time-order command pages, checked by serving_command_pages_at_sixteen_slots.
//! Each row records scalar widths 1..5, packed widths 1 and 4, a full tile,
//! its expert schedules and, on the last stage, both batch searches and a single chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cost {
    pub scalar: [usize; 5],
    pub packed: [usize; 2],
    pub prompt: usize,
    pub wide: usize,
    pub draft: [usize; 2],
    pub chain: usize,
}

pub(crate) const BINDINGS: [Cost; 5] = [
    Cost {
        scalar: [309, 332, 360, 449, 520],
        packed: [533, 1184],
        prompt: 2992,
        wide: 6411,
        draft: [0; 2],
        chain: 0,
    },
    Cost {
        scalar: [298, 321, 349, 438, 509],
        packed: [515, 1166],
        prompt: 2771,
        wide: 6411,
        draft: [0; 2],
        chain: 0,
    },
    Cost {
        scalar: [328, 342, 375, 470, 546],
        packed: [545, 1267],
        prompt: 2771,
        wide: 6970,
        draft: [0; 2],
        chain: 0,
    },
    Cost {
        scalar: [292, 312, 337, 414, 480],
        packed: [485, 1069],
        prompt: 2571,
        wide: 5621,
        draft: [231, 327],
        chain: 88,
    },
    Cost {
        scalar: [761, 691, 797, 909, 1082],
        packed: [1201, 2164],
        prompt: 3766,
        wide: 4340,
        draft: [222, 318],
        chain: 85,
    },
];
