//! Where the drafter head of a Qwen3.5 or 3.8 GGUF model comes from.

use crate::{mmp_step, MmpPick};

/// The MTP head a GGUF model runs with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QgHead {
    QgOwn,
    QgFile(u64),
    QgNone,
}

/// Whether a candidate file serves as the model's MTP head: it carries an MTP block (`head`), it
/// is of the model's architecture (`arch`), and its hidden size and trunk layer count are the
/// model's.
#[inline]
pub fn qgm_matches(head: bool, arch: bool, hid: u64, model_hid: u64, layers: u64, model_layers: u64) -> bool {
    ((head) && (((arch) && (((((hid) == (model_hid))) && (((layers) == (model_layers))))))))
}

/// One candidate folded into the choice: file `i` of preference rank `rank`.
#[inline]
pub fn qgm_step(head: bool, arch: bool, hid: u64, model_hid: u64, layers: u64, model_layers: u64, best: MmpPick, i: u64, rank: u64) -> MmpPick {
    mmp_step(qgm_matches(head, arch, hid, model_hid, layers, model_layers), best, i, rank)
}

/// The head of a model that carries one itself (`own`) or not, with the choice `pick` among the
/// candidate files beside it.
#[inline]
pub fn qgm_head(own: bool, pick: MmpPick) -> QgHead {
    match own {
        true => QgHead::QgOwn,
        false => match pick {
        MmpPick::MmpNone => QgHead::QgNone,
        MmpPick::MmpAt(pi, pr) => QgHead::QgFile(pi),
    },
    }
}

/// Whether the model runs with an MTP head.
#[inline]
pub fn qgm_has_head(h: QgHead) -> bool {
    match h {
        QgHead::QgOwn => true,
        QgHead::QgFile(fi) => true,
        QgHead::QgNone => false,
    }
}

/// The file the head is read from, or `d` when it is read from no candidate file.
#[inline]
pub fn qgm_file_or(h: QgHead, d: u64) -> u64 {
    match h {
        QgHead::QgOwn => d,
        QgHead::QgFile(fi) => fi,
        QgHead::QgNone => d,
    }
}
