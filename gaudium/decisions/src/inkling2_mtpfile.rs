//! Which drafter file beside an Inkling 2 GGUF model is used, and whether its tables hold every row.

use crate::{mmp_step, MmpPick};

/// The precision of a drafter file's matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpfPrecision {
    MtpfBf16,
    MtpfF32,
    MtpfQ8,
    MtpfOther,
}

/// Whether a candidate drafter file serves the model, and if not, which of the rule's three facts
/// it fails: the reason both the search and the contract check report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpfFit {
    MtpfServes,
    MtpfNotDrafter,
    MtpfHidden,
    MtpfVocab,
}

/// Preference rank of a drafter file by the precision of its matrices, lower first: BF16 is what
/// the drafter runs in (bytes taken as stored), F32 rounds back to a BF16 source, block formats
/// are converted with loss.
#[inline]
pub fn mtpf_rank(p: MtpfPrecision) -> u64 {
    match p {
        MtpfPrecision::MtpfBf16 => 0_u64,
        MtpfPrecision::MtpfF32 => 1_u64,
        MtpfPrecision::MtpfQ8 => 2_u64,
        MtpfPrecision::MtpfOther => 3_u64,
    }
}

/// Whether a drafter file serves the model: it is a block drafter of the family's layout
/// (`drafter`), its hidden size `hid` is the model's `model_hid` and its vocabulary `vocab` is the
/// model's `model_vocab`.
#[inline]
pub fn mtpf_matches(drafter: bool, hid: u64, model_hid: u64, vocab: u64, model_vocab: u64) -> bool {
    ((drafter) && (((((hid) == (model_hid))) && (((vocab) == (model_vocab))))))
}

/// One candidate file `i` of rank `rank` folded into the choice `best`.
#[inline]
pub fn mtpf_step(drafter: bool, hid: u64, model_hid: u64, vocab: u64, model_vocab: u64, best: MmpPick, i: u64, rank: u64) -> MmpPick {
    mmp_step(mtpf_matches(drafter, hid, model_hid, vocab, model_vocab), best, i, rank)
}

/// The fit of a candidate from the rule's three facts: a block drafter of the family (`drafter`),
/// the model's hidden size (`same_hid`) and the model's vocabulary (`same_vocab`). The layout is
/// read first (another file's sizes are not a drafter's), then the hidden size, then the vocabulary.
#[inline]
pub fn mtpf_fit_of(drafter: bool, same_hid: bool, same_vocab: bool) -> MtpfFit {
    match drafter {
        false => MtpfFit::MtpfNotDrafter,
        true => match same_hid {
        false => MtpfFit::MtpfHidden,
        true => match same_vocab {
        false => MtpfFit::MtpfVocab,
        true => MtpfFit::MtpfServes,
    },
    },
    }
}

/// Why a candidate drafter file does not serve the model, or that it does, from the facts
/// `mtpf_matches` reads.
#[inline]
pub fn mtpf_fit(drafter: bool, hid: u64, model_hid: u64, vocab: u64, model_vocab: u64) -> MtpfFit {
    mtpf_fit_of(drafter, ((hid) == (model_hid)), ((vocab) == (model_vocab)))
}

#[inline]
pub fn mtpf_fit_serves(f: MtpfFit) -> bool {
    match f {
        MtpfFit::MtpfServes => true,
        _ => false,
    }
}

/// The fit is a file refused as not a block drafter of the family.
#[inline]
pub fn mtpf_fit_not_drafter(f: MtpfFit) -> bool {
    match f {
        MtpfFit::MtpfNotDrafter => true,
        _ => false,
    }
}

/// The fit is a file refused for its hidden size.
#[inline]
pub fn mtpf_fit_hidden(f: MtpfFit) -> bool {
    match f {
        MtpfFit::MtpfHidden => true,
        _ => false,
    }
}

/// The fit is a file refused for its vocabulary.
#[inline]
pub fn mtpf_fit_vocab(f: MtpfFit) -> bool {
    match f {
        MtpfFit::MtpfVocab => true,
        _ => false,
    }
}

/// Whether a table a drafter file stores with `rows` rows serves a device tensor of `cap` rows
/// of which the drafter reads the first `need`: the rows past the file's are never read.
#[inline]
pub fn mtpf_rows_fit(rows: u64, need: u64, cap: u64) -> bool {
    ((((need) <= (rows))) && (((rows) <= (cap))))
}
