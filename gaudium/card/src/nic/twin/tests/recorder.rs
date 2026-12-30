//! The state machine that the recorder role of the NIC firmware runs per signal set. No part of the engine reads that
//! role: the model stays so that the scenarios check the whole firmware image.

/// The highest MME, TPC and eDMA counts of one signal set since its last reset.
type Peaks = [u64; 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Idle,
    Active(Peaks),
    /// A count fell before all three were back at zero.
    Resetting(Peaks),
}

/// What one sample leads to: the next state, whether a record is written, its peaks, and whether the reset was
/// seen in more than one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Out {
    pub next: State,
    pub commit: bool,
    pub peaks: Peaks,
    pub race: bool,
}

/// Steps the tracker of one signal set on one sample of its MME, TPC and eDMA counts.
pub fn step(state: State, sample: Peaks) -> Out {
    let zero = sample == [0; 3];
    match state {
        State::Idle if zero => Out { next: State::Idle, commit: false, peaks: sample, race: false },
        State::Idle => Out { next: State::Active(sample), commit: false, peaks: sample, race: false },
        State::Active(peaks) if sample.iter().zip(&peaks).any(|(now, peak)| now < peak) => reset(zero, peaks, false),
        State::Active(_) => Out { next: State::Active(sample), commit: false, peaks: sample, race: false },
        State::Resetting(peaks) => reset(zero, peaks, true),
    }
}

/// `late`: an earlier sample already showed a part of this reset.
fn reset(zero: bool, peaks: Peaks, late: bool) -> Out {
    let next = if zero { State::Idle } else { State::Resetting(peaks) };
    Out { next, commit: zero, peaks, race: late || !zero }
}
