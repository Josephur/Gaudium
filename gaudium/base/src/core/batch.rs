//! The lifecycle of a request batch (`/v1/messages/batches`, `/v1/batches`): the batch's phase
//! and each request's state, with the counts kept in step.
//!
//! A request is `Pending` until the runner takes it (`Running`), and ends `Succeeded`,
//! `Errored`, `Canceled` or `Expired`. A running request the runner gives back (an interactive
//! request came first, or its model is not resident) is `Pending` again, unless the batch was
//! canceled or expired meanwhile: then it ends there. A cancel or an expiry ends every pending
//! request at once; both are idempotent. The batch is `InProgress` while requests remain,
//! `Canceling` while a canceled batch still runs one, and `Ended` once none is pending or running;
//! an ended batch never changes again.
//!
//! Not yet a verified Bend core: the laws below are the Rust tests, and each decision carries its
//! invariant for the overhaul.

/// One request's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemState {
    Pending,
    Running,
    Succeeded,
    Errored,
    Canceled,
    Expired,
}

impl ItemState {
    pub fn terminal(self) -> bool {
        !matches!(self, Self::Pending | Self::Running)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Errored => "errored",
            Self::Canceled => "canceled",
            Self::Expired => "expired",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "succeeded" => Self::Succeeded,
            "errored" => Self::Errored,
            "canceled" => Self::Canceled,
            "expired" => Self::Expired,
            _ => return None,
        })
    }
}

/// How a running request ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Succeeded,
    Errored,
    /// The batch was canceled while it ran, and its reply was cut short.
    Canceled,
}

/// The batch's phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    InProgress,
    Canceling,
    Ended,
}

/// The requests in each state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    pub pending: u64,
    pub running: u64,
    pub succeeded: u64,
    pub errored: u64,
    pub canceled: u64,
    pub expired: u64,
}

impl Counts {
    pub fn total(&self) -> u64 {
        self.pending + self.running + self.succeeded + self.errored + self.canceled + self.expired
    }

    fn slot(&mut self, s: ItemState) -> &mut u64 {
        match s {
            ItemState::Pending => &mut self.pending,
            ItemState::Running => &mut self.running,
            ItemState::Succeeded => &mut self.succeeded,
            ItemState::Errored => &mut self.errored,
            ItemState::Canceled => &mut self.canceled,
            ItemState::Expired => &mut self.expired,
        }
    }
}

/// A refused transition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    NoSuchRequest(usize),
    /// The request is not in the state the step needs.
    State { index: usize, is: ItemState },
    /// The batch takes no new work (canceled, expired or ended).
    Closed,
}

#[derive(Debug, Clone)]
pub struct Lifecycle {
    items: Vec<ItemState>,
    counts: Counts,
    canceled: bool,
    expired: bool,
    /// No pending request lies before this index.
    cursor: usize,
}

impl Lifecycle {
    /// A new batch of `n` pending requests.
    pub fn new(n: usize) -> Self {
        Self {
            items: vec![ItemState::Pending; n],
            counts: Counts { pending: n as u64, ..Counts::default() },
            canceled: false,
            expired: false,
            cursor: 0,
        }
    }

    /// A batch read back after a restart: `ended` holds the requests whose end was recorded;
    /// every other one (a request that ran when the server stopped included) is pending.
    pub fn restore(n: usize, ended: &[(usize, ItemState)], canceled: bool, expired: bool) -> Result<Self, Refused> {
        let mut l = Self::new(n);
        l.canceled = canceled;
        l.expired = expired;
        for &(i, s) in ended {
            if !s.terminal() {
                return Err(Refused::State { index: i, is: s });
            }
            match l.items.get(i).copied() {
                None => return Err(Refused::NoSuchRequest(i)),
                // a request recorded twice keeps its first end
                Some(ItemState::Pending) => l.set(i, s),
                Some(_) => {}
            }
        }
        Ok(l)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    pub fn state(&self, i: usize) -> Option<ItemState> {
        self.items.get(i).copied()
    }

    pub fn cancel_requested(&self) -> bool {
        self.canceled
    }

    pub fn expired(&self) -> bool {
        self.expired
    }

    pub fn phase(&self) -> Phase {
        if self.counts.pending + self.counts.running == 0 {
            Phase::Ended
        } else if self.canceled {
            Phase::Canceling
        } else {
            Phase::InProgress
        }
    }

    // TODO(rusty-bends-overhaul): every step keeps the counts equal to the states they count.
    fn set(&mut self, i: usize, s: ItemState) {
        let old = self.items[i];
        *self.counts.slot(old) -= 1;
        *self.counts.slot(s) += 1;
        self.items[i] = s;
    }

    /// The first pending request, when the batch takes work.
    pub fn next_pending(&mut self) -> Option<usize> {
        if self.canceled || self.expired {
            return None;
        }
        while self.cursor < self.items.len() && self.items[self.cursor] != ItemState::Pending {
            self.cursor += 1;
        }
        (self.cursor < self.items.len()).then_some(self.cursor)
    }

    fn need(&self, i: usize, want: ItemState) -> Result<(), Refused> {
        match self.items.get(i) {
            None => Err(Refused::NoSuchRequest(i)),
            Some(&s) if s != want => Err(Refused::State { index: i, is: s }),
            _ => Ok(()),
        }
    }

    /// The runner takes request `i`.
    // TODO(rusty-bends-overhaul): a request starts only from Pending, and only while the batch is open.
    pub fn start(&mut self, i: usize) -> Result<(), Refused> {
        if self.canceled || self.expired {
            return Err(Refused::Closed);
        }
        self.need(i, ItemState::Pending)?;
        self.set(i, ItemState::Running);
        Ok(())
    }

    /// Running request `i` ended.
    // TODO(rusty-bends-overhaul): a terminal state is entered only from Running here, and never left.
    pub fn finish(&mut self, i: usize, how: Outcome) -> Result<ItemState, Refused> {
        self.need(i, ItemState::Running)?;
        let s = match how {
            Outcome::Succeeded => ItemState::Succeeded,
            Outcome::Errored => ItemState::Errored,
            Outcome::Canceled => ItemState::Canceled,
        };
        self.set(i, s);
        Ok(s)
    }

    /// Running request `i` was given back without a reply: pending again, or, when the batch
    /// was canceled or expired meanwhile, ended that way. Returns its new state.
    pub fn give_back(&mut self, i: usize) -> Result<ItemState, Refused> {
        self.need(i, ItemState::Running)?;
        let s = if self.canceled {
            ItemState::Canceled
        } else if self.expired {
            ItemState::Expired
        } else {
            ItemState::Pending
        };
        self.set(i, s);
        self.cursor = self.cursor.min(i);
        Ok(s)
    }

    /// Cancels the batch: every pending request ends canceled (returned, to record); a running
    /// one ends when it ends. Idempotent: a second cancel, or a cancel of an ended batch, changes
    /// nothing.
    // TODO(rusty-bends-overhaul): cancel is idempotent and ends exactly the pending requests.
    pub fn cancel(&mut self) -> Vec<usize> {
        if self.phase() == Phase::Ended {
            return Vec::new();
        }
        self.canceled = true;
        self.end_pending(ItemState::Canceled)
    }

    /// The batch's time ran out: every pending request ends expired (returned, to record).
    /// Idempotent, and nothing for an ended batch.
    pub fn expire(&mut self) -> Vec<usize> {
        if self.phase() == Phase::Ended {
            return Vec::new();
        }
        self.expired = true;
        self.end_pending(ItemState::Expired)
    }

    fn end_pending(&mut self, s: ItemState) -> Vec<usize> {
        let ended: Vec<usize> = (0..self.items.len()).filter(|&i| self.items[i] == ItemState::Pending).collect();
        for &i in &ended {
            self.set(i, s);
        }
        ended
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(l: &Lifecycle) {
        let mut c = Counts::default();
        for i in 0..l.len() {
            *c.slot(l.state(i).unwrap()) += 1;
        }
        assert_eq!(c, l.counts());
        assert_eq!(l.counts().total(), l.len() as u64);
    }

    #[test]
    fn requests_run_in_order_and_the_batch_ends_when_none_is_left() {
        let mut l = Lifecycle::new(3);
        assert_eq!(l.phase(), Phase::InProgress);
        let i = l.next_pending().unwrap();
        l.start(i).unwrap();
        assert_eq!(l.next_pending(), Some(1));
        l.finish(i, Outcome::Succeeded).unwrap();
        l.start(1).unwrap();
        // given back: pending again, and first in line
        assert_eq!(l.give_back(1), Ok(ItemState::Pending));
        assert_eq!(l.next_pending(), Some(1));
        l.start(1).unwrap();
        l.finish(1, Outcome::Errored).unwrap();
        l.start(2).unwrap();
        l.finish(2, Outcome::Succeeded).unwrap();
        check(&l);
        assert_eq!(l.phase(), Phase::Ended);
        assert_eq!(l.next_pending(), None);
        assert_eq!((l.counts().succeeded, l.counts().errored), (2, 1));
    }

    #[test]
    fn cancel_is_idempotent_and_a_terminal_state_is_never_left() {
        let mut l = Lifecycle::new(4);
        l.start(0).unwrap();
        l.finish(0, Outcome::Succeeded).unwrap();
        l.start(1).unwrap();
        assert_eq!(l.cancel(), vec![2, 3]);
        assert_eq!(l.phase(), Phase::Canceling);
        check(&l);
        assert_eq!(l.cancel(), Vec::<usize>::new());
        assert_eq!(l.start(2), Err(Refused::Closed));
        assert_eq!(l.next_pending(), None);
        // the running one, given back after the cancel, ends canceled
        assert_eq!(l.give_back(1), Ok(ItemState::Canceled));
        assert_eq!(l.phase(), Phase::Ended);
        check(&l);
        let before = l.clone();
        assert!(l.cancel().is_empty() && l.expire().is_empty());
        for i in 0..4 {
            assert!(l.finish(i, Outcome::Errored).is_err());
            assert!(l.give_back(i).is_err());
            assert_eq!(l.state(i), before.state(i));
        }
        assert_eq!(l.counts(), before.counts());
    }

    #[test]
    fn expiry_ends_the_pending_requests_and_a_running_one_finishes() {
        let mut l = Lifecycle::new(3);
        l.start(0).unwrap();
        assert_eq!(l.expire(), vec![1, 2]);
        assert_eq!(l.phase(), Phase::InProgress);
        l.finish(0, Outcome::Succeeded).unwrap();
        assert_eq!(l.phase(), Phase::Ended);
        assert_eq!((l.counts().succeeded, l.counts().expired), (1, 2));
        check(&l);
    }

    #[test]
    fn a_restored_batch_reruns_what_had_not_ended() {
        let ended = [(0, ItemState::Succeeded), (2, ItemState::Errored), (0, ItemState::Errored)];
        let mut l = Lifecycle::restore(4, &ended, false, false).unwrap();
        check(&l);
        assert_eq!(l.state(0), Some(ItemState::Succeeded));
        assert_eq!(l.next_pending(), Some(1));
        assert_eq!(l.counts().pending, 2);
        assert!(Lifecycle::restore(2, &[(5, ItemState::Succeeded)], false, false).is_err());
        assert!(Lifecycle::restore(2, &[(0, ItemState::Running)], false, false).is_err());
        // a canceled batch restored with requests left takes no new work
        let mut l = Lifecycle::restore(2, &[(0, ItemState::Canceled)], true, false).unwrap();
        assert_eq!(l.next_pending(), None);
        assert_eq!(l.cancel(), vec![1]);
        assert_eq!(l.phase(), Phase::Ended);
    }

    #[test]
    fn random_steps_keep_the_counts_and_never_leave_an_end() {
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..200 {
            let n = 1 + rnd(6) as usize;
            let mut l = Lifecycle::new(n);
            for _ in 0..40 {
                let before = l.clone();
                let i = rnd(n as u64 + 1) as usize;
                let _ = match rnd(6) {
                    0 => l.start(i).map(|_| ItemState::Running),
                    1 => l.finish(i, Outcome::Succeeded),
                    2 => l.give_back(i),
                    3 => Ok(l.cancel().len()).map(|_| ItemState::Canceled),
                    4 => Ok(l.expire().len()).map(|_| ItemState::Expired),
                    _ => l.finish(i, Outcome::Errored),
                };
                check(&l);
                for k in 0..n {
                    let was = before.state(k).unwrap();
                    if was.terminal() {
                        assert_eq!(l.state(k), Some(was));
                    }
                }
                if before.phase() == Phase::Ended {
                    assert_eq!(l.phase(), Phase::Ended);
                }
            }
        }
    }
}
