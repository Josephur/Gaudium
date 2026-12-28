//! The steering of the firmware: the reading of a cell, the rule of the dose, a lane's state and the control table.
use super::*;

/// One reading of the patcher: how far a hidden-state row points along a layer's direction (the
/// product of its 12-bit fixed-point values with the direction's signed bytes), and the row's sum
/// of squares / 2^`fw::SR_NORM_SHIFT`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SteerCell {
    pub dot: i32,
    pub norm: u32,
}

/// The patcher's readings: `out[row][layer]`, and how many hidden elements saturated.
/// `xrows[layer][row]` = one BF16 row of `hidden` elements; `weights` = one direction row of
/// `hidden` signed bytes per layer.
pub fn steer_cells(xrows: &[Vec<&[u8]>], weights: &[i8], hidden: usize, x_base: i32) -> (Vec<Vec<SteerCell>>, u32) {
    let layers = xrows.len();
    let rows = xrows.first().map_or(0, Vec::len);
    let mut out = vec![vec![SteerCell::default(); layers]; rows];
    let mut sat = 0;
    for (l, layer) in xrows.iter().enumerate() {
        let at = v::nc_row_off(l as u64, hidden as u64) as usize;
        let w = &weights[at..at + hidden];
        for (r, x) in layer.iter().enumerate() {
            let (mut dot, mut sq) = (0i32, 0u64);
            for i in 0..hidden {
                let (val, s) = dec16(u16::from_le_bytes([x[2 * i], x[2 * i + 1]]), x_base, fw::X_MAX_SHIFT);
                sat += u32::from(s);
                dot = dot.wrapping_add(val * i32::from(w[i]));
                sq += (val * val) as u64;
            }
            out[r][l] = SteerCell { dot, norm: (sq >> fw::SR_NORM_SHIFT) as u32 };
        }
    }
    (out, sat)
}

/// Is `dose` one the patcher takes (`+-fw::ALPHA_LIMIT`)?
pub fn steer_dose_ok(dose: i32) -> bool {
    (-fw::ALPHA_LIMIT..=fw::ALPHA_LIMIT).contains(&dose)
}

/// The dose rule's numbers (the `NICFW_SC_*` words of a configuration): the trigger product above
/// which the rule fires and below which an armed rule counts its hold down, the dose of an armed
/// rule, the dose step per row (0 = at once), and the hold count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SteerRule {
    pub on: i32,
    pub off: i32,
    pub alpha: i32,
    pub ramp: u32,
    pub hold: u32,
}

impl SteerRule {
    /// The rule of a prompt reading: this one with the reading's threshold for both of its own.
    pub fn with_threshold(self, thr: i32) -> Self {
        Self { on: thr, off: thr, ..self }
    }

    /// Does the firmware take this rule?
    pub fn valid(&self) -> bool {
        self.off <= self.on && steer_dose_ok(self.alpha) && self.ramp <= 2 * fw::ALPHA_LIMIT as u32
    }
}

/// One lane's state on the patcher: its mode, the dose a control request gave, its dose now, the
/// rule's state, and the counts since the lane's request began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SteerLane {
    pub mode: u32,
    pub manual: i32,
    pub alpha: i32,
    pub armed: bool,
    pub left: u32,
    pub fired: u32,
    pub rows: u32,
}

impl SteerLane {
    /// A control request: the lane's mode and dose; `begin` clears the rule's state and the counts.
    // TODO(rusty-bends-overhaul): whatever the mode and the history, the dose a control request
    // leaves is inside +-ALPHA_LIMIT, it is 0 in mode OFF, and `begin` leaves the rule released.
    pub fn ctl(&mut self, rule: &SteerRule, mode: u32, dose: i32, begin: bool) {
        self.mode = mode;
        self.manual = dose;
        if begin {
            self.armed = false;
            self.left = 0;
            self.fired = 0;
            self.rows = 0;
        }
        match mode {
            fw::SM_MANUAL => self.alpha = dose,
            fw::SM_OFF => {
                self.alpha = 0;
                self.armed = false;
                self.left = 0;
            }
            _ => self.alpha = if self.armed { rule.alpha } else { 0 },
        }
    }

    /// One row's trigger product through the rule of a lane in mode AUTO. Returns whether the
    /// row fired the rule.
    // TODO(rusty-bends-overhaul): the dose never leaves the range between 0 and the rule's dose
    // (so it stays inside +-ALPHA_LIMIT), a released rule only moves it toward 0, and an armed
    // rule is released only after `hold` + 1 rows below THR_OFF (never when HOLD_FOREVER).
    pub fn row(&mut self, rule: &SteerRule, d: i32) -> bool {
        let mut fired = false;
        if d > rule.on {
            self.armed = true;
            self.left = rule.hold;
            self.fired += 1;
            fired = true;
        } else if self.armed && d < rule.off {
            if self.left == fw::HOLD_FOREVER {
            } else if self.left != 0 {
                self.left -= 1;
            } else {
                self.armed = false;
            }
        }
        let target = if self.armed { rule.alpha } else { 0 };
        let ramp = rule.ramp as i32;
        if ramp == 0 {
            self.alpha = target;
        } else if self.alpha < target {
            self.alpha = (self.alpha + ramp).min(target);
        } else if self.alpha > target {
            self.alpha = (self.alpha - ramp).max(target);
        }
        fired
    }

    /// The rows of one step request through the lane (`rule`: the request's flag): every row is
    /// counted, and in mode AUTO goes through the rule. Returns how many fired it.
    pub fn step(&mut self, rule: &SteerRule, trigger: &[i32], through_rule: bool) -> u32 {
        let mut fired = 0;
        if through_rule {
            for &d in trigger {
                self.rows += 1;
                if self.mode == fw::SM_AUTO {
                    fired += u32::from(self.row(rule, d));
                }
            }
        }
        fired
    }
}

/// The control table as the patcher keeps it in device memory: `fw::CT_BYTES` of 32-bit words,
/// two slots of doses, one of them live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SteerTable {
    pub words: Vec<u32>,
}

impl SteerTable {
    /// The table a configuration leaves: every dose 0, slot 0 live.
    pub fn new(lanes: u32) -> Self {
        let mut words = vec![0u32; (fw::CT_BYTES / 4) as usize];
        words[fw::CT_MAGIC] = fw::CT_MAGIC_WORD;
        words[fw::CT_LANES] = lanes;
        Self { words }
    }

    /// Every lane's dose into the slot that is not live, which then is the live one. Returns the
    /// table's new epoch.
    pub fn put(&mut self, doses: &[i32]) -> u32 {
        let other = (self.words[fw::CT_LIVE] ^ 1) as usize;
        let epoch = self.words[fw::CT_EPOCH].wrapping_add(1);
        let at = fw::CT_SLOT0 + other * fw::CT_SLOT_WORDS;
        self.words[at + fw::CTS_SEQ] = epoch;
        for l in 0..fw::MAX_STEER_LANES as usize {
            self.words[at + fw::CTS_ALPHA + l] = doses.get(l).copied().unwrap_or(0) as u32;
        }
        self.words[fw::CT_EPOCH] = epoch;
        self.words[fw::CT_LIVE] = other as u32;
        epoch
    }
}

/// What a reader of the control table takes: the live slot's epoch and the dose of each of the
/// table's lanes. `None`: not a table (no magic, a slot number that is none, more lanes than a
/// slot holds, a dose outside the range): such a table is never applied.
// TODO(rusty-bends-overhaul): a reader never indexes outside the `fw::CT_BYTES` of the table
// whatever its words hold, and never returns a dose outside +-ALPHA_LIMIT.
pub fn steer_table_read(words: &[u32]) -> Option<(u32, Vec<i32>)> {
    if words.len() < (fw::CT_BYTES / 4) as usize || words[fw::CT_MAGIC] != fw::CT_MAGIC_WORD {
        return None;
    }
    let (live, lanes) = (words[fw::CT_LIVE] as usize, words[fw::CT_LANES] as usize);
    if live > 1 || lanes == 0 || lanes > fw::MAX_STEER_LANES as usize {
        return None;
    }
    let at = fw::CT_SLOT0 + live * fw::CT_SLOT_WORDS;
    let doses: Vec<i32> = words[at + fw::CTS_ALPHA..at + fw::CTS_ALPHA + lanes].iter().map(|&w| w as i32).collect();
    doses.iter().all(|&d| steer_dose_ok(d)).then_some((words[at + fw::CTS_SEQ], doses))
}

/// The real number a probe input of fixed-point value 1 stands for: `2^(x_base - 134)`.
pub fn x_unit(x_base: i32) -> f64 {
    2f64.powi(x_base - 134)
}
