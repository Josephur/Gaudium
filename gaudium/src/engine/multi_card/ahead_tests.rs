//! What a card prepares while it waits.

use super::super::describe::{LaneStepSlice, TileArgs};
use super::super::worker::{Scores, WorkerCmd};
use super::Ahead;

fn step(step_seq: u64) -> WorkerCmd {
    WorkerCmd::RunStep {
        step_seq,
        input_tokens: Vec::new(),
        slices: vec![LaneStepSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 0 }],
        snapshot_for_rollback: false,
        scores: Scores::None,
    }
}

fn tile(step_seq: u64) -> WorkerCmd {
    WorkerCmd::RunTile {
        step_seq,
        input_tokens: Vec::new(),
        tile: TileArgs { lane: 1, start_pos: 0, active_rows: 1, tile_rows: 1 },
        want_logits: false,
    }
}

#[test]
fn a_waiting_command_is_prepared_once_and_a_step_goes_first() {
    let mut ahead = Ahead::default();
    let (s, t, later) = (step(1), tile(2), tile(3));
    let mut pick = |s: Option<&WorkerCmd>, t: Option<&WorkerCmd>| {
        ahead.pick(s, t).and_then(WorkerCmd::step_seq)
    };
    assert_eq!(pick(None, None), None);
    // a tile may take a second to prepare, and the input of the step can arrive at any moment
    assert_eq!(pick(Some(&s), Some(&t)), Some(1));
    for _ in 0..3 {
        assert_eq!(pick(Some(&s), Some(&t)), None);
    }
    assert_eq!(pick(None, Some(&t)), Some(2));
    // a step that comes and goes meanwhile does not make the tile new again
    assert_eq!(pick(Some(&step(4)), Some(&t)), Some(4));
    assert_eq!(pick(None, Some(&t)), None);
    assert_eq!(pick(None, Some(&later)), Some(3));
}

#[test]
fn a_command_without_a_number_is_left_alone() {
    let mut ahead = Ahead::default();
    assert!(ahead.pick(Some(&WorkerCmd::ResetLane { lane: 0 }), Some(&tile(1))).is_none());
    assert!(ahead.pick(None, Some(&WorkerCmd::Close)).is_none());
}
