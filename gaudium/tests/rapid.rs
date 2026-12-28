//! Card-free contracts of the optional resident runner.
#[path = "../src/engine/direct_schedule/priority.rs"]
mod priority;

// (`issue` is for the runners)
#[allow(unused_imports)]
#[path = "../src/engine/rapid/plan.rs"]
mod plan;

#[path = "../src/engine/rapid/group.rs"]
mod group;
