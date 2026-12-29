//! The shared Direct planner as a host program: one request a line on standard input, one answer a
//! line on standard output (`protocol.rs` has the words of both).
//!
//! `direct_prompt.rs`, `direct_order.rs` and `priority.rs` here are links to the engine's own files, so
//! this program plans with the code that serves. Rust compiles it as the example `direct_planner`, and
//! OpenRattle compiles the same files to a native program (`tools/rattle/planner`). Only that one has
//! `bounds.rt`, whose contracts are proved: it passes each answer through them before it prints it.
mod direct_order;
mod direct_prompt;
mod priority;
mod protocol;

#[cfg(feature = "proved-bounds")]
mod bounds;

fn main() {
    let input = std::io::stdin();
    let mut line = String::new();
    loop {
        line.clear();
        match input.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => println!("{}", protocol::answer(&line)),
        }
    }
}
