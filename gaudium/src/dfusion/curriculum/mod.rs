//! Owner-supplied labelled workloads and disjoint built-in generation exercises.
//! Only explicit held-out labels participate in promotion and stopping decisions.

mod loader;
mod prompts;
mod segments;
#[cfg(test)]
mod tests;

pub(crate) use loader::Curriculum;
pub(crate) use prompts::{prompt_tail, LabelCheck, Prompt};
pub(crate) use segments::Segments;

pub(crate) const LANGS: [&str; 11] = [
    "rust",
    "python",
    "cpp",
    "go",
    "sql",
    "javascript",
    "typescript",
    "c",
    "java",
    "bash",
    "tpc-c",
];
pub(crate) const UNCLASSIFIED: u8 = u8::MAX;
pub(crate) const CASES: usize = 3;
pub(super) const LIMIT: usize = 128 * 1024;
pub(super) const SEGMENT_SUFFIX: usize = 40;
