//! Writer of one streamed chat completion: the text of a decode launch goes out as ONE
//! server-sent chunk when that launch is complete, with the request's cumulative `timings`.
//!
//! A client that draws tokens per decode step reads consecutive chunks' `timings.predicted_n`
//! and `timings.launches`, so a chunk must never show part of a launch. Two things tell this
//! writer where a launch ends:
//!
//! - the engine's token callback ([`StreamOut::push_token`]), once per generated token;
//! - the engine's launch feed ([`StreamOut::on_event`], `live_report::LaunchEvent`), once per
//!   consumed launch, carrying the tokens generated so far.
//!
//! The two arrive in either order (a one-token step reports its launch before its token, a
//! speculative step hands over its tokens and then reports the launch), so text is written when
//! the reported launches cover every token seen. An engine without a launch feed gets one chunk
//! per token and no launch counts.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use super::anthropic::Builder;
use super::conn::{Conn, CLIENT_CHECK};
use super::outparse::Delta;
use super::readout::{jq, Timings};
use crate::live_report::{LaunchEvent, LaunchKind};

mod emit;
mod sink;
mod writer;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod timing_tests;

pub(super) use emit::{delta_json, plain_text};
pub(super) use sink::{Cancel, KeepAlive, SseSink};
pub(super) use writer::{ChunkForm, LpEntry, StreamOut};
