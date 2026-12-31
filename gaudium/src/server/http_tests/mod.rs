//! The chat endpoints over real sockets, with a scripted engine in place of the card: a request
//! goes through the HTTP parser, the model's chat template, the turn queue, the output parser
//! and the reply writer exactly as in service; only the token source is canned.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::sync::atomic::AtomicBool;

use super::*;
use crate::engine::{GenParams, GenReport};

/// The plain text completion endpoints, on this file's harness.
#[path = "../completion_http_tests.rs"]
mod completion_http_tests;

/// The `/v1/embeddings` and `/embeddings` endpoints over real sockets.
#[path = "../embed_http_tests.rs"]
pub(super) mod embed_http_tests;
#[path = "../formats_tests.rs"]
mod formats_tests;
#[path = "../holo4_tests.rs"]
mod holo4_tests;
#[path = "../minicpm_o_tests.rs"]
mod minicpm_o_tests;
#[path = "../registry_tests.rs"]
mod registry_tests;

/// The per-step launch feed of every reply, on this file's harness (#315).
#[path = "../launch_feed_tests.rs"]
mod launch_feed_tests;

/// Live weight patches of a Direct model, on this file's harness (#369).
#[path = "../weight_control_tests.rs"]
mod weight_control_tests;

/// Media markers typed as text, on this file's harnesses.
#[path = "../typed_marker_tests.rs"]
mod typed_marker_tests;

/// The repetition guard through the server, on this file's harnesses.
#[path = "../loop_guard_http_tests.rs"]
mod loop_guard_http_tests;

/// The Files API and `file_id` sources.
#[path = "../http_files_tests.rs"]
mod files_api;

#[cfg(all(any(feature = "rattle-trial", not(feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64"))]
#[path = "../panic_tests.rs"]
pub(crate) mod panics;

/// The Message Batches and OpenAI Batches APIs (`/v1/messages/batches`, `/v1/batches`).
#[path = "../http_batch_tests.rs"]
mod batches_api;

#[path = "../tool_loop_tests.rs"]
mod tool_loop_tests;

mod errors;
mod harness;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod managed_nic_tests;
mod draft_tokens;
mod media;
mod models;
mod nemochonk;
mod nemochonk_insight_tests;
mod nemochonk_media_tests;
mod nemochonk_generation_tests;
mod idle;
mod routes;
mod sampling;
mod streaming;

use harness::*;
