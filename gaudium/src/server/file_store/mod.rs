//! The server's file store: the files of the Files API (`/v1/files`, `files.rs`), kept in one
//! directory with a total quota and a per-file cap (`--files-dir`, `--files-quota-gb`,
//! `--files-max-mb`).
//!
//! Each file is two entries of the directory: `<id>.data` (its bytes) and `<id>.json` (its
//! metadata: name, size, time, purpose, media type, owner). A file exists once its metadata is
//! written; a restart reads the metadata back. `next` holds the id counter, so the id of a
//! deleted file is never handed out again, also across restarts.
//!
//! Which upload is stored, what the quota holds and which id a file gets are decided by the
//! verified ledger (`gaudium/decisions/src/file_store.rs`):
//! - `fs_restore` counts the files found at start and `fs_start` refuses to start when they hold
//!   more than the configured quota (a quota lowered since);
//! - `fs_hold` reserves an upload's room before its bytes are read (its declared size, at most
//!   the free bytes), so uploads in progress never stage more than the quota; an upload of
//!   unknown size reserves [`UPLOAD_STEP_BYTES`] and grows its reservation as its bytes arrive
//!   (the old one given back with `fs_delete` and a larger one taken with `fs_hold` under one
//!   lock), so a slow upload holds about what it sent, not the per-file cap; the reservation counts as used and its ticket is given back once (`fs_delete`, then
//!   `fs_kill`), at commit or when the upload is dropped;
//! - `fs_commit` decides a staged upload: refused past its reservation or the id limit, else as
//!   `fs_upload` decides it against the per-file cap and the free bytes, handing out the id;
//! - `fs_delete` gives a deleted file's bytes back, and the file leaves the index;
//! - `fs_visible` decides who sees a file;
//! - the file count bounds the files whatever their size (`--files-max-count`): `fs_count_take`
//!   gives an upload its slot before its room is reserved, or refuses it when the store is full,
//!   and `fs_take_count` is the count kept after it (one that counts the slot within the bound);
//!   the slot passes to the stored file and is given back once (`fs_count_give`) when the upload
//!   is refused or dropped, or the file is deleted; `fs_count_restore` counts every file found at
//!   start and `fs_count_fits` refuses a start with more files than the bound.
//!
//! This module streams the bytes, writes and reads the directory, and keeps the ledger in memory
//! behind a lock.
//!
//! Ownership: with an API key configured, a file belongs to the key that stored it ([`Owner`]);
//! another key (or none) finds no such file. Without a key every client shares the store. Files
//! of a key the server no longer has are not served and still count against the quota: the start
//! reports them, and `docs/files-api.md` says how to remove them.
//!
//! The internal API other parts of the server use (the batch APIs read their input here):
//! [`FileStore::create`] stores bytes, [`FileStore::open_content`] opens a file for reading.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::{parse_json, JsonValue};
use crate::decisions::{
    fs_commit, fs_count_fits, fs_count_give, fs_count_live, fs_count_open, fs_count_restore,
    fs_count_take, fs_delete, fs_free, fs_hold, fs_hold_ledger, fs_hold_ticket, fs_kill, fs_live,
    fs_next, fs_open, fs_quota, fs_restore, fs_size, fs_start, fs_take_count, fs_upload_ledger,
    fs_used, fs_visible, FsCount, FsEntry, FsLedger, FsStart, FsTake, FsUpload,
};

use super::readout::jq;

/// The default total quota of the store (`--files-quota-gb`), in bytes.
pub const DEFAULT_QUOTA_BYTES: u64 = 16 << 30;
/// The default largest file (`--files-max-mb`), in bytes.
pub const DEFAULT_MAX_FILE_BYTES: u64 = 512 << 20;
/// The default most files the store holds (`--files-max-count`), uploads in progress included.
pub const DEFAULT_MAX_FILES: u64 = 10_000;
/// The default most uploads in progress at once (`--files-max-uploads`).
pub const DEFAULT_MAX_UPLOADS: u64 = 16;
/// The default slowest an upload may arrive once its grace period is over (`--files-min-rate-kb`),
/// in bytes per second.
pub const DEFAULT_MIN_RATE_BYTES: u64 = 32 << 10;
/// The first reservation of an upload of unknown size (a chunked body); it grows (at least
/// doubling) as the bytes arrive.
pub const UPLOAD_STEP_BYTES: u64 = 4 << 20;
/// Ids are 12 hexadecimal digits of the counter: values from `ID_LIMIT - 1` on are not handed out
/// (`fs_commit`'s id limit) and not read back.
const ID_LIMIT: u64 = 1 << 48;
/// The longest file name kept, in characters.
const MAX_FILENAME_CHARS: usize = 255;
/// Bytes of a file's start kept to recognise its media type.
const SNIFF_BYTES: usize = 512;
/// The name of the id-counter file in the store's directory.
const NEXT_FILE: &str = "next";

/// The store's settings (`--files-dir` and its limits).
#[derive(Debug, Clone)]
pub struct FileStoreOptions {
    /// The store's directory; `None`: the Files API is off.
    pub dir: Option<PathBuf>,
    /// The total bytes the store may hold.
    pub quota_bytes: u64,
    /// The largest single file, in bytes.
    pub max_file_bytes: u64,
    /// The most files the store holds, whatever their size (uploads in progress included).
    pub max_files: u64,
    /// The most uploads in progress at once; past it an upload is refused with 429.
    pub max_uploads: u64,
    /// After the grace period, an upload that has arrived slower than this (bytes per second,
    /// averaged from the end of the grace period) is cut off; 0: no minimum.
    pub min_rate_bytes: u64,
}

impl Default for FileStoreOptions {
    fn default() -> Self {
        FileStoreOptions {
            dir: None,
            quota_bytes: DEFAULT_QUOTA_BYTES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_files: DEFAULT_MAX_FILES,
            max_uploads: DEFAULT_MAX_UPLOADS,
            min_rate_bytes: DEFAULT_MIN_RATE_BYTES,
        }
    }
}


mod meta;
mod store;
mod types;
#[cfg(test)]
mod tests;

pub use meta::{clean_filename, detect_mime, is_media_type};
pub use types::{FileError, FileMeta, FileStore, Owner, Staged, UploadGuard};
