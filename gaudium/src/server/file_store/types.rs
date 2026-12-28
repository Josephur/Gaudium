//! File store ownership, metadata, errors, staging/upload guards, and ledger state types.

use super::*;

/// Who a file belongs to: the API key that stored it (as a digest, never the key itself), or
/// everyone on a server without keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Owner(pub(super) String);

impl Owner {
    /// Every client of a server without API keys.
    pub fn everyone() -> Owner {
        Owner(String::new())
    }

    /// The holder of `key`.
    pub fn of_key(key: &str) -> Owner {
        let digest = crate::synapse::recipe_cache::sha256_hex(key.as_bytes());
        Owner(format!("key:{}", &digest[..32]))
    }

    /// The owner of a server's authorised clients: the holder of its API key, or everyone.
    pub fn of_config(api_key: Option<&str>) -> Owner {
        api_key.map_or_else(Owner::everyone, Owner::of_key)
    }

    /// Whether this is the owner recorded for a file (a digest comparison; what it decides is
    /// `fs_visible`'s).
    pub(super) fn is(&self, file_owner: &str) -> bool {
        self.0 == file_owner
    }

    /// The recorded form (a digest, never a key), as other stores keep it.
    pub(in crate::server) fn recorded(&self) -> &str {
        &self.0
    }

    /// The owner of a recorded form ([`Self::recorded`]).
    pub(in crate::server) fn from_recorded(r: &str) -> Owner {
        Owner(r.to_string())
    }
}

/// A stored file's metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileMeta {
    pub id: String,
    pub filename: String,
    pub bytes: u64,
    /// Unix seconds.
    pub created_at: u64,
    /// The OpenAI purpose (`user_data` for files stored through the Messages API shape).
    pub purpose: String,
    pub mime_type: String,
    /// Whether the Messages API shape lets clients download the content (files the server
    /// wrote itself; uploads are not, as that API has it).
    pub downloadable: bool,
    pub(super) owner: String,
    pub(super) num: u64,
}

/// Why a store operation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileError {
    /// No such file for this owner.
    NotFound(String),
    /// The file is larger than the per-file cap (`size` is at least `cap + 1`: the upload stops
    /// reading there).
    TooLarge { cap: u64 },
    /// The file does not fit the free bytes of the quota. `partial`: the upload ran past the
    /// room it could reserve (`free`), so it was not read to its end and `size` is a lower bound.
    OverQuota {
        size: u64,
        used: u64,
        free: u64,
        quota: u64,
        partial: bool,
    },
    /// The store holds its most files (`live` of `max`, uploads in progress included).
    TooManyFiles { live: u64, max: u64 },
    /// Every id has been handed out.
    IdsExhausted,
    /// The upload could not be read from the client.
    BadUpload(String),
    /// The disk refused: what failed.
    Io(String),
}

impl FileError {
    /// The HTTP status of the failure.
    pub fn status(&self) -> u16 {
        match self {
            FileError::NotFound(_) => 404,
            FileError::TooLarge { .. } => 413,
            FileError::OverQuota { .. }
            | FileError::TooManyFiles { .. }
            | FileError::BadUpload(_) => 400,
            FileError::IdsExhausted | FileError::Io(_) => 500,
        }
    }

    pub fn message(&self) -> String {
        match self {
            FileError::NotFound(id) => format!("file '{id}' not found"),
            FileError::TooLarge { cap } => format!(
                "the file is larger than this server's limit of {cap} bytes per file \
                 (--files-max-mb)"
            ),
            FileError::OverQuota {
                size,
                used,
                free,
                quota,
                partial,
            } => {
                let file = if *partial {
                    format!("the file (more than {free} bytes)")
                } else {
                    format!("the file of {size} bytes")
                };
                format!(
                    "{file} does not fit the file store: {used} of {quota} bytes are in use or \
                     reserved by uploads in progress, and {free} are free (delete files or raise \
                     --files-quota-gb)"
                )
            }
            FileError::TooManyFiles { live, max } => format!(
                "the file store holds {live} files (uploads in progress included), its limit of \
                 {max} (delete files or raise --files-max-count)"
            ),
            FileError::IdsExhausted => "the file store has handed out every file id".into(),
            FileError::BadUpload(e) => format!("the upload could not be read: {e}"),
            FileError::Io(e) => format!("the file store could not write to its directory: {e}"),
        }
    }
}

pub(super) fn io_err(what: &str, e: io::Error) -> FileError {
    FileError::Io(format!("{what}: {e}"))
}

/// An upload streamed to a staging file, not yet a file of the store, and the reservation that
/// holds its room in the ledger. Dropped uncommitted, it removes its staging file and gives the
/// reservation back.
pub struct Staged<'a> {
    pub(super) store: &'a FileStore,
    /// The reservation (`fs_hold`): live until given back, at commit or at drop.
    pub(super) ticket: FsEntry,
    /// Whether the upload still holds its slot of the file count (`fs_count_take`): it passes to
    /// the file at commit, else it is given back at drop.
    pub(super) slot: bool,
    pub(super) path: PathBuf,
    /// Bytes the upload has: those written to the staging file, plus one when the source had
    /// more than the reservation (then they were not read further).
    pub(super) size: u64,
    /// Whether the source had more bytes than the reservation.
    pub(super) partial: bool,
    pub(super) head: Vec<u8>,
}

impl Staged<'_> {
    /// Bytes the upload has (one past the reservation when it ran past it).
    pub fn size(&self) -> u64 {
        self.size
    }
}

impl Drop for Staged<'_> {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        // After a commit the ticket is no longer live and this changes nothing (fs_delete_killed);
        // a slot passed to the stored file is no longer held here (fs_give_once).
        let mut g = self.store.lock();
        g.ledger = fs_delete(g.ledger, self.ticket);
        g.count = fs_count_give(g.count, self.slot);
    }
}

/// One upload in progress, admitted by [`FileStore::begin_upload`].
pub struct UploadGuard<'a>(pub(super) &'a FileStore);

impl Drop for UploadGuard<'_> {
    fn drop(&mut self) {
        self.0.uploads.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) struct Held {
    pub(super) meta: FileMeta,
    /// The ledger's view of the file. A delete gives its bytes back (`fs_delete`) and its slot
    /// of the file count (`fs_count_give`), and removes it from the index, so a repeated delete
    /// finds nothing to free.
    pub(super) entry: FsEntry,
}

impl Held {
    /// Whether `owner` asking for `id` (or for every file, `id == None`) sees this file.
    pub(super) fn visible_to(&self, owner: &Owner, id: Option<&str>) -> bool {
        fs_visible(
            self.entry,
            owner.is(&self.meta.owner),
            id.is_none_or(|id| self.meta.id == id),
        )
    }
}

pub(super) struct Inner {
    pub(super) ledger: FsLedger,
    /// The file count: stored files, files found at start (served or not) and uploads in
    /// progress, against `--files-max-count`.
    pub(super) count: FsCount,
    /// The files by their counter value (upload order).
    pub(super) files: BTreeMap<u64, Held>,
}

pub struct FileStore {
    pub(super) dir: PathBuf,
    pub(super) quota: u64,
    pub(super) cap: u64,
    pub(super) max_files: u64,
    pub(super) inner: Mutex<Inner>,
    pub(super) staging: AtomicU64,
    /// Uploads in progress over HTTP (`begin_upload`).
    pub(super) uploads: AtomicU64,
    /// The id counter last written to disk (`persist_next`).
    pub(super) next_written: Mutex<u64>,
    /// Files found at start whose metadata could not be read: (count, bytes). Their bytes stay
    /// counted; reported at start.
    pub(super) unreadable: (u64, u64),
}

