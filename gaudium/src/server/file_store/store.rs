//! `FileStore` operations: open/restore, staged uploads, verified ledger commit, read, list, and delete.

use super::meta::{id_num, id_tail, meta_from_json, meta_json, now_secs, write_atomic};
use super::types::{io_err, Held, Inner};
use super::*;

impl FileStore {
    /// Opens (or creates) the store in `dir` and counts the files it holds. Refused, with the
    /// numbers, when they hold more than `quota` bytes or are more than `max_files`.
    pub fn open(dir: &Path, quota: u64, cap: u64, max_files: u64) -> Result<FileStore, String> {
        fs::create_dir_all(dir)
            .map_err(|e| format!("--files-dir {}: cannot create it: {e}", dir.display()))?;
        let saved_next = match fs::read_to_string(dir.join(NEXT_FILE)) {
            Ok(t) => t
                .trim()
                .parse::<u64>()
                .ok()
                .filter(|&n| n < ID_LIMIT)
                .ok_or_else(|| {
                    format!(
                        "--files-dir {}: the id counter file '{NEXT_FILE}' is damaged",
                        dir.display()
                    )
                })?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
            Err(e) => return Err(format!("--files-dir {}: {e}", dir.display())),
        };
        let mut ledger = fs_open(quota, saved_next);
        let mut count = fs_count_open(max_files);
        let mut files = BTreeMap::new();
        let mut unreadable = (0u64, 0u64);
        let entries =
            fs::read_dir(dir).map_err(|e| format!("--files-dir {}: {e}", dir.display()))?;
        let mut data_ids = Vec::new();
        for ent in entries.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.starts_with(".staging-") || name.ends_with(".tmp") {
                // an upload or a write that a stop cut short
                let _ = fs::remove_file(ent.path());
                continue;
            }
            if let Some(id) = name.strip_suffix(".data") {
                if id_num(id).is_some() {
                    data_ids.push(id.to_string());
                }
                continue;
            }
            let Some(id) = name.strip_suffix(".json") else {
                continue;
            };
            let Some(num) = id_num(id) else {
                continue;
            };
            if num >= ID_LIMIT - 1 {
                // never handed out: placed by hand. Counting it would retire every id; skipping
                // it would leave its bytes on disk outside the quota.
                return Err(format!(
                    "--files-dir {}: '{name}' has an id at or past the id limit, which this server never hands out; stop the server and remove {id}.json and {id}.data",
                    dir.display()
                ));
            }
            let data = dir.join(format!("{id}.data"));
            let Ok(size) = fs::metadata(&data).map(|m| m.len()) else {
                // a file whose data was removed by hand: nothing to serve or count
                eprintln!("[files] {id}: metadata without data; removing the metadata");
                let _ = fs::remove_file(ent.path());
                continue;
            };
            // the bytes on disk, and the file, are counted whether or not it can be served
            ledger = fs_restore(ledger, num, size);
            count = fs_count_restore(count);
            let meta = fs::read_to_string(ent.path())
                .ok()
                .and_then(|t| meta_from_json(&t, num))
                .filter(|m| m.id == id);
            match meta {
                Some(mut m) => {
                    if m.bytes != size {
                        eprintln!(
                            "[files] {id}: metadata says {} bytes, the data holds {size}; serving the data",
                            m.bytes
                        );
                        m.bytes = size;
                    }
                    files.insert(
                        num,
                        Held {
                            meta: m,
                            entry: FsEntry::FsEntry(size, true),
                        },
                    );
                }
                None => {
                    eprintln!(
                        "[files] {id}: unreadable metadata; its {size} bytes stay counted, the file is not served"
                    );
                    unreadable.0 += 1;
                    unreadable.1 += size;
                }
            }
        }
        // data whose metadata was never written: an upload a stop cut short (its id is retired
        // by the saved counter)
        for id in data_ids {
            if !dir.join(format!("{id}.json")).exists() {
                let _ = fs::remove_file(dir.join(format!("{id}.data")));
            }
        }
        let ledger = match fs_start(ledger, quota) {
            FsStart::FsReady(l) => l,
            FsStart::FsOverfull => {
                return Err(format!(
                    "--files-dir {}: its files hold {} bytes, more than --files-quota-gb allows \
                     ({quota} bytes): raise the quota, or stop the server and remove files from the \
                     directory (docs/files-api.md)",
                    dir.display(),
                    fs_used(ledger)
                ))
            }
        };
        if !fs_count_fits(count) {
            return Err(format!(
                "--files-dir {}: it holds {} files, more than --files-max-count allows ({max_files}): \
                 raise the limit, or stop the server and remove files from the directory \
                 (docs/files-api.md)",
                dir.display(),
                fs_count_live(count)
            ));
        }
        Ok(FileStore {
            dir: dir.to_path_buf(),
            quota,
            cap,
            max_files,
            inner: Mutex::new(Inner {
                ledger,
                count,
                files,
            }),
            staging: AtomicU64::new(0),
            uploads: AtomicU64::new(0),
            next_written: Mutex::new(saved_next),
            unreadable,
        })
    }

    pub(super) fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The largest file, in bytes.
    pub fn cap(&self) -> u64 {
        self.cap
    }

    /// `(used, free, quota)` bytes; `used` counts the stored files and the reservations of
    /// uploads in progress.
    pub fn usage(&self) -> (u64, u64, u64) {
        let l = self.lock().ledger;
        (fs_used(l), fs_free(l), self.quota)
    }

    /// `(files, max)`: the files the store holds (uploads in progress and files not served
    /// included) and its most (`--files-max-count`).
    pub fn file_count(&self) -> (u64, u64) {
        (fs_count_live(self.lock().count), self.max_files)
    }

    /// Live files `owner` does not see (stored under another API key, or under none when the
    /// server now has one), and files whose metadata could not be read: `(count, bytes)`. Their
    /// bytes count against the quota; reported at start.
    pub fn unreachable(&self, owner: &Owner) -> (u64, u64) {
        let g = self.lock();
        let (mut n, mut bytes) = self.unreadable;
        for h in g.files.values() {
            if fs_live(h.entry) && !h.visible_to(owner, None) {
                n += 1;
                bytes += h.meta.bytes;
            }
        }
        (n, bytes)
    }

    /// Takes a slot of the file count (refused when the store holds its most files), reserves
    /// room for an upload of `want` bytes (`None`: the size is not known; [`UPLOAD_STEP_BYTES`]
    /// is reserved first and the reservation grows as the bytes arrive, up to the per-file cap),
    /// at most the free bytes, and streams `src` to a staging file: up to the reservation, plus
    /// one byte to tell that the source has more (that byte is not written).
    pub fn stage(&self, want: Option<u64>, src: &mut dyn Read) -> Result<Staged<'_>, FileError> {
        let ticket = {
            let mut g = self.lock();
            // the slot first: a given slot is counted within the bound (fs_take_count_counts); a
            // refusal leaves the count (fs_take_refused_keeps) and the ledger
            let t = fs_count_take(g.count);
            g.count = fs_take_count(g.count, t);
            if let FsTake::FsTooMany(live, max) = t {
                return Err(FileError::TooManyFiles { live, max });
            }
            let h = fs_hold(g.ledger, self.cap, want.unwrap_or(UPLOAD_STEP_BYTES));
            g.ledger = fs_hold_ledger(h);
            fs_hold_ticket(h)
        };
        let k = self.staging.fetch_add(1, Ordering::Relaxed);
        let path = self
            .dir
            .join(format!(".staging-{}-{k}", std::process::id()));
        // from here a drop gives the reservation and the slot back
        let mut staged = Staged {
            store: self,
            ticket,
            slot: true,
            path,
            size: 0,
            partial: false,
            head: Vec::new(),
        };
        let mut f = fs::File::create(&staged.path).map_err(|e| io_err("staging file", e))?;
        // an upload of unknown size may grow its reservation while it is below the cap
        let mut growing = want.is_none() && fs_size(ticket) < self.cap;
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let room = fs_size(staged.ticket);
            // past a reservation that cannot grow, one byte more only tells there are more
            let limit = if growing {
                buf.len()
            } else {
                room.saturating_add(1)
                    .saturating_sub(staged.size)
                    .min(buf.len() as u64) as usize
            };
            if limit == 0 {
                break;
            }
            let n = match src.read(&mut buf[..limit]) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(FileError::BadUpload(e.to_string())),
            };
            let need = staged.size + n as u64;
            if growing && need > room {
                growing = self.grow(&mut staged.ticket, need);
            }
            let room = fs_size(staged.ticket);
            if staged.head.len() < SNIFF_BYTES {
                let take = (SNIFF_BYTES - staged.head.len()).min(n);
                staged.head.extend_from_slice(&buf[..take]);
            }
            // the bytes within the reservation go to disk; one past it only tells there are more
            let keep = n.min((room - staged.size.min(room)) as usize);
            f.write_all(&buf[..keep])
                .map_err(|e| io_err("staging file", e))?;
            staged.partial |= keep < n;
            staged.size = need.min(room.saturating_add(1));
        }
        f.sync_all().map_err(|e| io_err("staging file", e))?;
        Ok(staged)
    }

    /// Writes the id counter `next` to disk unless a larger value is there already: commits
    /// write it without the store lock, so a later commit's counter may land first, and the file
    /// must never go back (ids are not handed out again across restarts).
    // TODO(rusty-bends-overhaul): the id counter on disk never decreases, and after a commit it is above the committed id.
    pub(super) fn persist_next(&self, next: u64) -> Result<(), FileError> {
        let mut written = self.next_written.lock().unwrap_or_else(|e| e.into_inner());
        if next > *written {
            write_atomic(&self.dir.join(NEXT_FILE), format!("{next}\n").as_bytes())
                .map_err(|e| io_err("id counter", e))?;
            *written = next;
        }
        Ok(())
    }

    /// Grows the reservation `ticket` of an upload of unknown size to cover `need` bytes (at
    /// least doubling it, at most the cap and the free bytes). Whether it may grow again: it
    /// covers `need` and is still below the cap.
    // TODO(rusty-bends-overhaul): a grown reservation is the old one given back (fs_delete) and a new fs_hold taken under one lock, so reservations never exceed the free bytes, the new room is at least the old one, and the old ticket is never given back twice.
    pub(super) fn grow(&self, ticket: &mut FsEntry, need: u64) -> bool {
        let mut g = self.lock();
        let want = need.max(fs_size(*ticket).saturating_mul(2));
        let h = fs_hold(fs_delete(g.ledger, *ticket), self.cap, want);
        g.ledger = fs_hold_ledger(h);
        *ticket = fs_hold_ticket(h);
        let room = fs_size(*ticket);
        room >= need && room < self.cap
    }

    /// Admits one more upload in progress when fewer than `max` are (`--files-max-uploads`); the
    /// admission ends when the guard drops. `None`: `max` uploads are already in progress.
    // TODO(rusty-bends-overhaul): uploads in progress never exceed max, and each admission is given back exactly once.
    pub fn begin_upload(&self, max: u64) -> Option<UploadGuard<'_>> {
        self.uploads
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < max).then_some(n + 1))
            .ok()
            .map(|_| UploadGuard(self))
    }

    pub(super) fn refusal(&self, r: FsUpload, l: FsLedger, staged: &Staged) -> FileError {
        match r {
            FsUpload::FsTooLarge => FileError::TooLarge { cap: self.cap },
            FsUpload::FsOverQuota(free) => FileError::OverQuota {
                size: staged.size,
                used: fs_used(l),
                free,
                quota: fs_quota(l),
                partial: staged.partial,
            },
            FsUpload::FsNoIds => FileError::IdsExhausted,
            FsUpload::FsStored(..) => FileError::Io("an upload stored without a commit".into()),
        }
    }

    /// Whether the ledger would store the staged upload now (the decision of
    /// [`commit`](Self::commit), taken early so a refused upload is not read further).
    pub fn precheck(&self, staged: &Staged) -> Result<(), FileError> {
        let l = fs_delete(self.lock().ledger, staged.ticket);
        match fs_commit(l, self.cap, ID_LIMIT - 1, staged.ticket, staged.size) {
            FsUpload::FsStored(..) => Ok(()),
            r => Err(self.refusal(r, l, staged)),
        }
    }

    /// Makes a staged upload a file of the store, if the ledger stores it.
    pub fn commit(
        &self,
        mut staged: Staged,
        owner: &Owner,
        filename: &str,
        mime_hint: Option<&str>,
        purpose: &str,
        downloadable: bool,
    ) -> Result<FileMeta, FileError> {
        let filename = clean_filename(filename);
        let mime_type = detect_mime(mime_hint, &filename, &staged.head);
        let size = staged.size;
        // `g` is a local, so it is released before `staged` (a parameter) drops and locks again.
        let mut g = self.lock();
        // the reservation is given back, once: the decision is taken against the ledger without it
        let released = fs_delete(g.ledger, staged.ticket);
        let decided = fs_commit(released, self.cap, ID_LIMIT - 1, staged.ticket, size);
        let after = fs_upload_ledger(released, decided);
        g.ledger = after;
        staged.ticket = fs_kill(staged.ticket);
        let num = match decided {
            FsUpload::FsStored(num, _) => num,
            // a refused upload gives its slot back when it drops
            r => return Err(self.refusal(r, released, &staged)),
        };
        // the slot passes to the file
        staged.slot = false;
        let entry = FsEntry::FsEntry(size, true);
        // From here the id is taken: the ledger keeps the counter even if the disk refuses
        // (the bytes are then given back through the verified delete).
        let id = format!("file-{num:012x}{:012x}", id_tail());
        let meta = FileMeta {
            id: id.clone(),
            filename,
            bytes: size,
            created_at: now_secs(),
            purpose: purpose.to_string(),
            mime_type,
            downloadable,
            owner: owner.0.clone(),
            num,
        };
        // The disk writes (two of them synced) run without the store lock, so lists, reads and
        // other uploads go on meanwhile; the file is not in the index until they are done, so
        // nothing else sees or deletes it. A panic in them is taken as a failed write, so its
        // bytes and slot are given back below rather than staying counted until a restart.
        drop(g);
        let next = fs_next(after);
        let written = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.persist_next(next)?;
            let data = self.dir.join(format!("{id}.data"));
            fs::rename(&staged.path, &data).map_err(|e| io_err("file data", e))?;
            if let Err(e) = write_atomic(
                &self.dir.join(format!("{id}.json")),
                meta_json(&meta).as_bytes(),
            ) {
                let _ = fs::remove_file(&data);
                return Err(io_err("file metadata", e));
            }
            Ok(())
        }))
        .unwrap_or_else(|_| Err(FileError::Io("the file write panicked".into())));
        let mut g = self.lock();
        if let Err(e) = written {
            g.ledger = fs_delete(g.ledger, entry);
            g.count = fs_count_give(g.count, true);
            return Err(e);
        }
        g.files.insert(
            num,
            Held {
                meta: meta.clone(),
                entry,
            },
        );
        Ok(meta)
    }

    /// Stores `bytes` as a file (the server's own files, such as batch results).
    pub fn create(
        &self,
        owner: &Owner,
        filename: &str,
        mime_type: Option<&str>,
        purpose: &str,
        downloadable: bool,
        bytes: &[u8],
    ) -> Result<FileMeta, FileError> {
        let staged = self.stage(Some(bytes.len() as u64), &mut &bytes[..])?;
        self.commit(staged, owner, filename, mime_type, purpose, downloadable)
    }

    /// The metadata of `id`, if `owner` may use it.
    pub fn get(&self, owner: &Owner, id: &str) -> Result<FileMeta, FileError> {
        let g = self.lock();
        id_num(id)
            .and_then(|n| g.files.get(&n))
            .filter(|h| h.visible_to(owner, Some(id)))
            .map(|h| h.meta.clone())
            .ok_or_else(|| FileError::NotFound(id.to_string()))
    }

    /// The files `owner` may use, oldest first.
    pub fn list(&self, owner: &Owner) -> Vec<FileMeta> {
        self.lock()
            .files
            .values()
            .filter(|h| h.visible_to(owner, None))
            .map(|h| h.meta.clone())
            .collect()
    }

    /// Opens `id`'s content for reading.
    pub fn open_content(&self, owner: &Owner, id: &str) -> Result<(FileMeta, fs::File), FileError> {
        let meta = self.get(owner, id)?;
        let f = fs::File::open(self.dir.join(format!("{}.data", meta.id)))
            .map_err(|_| FileError::NotFound(id.to_string()))?;
        Ok((meta, f))
    }

    /// `id`'s content in memory: `Ok(Err(size))` when it is larger than `limit` bytes.
    pub fn read_limited(
        &self,
        owner: &Owner,
        id: &str,
        limit: u64,
    ) -> Result<Result<(FileMeta, Vec<u8>), u64>, FileError> {
        let (meta, f) = self.open_content(owner, id)?;
        if meta.bytes > limit {
            return Ok(Err(meta.bytes));
        }
        let mut out = Vec::with_capacity(meta.bytes as usize);
        f.take(limit.saturating_add(1))
            .read_to_end(&mut out)
            .map_err(|e| FileError::Io(format!("reading {id}: {e}")))?;
        if out.len() as u64 > limit {
            return Ok(Err(out.len() as u64));
        }
        Ok(Ok((meta, out)))
    }

    /// Deletes `id`: its metadata first (the file is gone from then on), then its data; the
    /// ledger gives its bytes back, and the file leaves the index (its id stays retired by the
    /// saved counter).
    pub fn delete(&self, owner: &Owner, id: &str) -> Result<FileMeta, FileError> {
        let mut g = self.lock();
        let num = id_num(id)
            .filter(|n| {
                g.files
                    .get(n)
                    .is_some_and(|h| h.visible_to(owner, Some(id)))
            })
            .ok_or_else(|| FileError::NotFound(id.to_string()))?;
        let meta_path = self.dir.join(format!("{id}.json"));
        match fs::remove_file(&meta_path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_err("file metadata", e)),
        }
        let _ = fs::remove_file(self.dir.join(format!("{id}.data")));
        let held = g.files.remove(&num).expect("checked above");
        g.ledger = fs_delete(g.ledger, held.entry);
        g.count = fs_count_give(g.count, true);
        Ok(held.meta)
    }
}

