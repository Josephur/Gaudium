//! Persistent on-disk batch queue (`BatchStore`), scheduling, expiry sweep, and finalization.

use super::record::{
    dir_bytes, for_each_result, io_err, new_id, result_line, valid_id, write_atomic, Batch, Job,
    JobEnd, Shape,
};
use super::*;

pub(super) struct Inner {
    /// Oldest first.
    pub(super) batches: Vec<Batch>,
    pub(super) used: u64,
    /// Bytes promised to batches being written.
    pub(super) next: u64,
}

pub struct BatchStore {
    pub(super) dir: PathBuf,
    pub(super) opts: BatchOptions,
    pub(super) inner: Mutex<Inner>,
    pub(super) wake: Condvar,
    /// Interactive (non-batch) generations started since the server began.
    pub(super) interactive: AtomicU64,
    /// Batch requests counted in the engine slot's `waiting` (changed under the slot lock with
    /// it): the runner's own request waiting for its turn is not interactive work.
    pub(super) own_waiting: AtomicU64,
}


impl BatchStore {
    /// Opens the store under `opts.dir`, reading back every batch in it.
    pub fn open(opts: BatchOptions) -> Result<BatchStore, String> {
        let dir = opts.dir.clone().ok_or("batch store: no directory")?;
        fs::create_dir_all(&dir).map_err(|e| io_err(&format!("creating {}", dir.display()), e))?;
        let mut batches = Vec::new();
        let mut used = 0;
        let entries = fs::read_dir(&dir).map_err(|e| io_err(&format!("reading {}", dir.display()), e))?;
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if !valid_id(&name) {
                continue;
            }
            match Self::load(&dir.join(&name)) {
                Ok(b) => {
                    used += b.bytes;
                    batches.push(b);
                }
                Err(why) => eprintln!("[server] batch store: {name} is not read back: {why}"),
            }
        }
        batches.sort_by(|a: &Batch, b: &Batch| (a.created_at, &a.id).cmp(&(b.created_at, &b.id)));
        let store = BatchStore {
            dir,
            opts,
            inner: Mutex::new(Inner { batches, used, next: 0 }),
            wake: Condvar::new(),
            interactive: AtomicU64::new(0),
            own_waiting: AtomicU64::new(0),
        };
        // a request that ran in a batch canceled or expired before the stop ends that way now
        {
            let mut g = store.lock();
            let inner = &mut *g;
            for b in inner.batches.iter_mut() {
                if b.life.phase() == Phase::Ended {
                    continue;
                }
                let ended = if b.life.cancel_requested() {
                    b.life.cancel().into_iter().map(|i| (i, ItemState::Canceled)).collect()
                } else if b.life.expired() {
                    b.life.expire().into_iter().map(|i| (i, ItemState::Expired)).collect()
                } else {
                    Vec::new()
                };
                for (i, st) in ended {
                    store.record(b, &mut inner.used, i, st, 0, "null");
                }
                store.ended(b);
            }
        }
        Ok(store)
    }

    pub(super) fn load(dir: &Path) -> Result<Batch, String> {
        let meta = fs::read_to_string(dir.join("meta.json")).map_err(|e| io_err("meta.json", e))?;
        let m = parse_json(&meta).map_err(|e| format!("meta.json: {e:?}"))?;
        let s = |k: &str| m.get(k).and_then(JsonValue::as_str).map(str::to_string);
        let n = |k: &str| m.get(k).and_then(JsonValue::as_u64);
        let shape = match s("shape").as_deref() {
            Some("messages") => Shape::Messages,
            Some("openai") => Shape::OpenAi,
            _ => return Err("meta.json: no shape".into()),
        };
        let mut lines = Vec::new();
        let mut custom_ids = Vec::new();
        let mut reader = BufReader::new(File::open(dir.join("requests.jsonl")).map_err(|e| io_err("requests.jsonl", e))?);
        let mut off = 0u64;
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let k = reader.read_until(b'\n', &mut buf).map_err(|e| io_err("requests.jsonl", e))?;
            if k == 0 {
                break;
            }
            let text = std::str::from_utf8(&buf).map_err(|_| "requests.jsonl: not UTF-8".to_string())?;
            let v = parse_json(text.trim_end()).map_err(|e| format!("requests.jsonl: {e:?}"))?;
            custom_ids.push(v.get("custom_id").and_then(JsonValue::as_str).unwrap_or("").to_string());
            lines.push((off, k as u32));
            off += k as u64;
        }
        if Some(lines.len() as u64) != n("requests") {
            return Err("requests.jsonl does not hold every request".into());
        }
        // the results: a line cut short by a stop is dropped (its request runs again)
        let results = dir.join("results.jsonl");
        let mut ended = Vec::new();
        if let Ok(f) = File::open(&results) {
            let mut r = BufReader::new(f);
            let mut good = 0u64;
            loop {
                buf.clear();
                let k = r.read_until(b'\n', &mut buf).map_err(|e| io_err("results.jsonl", e))?;
                if k == 0 || buf.last() != Some(&b'\n') {
                    break;
                }
                let Some(v) = std::str::from_utf8(&buf).ok().and_then(|t| parse_json(t.trim_end()).ok()) else {
                    break;
                };
                let i = v.get("i").and_then(JsonValue::as_u64);
                let st = v.get("state").and_then(JsonValue::as_str).and_then(ItemState::parse);
                let (Some(i), Some(st)) = (i, st) else { break };
                ended.push((i as usize, st));
                good += k as u64;
            }
            let len = fs::metadata(&results).map_or(0, |m| m.len());
            if good < len {
                OpenOptions::new()
                    .write(true)
                    .open(&results)
                    .and_then(|f| f.set_len(good))
                    .map_err(|e| io_err("truncating results.jsonl", e))?;
            }
        }
        let cancel_at = n("cancel_at");
        let expired = m.get("expired") == Some(&JsonValue::Bool(true));
        let life = Lifecycle::restore(lines.len(), &ended, cancel_at.is_some(), expired)
            .map_err(|e| format!("results.jsonl: {e:?}"))?;
        Ok(Batch {
            id: s("id").ok_or("meta.json: no id")?,
            shape,
            owner: s("owner").unwrap_or_default(),
            created_at: n("created_at").unwrap_or(0),
            expires_at: n("expires_at").unwrap_or(0),
            endpoint: s("endpoint").unwrap_or_else(|| MESSAGES.to_string()),
            input_file_id: s("input_file_id"),
            metadata: m.get("metadata").filter(|v| !matches!(v, JsonValue::Null)).cloned(),
            in_progress_at: n("in_progress_at"),
            cancel_at,
            ended_at: n("ended_at"),
            output_file_id: s("output_file_id"),
            error_file_id: s("error_file_id"),
            finalized: m.get("finalized") == Some(&JsonValue::Bool(true)),
            life,
            lines,
            custom_ids,
            bytes: dir_bytes(dir),
        })
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `(used, quota)` bytes.
    pub fn usage(&self) -> (u64, u64) {
        (self.lock().used, self.opts.quota_bytes)
    }

    pub fn count(&self) -> usize {
        self.lock().batches.len()
    }

    pub(super) fn persist(&self, b: &Batch) -> Result<(), String> {
        write_atomic(&b.dir(&self.dir).join("meta.json"), b.meta_json().as_bytes())
    }

    /// Stores a new batch of `items` (`custom_id`, the request's url, its body) and returns it.
    // TODO(rusty-bends-overhaul): a batch is stored only when its bytes fit the quota with every other batch's.
    pub(super) fn create(
        &self,
        shape: Shape,
        owner: &Owner,
        endpoint: &str,
        input_file_id: Option<String>,
        metadata: Option<JsonValue>,
        items: Vec<(String, String, JsonValue)>,
    ) -> Result<String, (u16, String)> {
        if items.is_empty() {
            return Err((400, "a batch needs at least one request".into()));
        }
        if items.len() as u64 > self.opts.max_requests {
            return Err((
                413,
                format!("the batch has {} requests; this server takes at most {} (--batch-max-requests)", items.len(), self.opts.max_requests),
            ));
        }
        let mut text = String::new();
        let mut lines = Vec::with_capacity(items.len());
        let mut custom_ids = Vec::with_capacity(items.len());
        for (cid, url, body) in &items {
            let line = format!("{{\"custom_id\":{},\"url\":{},\"body\":{}}}\n", jq(cid), jq(url), body.dump());
            lines.push((text.len() as u64, line.len() as u32));
            custom_ids.push(cid.clone());
            text.push_str(&line);
            if text.len() as u64 > self.opts.max_input_bytes {
                return Err((
                    413,
                    format!("the batch's requests take more than {} bytes (--batch-max-mb)", self.opts.max_input_bytes),
                ));
            }
        }
        let need = text.len() as u64 + 1024;
        {
            let mut g = self.lock();
            let (used, quota) = (g.used + g.next, self.opts.quota_bytes);
            if used.saturating_add(need) > quota {
                return Err((
                    413,
                    format!("the batch store holds {used} of {quota} bytes; this batch needs {need} more (--batch-quota-gb)"),
                ));
            }
            g.next += need;
        }
        let now = now_secs();
        let mut b = Batch {
            id: new_id(shape),
            shape,
            owner: owner.recorded().to_string(),
            created_at: now,
            expires_at: now + EXPIRY_SECS,
            endpoint: endpoint.to_string(),
            input_file_id,
            metadata,
            in_progress_at: Some(now),
            cancel_at: None,
            ended_at: None,
            output_file_id: None,
            error_file_id: None,
            finalized: shape == Shape::Messages,
            life: Lifecycle::new(items.len()),
            lines,
            custom_ids,
            bytes: 0,
        };
        let dir = b.dir(&self.dir);
        let written = fs::create_dir(&dir)
            .map_err(|e| io_err("creating the batch", e))
            .and_then(|()| {
                let mut f = File::create(dir.join("requests.jsonl")).map_err(|e| io_err("requests.jsonl", e))?;
                f.write_all(text.as_bytes()).and_then(|()| f.sync_data()).map_err(|e| io_err("requests.jsonl", e))?;
                File::create(dir.join("results.jsonl")).map_err(|e| io_err("results.jsonl", e))?;
                self.persist(&b)
            });
        let mut g = self.lock();
        g.next -= need;
        if let Err(e) = written {
            let _ = fs::remove_dir_all(&dir);
            return Err((500, e));
        }
        b.bytes = dir_bytes(&dir);
        g.used += b.bytes;
        let json = b.json("");
        g.batches.push(b);
        drop(g);
        self.wake.notify_all();
        Ok(json)
    }

    /// Appends request `i`'s end to the batch's results.
    pub(super) fn record(&self, b: &mut Batch, used: &mut u64, i: usize, state: ItemState, status: u16, body: &str) {
        let mut line = result_line(i, state, status, body);
        // TODO(rusty-bends-overhaul): a result past the quota is recorded as a short error, never dropped.
        if used.saturating_add(line.len() as u64) > self.opts.quota_bytes {
            let msg = format!(
                "the reply ({} bytes) does not fit the batch store ({} of {} bytes used; --batch-quota-gb)",
                line.len(),
                used,
                self.opts.quota_bytes
            );
            line = result_line(i, ItemState::Errored, 507, &jq(&msg));
        }
        let path = b.dir(&self.dir).join("results.jsonl");
        let ok = OpenOptions::new()
            .append(true)
            .open(&path)
            .and_then(|mut f| f.write_all(line.as_bytes()).and_then(|()| f.sync_data()));
        if let Err(e) = ok {
            eprintln!("[server] batch {}: recording request {i}: {e}", b.id);
        }
        b.bytes += line.len() as u64;
        *used += line.len() as u64;
    }

    pub(super) fn ended(&self, b: &mut Batch) {
        if b.life.phase() == Phase::Ended && b.ended_at.is_none() {
            b.ended_at = Some(now_secs());
        }
        if let Err(e) = self.persist(b) {
            eprintln!("[server] batch {}: {e}", b.id);
        }
    }

    pub(super) fn find<'a>(g: &'a mut Inner, owner: &Owner, id: &str, shape: Shape) -> Option<&'a mut Batch> {
        g.batches
            .iter_mut()
            .find(|b| b.id == id && b.shape == shape && b.owner == owner.recorded())
    }

    /// Cancels a batch (idempotent): its pending requests end canceled now, a running one when
    /// the runner sees it.
    pub(super) fn cancel(&self, owner: &Owner, id: &str, shape: Shape) -> Option<String> {
        let mut g = self.lock();
        let inner = &mut *g;
        let b = inner.batches.iter_mut().find(|b| b.id == id && b.shape == shape && b.owner == owner.recorded())?;
        let ended = b.life.cancel();
        if b.life.cancel_requested() && b.cancel_at.is_none() {
            b.cancel_at = Some(now_secs());
        }
        for i in ended {
            self.record(b, &mut inner.used, i, ItemState::Canceled, 0, "null");
        }
        self.ended(b);
        let json = b.json("");
        drop(g);
        self.wake.notify_all();
        Some(json)
    }

    pub(super) fn cancel_requested(&self, id: &str) -> bool {
        self.lock().batches.iter().any(|b| b.id == id && b.life.cancel_requested())
    }

    /// Removes an ended batch. `Err(true)`: it has not ended.
    pub(super) fn delete(&self, owner: &Owner, id: &str, shape: Shape) -> Result<(), bool> {
        let mut g = self.lock();
        let pos = g
            .batches
            .iter()
            .position(|b| b.id == id && b.shape == shape && b.owner == owner.recorded())
            .ok_or(false)?;
        if g.batches[pos].life.phase() != Phase::Ended {
            return Err(true);
        }
        let b = g.batches.remove(pos);
        g.used = g.used.saturating_sub(b.bytes);
        let _ = fs::remove_dir_all(b.dir(&self.dir));
        Ok(())
    }

    pub(super) fn read_request(&self, b: &Batch, i: usize) -> Result<(String, JsonValue), String> {
        let (off, len) = b.lines[i];
        let mut f = File::open(b.dir(&self.dir).join("requests.jsonl")).map_err(|e| io_err("requests.jsonl", e))?;
        f.seek(SeekFrom::Start(off)).map_err(|e| io_err("requests.jsonl", e))?;
        let mut buf = vec![0u8; len as usize];
        f.read_exact(&mut buf).map_err(|e| io_err("requests.jsonl", e))?;
        let v = std::str::from_utf8(&buf)
            .ok()
            .and_then(|t| parse_json(t.trim_end()).ok())
            .ok_or("requests.jsonl: a line does not parse")?;
        let url = v.get("url").and_then(JsonValue::as_str).unwrap_or(MESSAGES).to_string();
        Ok((url, v.get("body").cloned().unwrap_or(JsonValue::Null)))
    }

    /// The next request to run: the oldest open batch's first pending request whose model
    /// `may_run` lets run now. The request is started.
    pub(super) fn next_job(&self, may_run: &dyn Fn(Option<&str>) -> bool) -> Option<Job> {
        let candidates: Vec<(String, usize, Shape)> = {
            let mut g = self.lock();
            g.batches
                .iter_mut()
                .filter_map(|b| b.life.next_pending().map(|i| (b.id.clone(), i, b.shape)))
                .collect()
        };
        for (id, i, shape) in candidates {
            let read = {
                let g = self.lock();
                let Some(b) = g.batches.iter().find(|b| b.id == id) else { continue };
                self.read_request(b, i)
            };
            let (url, body) = match read {
                Ok(r) => r,
                Err(e) => {
                    // a request that can not be read back ends errored
                    let mut g = self.lock();
                    let inner = &mut *g;
                    if let Some(b) = inner.batches.iter_mut().find(|b| b.id == id) {
                        if b.life.start(i).is_ok() && b.life.finish(i, Outcome::Errored).is_ok() {
                            self.record(b, &mut inner.used, i, ItemState::Errored, 500, &jq(&e));
                            self.ended(b);
                        }
                    }
                    continue;
                }
            };
            let model = body.get("model").and_then(JsonValue::as_str).map(str::to_string);
            if !may_run(model.as_deref()) {
                continue;
            }
            let mut g = self.lock();
            let Some(b) = g.batches.iter_mut().find(|b| b.id == id) else { continue };
            if b.life.start(i).is_err() {
                continue;
            }
            // a batch request is never streamed
            let mut body = body;
            if let JsonValue::Object(o) = &mut body {
                o.retain(|(k, _)| k != "stream");
            }
            return Some(Job { batch: id, index: i, shape, url, body: body.dump().into_bytes() });
        }
        None
    }

    pub(super) fn finish_job(&self, job: &Job, end: JobEnd) {
        let mut g = self.lock();
        let inner = &mut *g;
        let Some(b) = inner.batches.iter_mut().find(|b| b.id == job.batch) else { return };
        match end {
            JobEnd::GiveBack => {
                if let Ok(s) = b.life.give_back(job.index) {
                    if s.terminal() {
                        self.record(b, &mut inner.used, job.index, s, 0, "null");
                    }
                }
            }
            JobEnd::Canceled => {
                if b.life.finish(job.index, Outcome::Canceled).is_ok() {
                    self.record(b, &mut inner.used, job.index, ItemState::Canceled, 0, "null");
                }
            }
            JobEnd::Answered { status, body } => {
                let how = if (200..300).contains(&status) { Outcome::Succeeded } else { Outcome::Errored };
                if let Ok(s) = b.life.finish(job.index, how) {
                    let text = String::from_utf8_lossy(&body);
                    let body = match parse_json(text.trim()) {
                        Ok(v) => v.dump(),
                        Err(_) => jq(text.trim()),
                    };
                    self.record(b, &mut inner.used, job.index, s, status, &body);
                }
            }
        }
        self.ended(b);
        drop(g);
        self.wake.notify_all();
    }

    /// Expires overdue batches, removes ended ones past their keep, and writes the output files
    /// of ended OpenAI-shape batches.
    pub(super) fn sweep(&self, now: u64, files: Option<&FileStore>) {
        let mut g = self.lock();
        let inner = &mut *g;
        for b in inner.batches.iter_mut() {
            if b.life.phase() != Phase::Ended && now >= b.expires_at {
                for i in b.life.expire() {
                    self.record(b, &mut inner.used, i, ItemState::Expired, 0, "null");
                }
                self.ended(b);
            }
        }
        let keep = self.opts.keep_secs;
        let (gone, kept): (Vec<Batch>, Vec<Batch>) = std::mem::take(&mut inner.batches)
            .into_iter()
            .partition(|b| b.ended_at.is_some_and(|t| now >= t.saturating_add(keep)) && b.finalized);
        inner.batches = kept;
        for b in gone {
            inner.used = inner.used.saturating_sub(b.bytes);
            let _ = fs::remove_dir_all(b.dir(&self.dir));
        }
        let due: Vec<String> = inner
            .batches
            .iter()
            .filter(|b| b.life.phase() == Phase::Ended && !b.finalized)
            .map(|b| b.id.clone())
            .collect();
        drop(g);
        for id in due {
            self.finalize(&id, files);
        }
    }

    /// Writes an ended OpenAI-shape batch's output and error files into the Files API.
    pub(super) fn finalize(&self, id: &str, files: Option<&FileStore>) {
        let (owner, path, custom_ids) = {
            let g = self.lock();
            let Some(b) = g.batches.iter().find(|b| b.id == id) else { return };
            (Owner::from_recorded(&b.owner), b.dir(&self.dir).join("results.jsonl"), b.custom_ids.clone())
        };
        let (mut out, mut err) = (String::new(), String::new());
        for_each_result(&path, |i, state, status, body| {
            let cid = custom_ids.get(i).map_or("", String::as_str);
            let rid = format!("batch_req_{}", &crate::synapse::recipe_cache::sha256_hex(format!("{id}:{i}").as_bytes())[..24]);
            let response = |b: &JsonValue| {
                format!("{{\"status_code\":{status},\"request_id\":{},\"body\":{}}}", jq(&rid), b.dump())
            };
            match state {
                ItemState::Succeeded => out.push_str(&format!(
                    "{{\"id\":{},\"custom_id\":{},\"response\":{},\"error\":null}}\n",
                    jq(&rid),
                    jq(cid),
                    response(body)
                )),
                _ => {
                    let (code, msg, resp) = match state {
                        ItemState::Canceled => ("batch_cancelled", "the batch was cancelled before this request ended".to_string(), "null".to_string()),
                        ItemState::Expired => ("batch_expired", "the batch expired before this request ran".to_string(), "null".to_string()),
                        _ => {
                            let m = body
                                .get("error")
                                .and_then(|e| e.get("message"))
                                .and_then(JsonValue::as_str)
                                .map_or_else(|| format!("the request failed with status {status}"), str::to_string);
                            ("request_failed", m, response(body))
                        }
                    };
                    err.push_str(&format!(
                        "{{\"id\":{},\"custom_id\":{},\"response\":{resp},\"error\":{{\"code\":\"{code}\",\"message\":{}}}}}\n",
                        jq(&rid),
                        jq(cid),
                        jq(&msg)
                    ));
                }
            }
        });
        let store = |name: &str, text: &str| -> Option<String> {
            if text.is_empty() {
                return None;
            }
            let fs = files?;
            match fs.create(&owner, name, Some("application/jsonl"), "batch_output", true, text.as_bytes()) {
                Ok(m) => Some(m.id),
                Err(e) => {
                    eprintln!("[server] batch {id}: writing {name}: {}", e.message());
                    None
                }
            }
        };
        let output = store(&format!("{id}_output.jsonl"), &out);
        let error = store(&format!("{id}_error.jsonl"), &err);
        let mut g = self.lock();
        if let Some(b) = g.batches.iter_mut().find(|b| b.id == id) {
            b.output_file_id = output;
            b.error_file_id = error;
            b.finalized = true;
            if let Err(e) = self.persist(b) {
                eprintln!("[server] batch {id}: {e}");
            }
        }
    }

    /// Waits for news (a new batch, a cancel, an ended request) or `d`.
    pub(super) fn wait(&self, d: Duration) {
        let g = self.lock();
        let _ = self.wake.wait_timeout(g, d);
    }
}

