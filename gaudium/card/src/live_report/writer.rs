//! Background heartbeat writer thread, atomic JSON status flushing, `/proc` memory readers,
//! and JSON value formatting.

use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::verified::{live_write_route, LiveWrite};

use super::lock::note_holder;
use super::*;

pub(super) fn read_hostname() -> Option<String> {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_proc_ram_gb() -> Option<[Option<f64>; 5]> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    let keys = ["VmRSS:", "RssAnon:", "RssFile:", "RssShmem:", "VmSwap:"];
    let mut vals = [None; 5];
    for line in text.lines() {
        for (i, key) in keys.iter().enumerate() {
            if let Some(rest) = line.strip_prefix(key) {
                if let Some(num_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = num_str.parse::<f64>() {
                        vals[i] = Some(kb * 1024.0 / 1e9);
                    }
                }
            }
        }
    }
    vals[0].map(|_| vals)
}

pub(super) fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(super) fn json_opt_f64(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() && x >= 0.0 => format!("{x:.prec$}"),
        _ => "null".to_string(),
    }
}

/// A status change is to reach the record. With a writer thread the caller only wakes it (a
/// forced change) or leaves the change to its next periodic write; without one the caller writes.
pub(super) fn request_write(shared: &Shared, force: bool) {
    note_progress();
    if !shared.write_files {
        return;
    }
    match live_write_route(shared.has_writer.load(Ordering::Acquire), force) {
        LiveWrite::LwInline => flush(shared, force, false),
        LiveWrite::LwWake => {
            let (lk, cv) = &shared.wake;
            let mut w = lk.lock().unwrap();
            if !w.forced {
                w.forced = true;
                cv.notify_one();
            }
        }
        LiveWrite::LwDefer => {}
    }
}

/// The writer thread: a forced write as soon as one is asked for, else the 1-second heartbeat
/// write. A forced write that is still waiting when the reporter is dropped is written first.
pub(super) fn writer_loop(shared: &Shared) {
    let (lk, cv) = &shared.wake;
    let mut w = lk.lock().unwrap();
    loop {
        if w.forced {
            w.forced = false;
            drop(w);
            flush(shared, true, false);
            w = lk.lock().unwrap();
            continue;
        }
        if w.stop {
            break;
        }
        let (guard, timeout) = cv.wait_timeout(w, Duration::from_secs(1)).unwrap();
        w = guard;
        if timeout.timed_out() && !w.forced && !w.stop {
            drop(w);
            flush(shared, false, true);
            w = lk.lock().unwrap();
        }
    }
}

pub(super) fn flush(shared: &Shared, force: bool, heartbeat: bool) {
    if !shared.write_files {
        return;
    }
    let _wg = shared.write_lock.lock().unwrap();
    #[cfg(test)]
    {
        *shared.last_writer.lock().unwrap() = Some(thread::current().id());
    }
    let host_ram = read_proc_ram_gb();
    let wall_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let now_unix = wall_s as u64;

    let (payload, holder_note, hbm_used_bytes) = {
        let mut st = shared.state.lock().unwrap();
        let t = st.origin.elapsed().as_secs_f64();
        if !force && !heartbeat && (t - st.last_write_s) < 1.0 {
            return;
        }
        if heartbeat && (t - st.last_write_s) < 0.5 {
            return;
        }
        st.last_write_s = t;

        let mut j = String::with_capacity(768);
        j.push_str("{\"schema\":1,\"engine\":");
        j.push_str(&json_quote(&st.engine));
        j.push_str(",\"engine_version\":");
        j.push_str(&json_quote(&st.version));
        j.push_str(",\"source\":");
        j.push_str(&json_quote(&st.source));
        j.push_str(",\"owner\":");
        j.push_str(&json_quote(&st.owner));
        j.push_str(&format!(
            ",\"pid\":{},\"ts\":{:.3},\"phase\":",
            st.pid, wall_s
        ));
        j.push_str(&json_quote(&st.phase));
        if let Some(p) = progress_at_s() {
            j.push_str(&format!(",\"progress_at\":{p:.3}"));
        }
        if let Some((since, what)) = oldest_busy() {
            j.push_str(&format!(",\"busy_since\":{since:.3},\"busy\":"));
            j.push_str(&json_quote(&what));
        }

        if !st.model.is_empty() {
            j.push_str(",\"model\":");
            j.push_str(&json_quote(&st.model));
        }
        if !st.method.is_empty() {
            j.push_str(",\"method\":");
            j.push_str(&json_quote(&st.method));
        }

        match st.prompt_tokens {
            Some(p) => j.push_str(&format!(",\"prompt_tokens\":{p}")),
            None => j.push_str(",\"prompt_tokens\":null"),
        }
        j.push_str(&format!(
            ",\"prompt_cached\":{},\"gen_tokens\":{}",
            st.prompt_cached, st.gen_tokens
        ));
        match st.prompt_tokens {
            Some(p) => j.push_str(&format!(",\"context_pos\":{}", st.context_pos_now(p))),
            None => j.push_str(",\"context_pos\":null"),
        }

        j.push_str(&format!(
            ",\"decode_tok_s\":{},\"decode_tok_s_run\":{},\"ttft_ms\":{}",
            json_opt_f64(st.rate, 2),
            json_opt_f64(st.rate_run, 2),
            json_opt_f64(st.ttft_ms, 1),
        ));
        j.push_str(&format!(
            ",\"tok_per_launch\":{},\"ms_per_launch\":{},\"accept_rate\":{}",
            json_opt_f64(st.tok_per_launch, 3),
            json_opt_f64(st.ms_per_launch, 2),
            json_opt_f64(st.accept_rate, 3),
        ));
        let running = if matches!(st.phase.as_str(), "prefill" | "decode") {
            st.lanes.as_ref().map_or(1, |l| l.running)
        } else { 0 };
        if let Some(l) = &st.lanes {
            j.push_str(&format!(",\"lane_session\":{}", l.joined));
        }
        j.push_str(&format!(",\"requests_running\":{running}"));
        st.push_lifecycle_fields(&mut j);

        if let Some(h) = st.hbm_gb {
            j.push_str(&format!(
                ",\"hbm\":{{\"weights_gb\":{},\"kv_gb\":{},\"state_gb\":{},\"scratch_gb\":{},\"other_gb\":{}}}",
                json_opt_f64(Some(h[0]), 3),
                json_opt_f64(Some(h[1]), 3),
                json_opt_f64(Some(h[2]), 3),
                json_opt_f64(Some(h[3]), 3),
                json_opt_f64(Some(h[4]), 3),
            ));
            if !st.hbm_detail.is_empty() {
                j.push_str(",\"hbm_detail\":");
                j.push_str(&st.hbm_detail);
            }
            if !st.hbm_kinds.is_empty() {
                j.push_str(",\"hbm_kinds\":");
                j.push_str(&st.hbm_kinds);
            }
        }
        if !st.sources.is_empty() {
            j.push_str(",\"sources\":");
            j.push_str(&st.sources);
        }
        if let Some(hr) = host_ram {
            j.push_str(&format!(
                ",\"host_ram\":{{\"rss_gb\":{},\"anon_gb\":{},\"file_gb\":{},\"shmem_gb\":{},\"swap_gb\":{},\"parts\":{{",
                json_opt_f64(hr[0], 3),
                json_opt_f64(hr[1], 3),
                json_opt_f64(hr[2], 3),
                json_opt_f64(hr[3], 3),
                json_opt_f64(hr[4], 3),
            ));
            let media = crate::hostmem::media_held();
            let media = (media > 0).then(|| ("pictures and clips of the requests", media as f64 / 1e9, false));
            let parts = st.host_parts.iter().map(|(k, &(gb, file_backed))| (k.as_str(), gb, file_backed));
            for (idx, (k, gb, file_backed)) in parts.chain(media).enumerate() {
                if idx > 0 {
                    j.push(',');
                }
                j.push_str(&format!(
                    "{}:{{\"gb\":{},\"file\":{}}}",
                    json_quote(k),
                    json_opt_f64(Some(gb), 3),
                    if file_backed { "true" } else { "false" }
                ));
            }
            j.push_str("}}");
        }
        if !st.profile.is_empty() {
            j.push_str(",\"profile\":");
            j.push_str(&st.profile);
        }
        j.push_str(",\"notes\":");
        j.push_str(&json_quote(&st.notes));
        j.push_str("}\n");

        let model_label = if st.model.is_empty() {
            st.engine.as_str()
        } else {
            st.model.as_str()
        };
        let note_line = if st.notes.is_empty() {
            format!("{model_label} ({})", st.phase)
        } else {
            format!("{model_label} ({}: {})", st.phase, st.notes)
        };
        let progress_line = if st.notes.is_empty() {
            st.phase.clone()
        } else {
            format!("{}: {}", st.phase, st.notes)
        };
        let progress_line = st.progress_text().unwrap_or(progress_line);
        let holder = shared.holder_path.is_some().then(|| {
            (
                note_line.replace('\n', " "),
                progress_line.replace('\n', " "),
            )
        });

        (j, holder, st.hbm_used_bytes)
    };

    // Publish the machine copy first, even when the optional job destination fails.
    let publish = |path: &Path, tmp: &Path| {
        if let Ok(mut f) = fs::File::create_new(tmp) {
            let _ = f.set_permissions(fs::Permissions::from_mode(0o666));
            if f.write_all(payload.as_bytes()).is_err() || fs::rename(tmp, path).is_err() {
                let _ = fs::remove_file(tmp);
            }
        }
    };
    publish(&shared.path, &shared.tmp_path);
    if let Some((path, tmp)) = &shared.job_copy {
        publish(path, tmp);
    }

    if let (Some(dir), Some(hp), Some(ht), Some((note, progress))) = (
        &shared.lock_dir,
        &shared.holder_path,
        &shared.holder_tmp_path,
        holder_note,
    ) {
        note_holder(dir, hp, ht, shared.card_owner.as_deref(), &note, &progress);
    }

    if let (Some(shm_path), Some(used_bytes)) = (&shared.shm_path, hbm_used_bytes) {
        let mut shm_buf = [0u8; 24];
        shm_buf[0..8].copy_from_slice(&1u64.to_ne_bytes());
        shm_buf[8..16].copy_from_slice(&now_unix.to_ne_bytes());
        shm_buf[16..24].copy_from_slice(&used_bytes.to_ne_bytes());
        if let Ok(mut f) = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(shm_path)
        {
            let _ = f.write_all(&shm_buf);
            let _ = fs::set_permissions(shm_path, fs::Permissions::from_mode(0o644));
        }
    }
}
