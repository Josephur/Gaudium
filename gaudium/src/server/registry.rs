//! Optional private registry. Publish a replacement only after normal startup
//! admission succeeds. A failed trial is never retried by the supervisor.
use super::*;
use crate::json::JsonValue;
use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

static TRIAL: AtomicBool = AtomicBool::new(false);
/// This server read the registry at start, so an edit takes effect after its restart.
static RESTORED: AtomicBool = AtomicBool::new(false);
static EDIT: Mutex<()> = Mutex::new(());
/// The configuration as the registry left it, before the Direct owners adjusted it. A change is
/// checked on it because the next start begins there too.
static BASE: std::sync::OnceLock<ServerConfig> = std::sync::OnceLock::new();

/// The configuration a change is made to and checked on.
pub(super) fn served(state: &AppState) -> &ServerConfig {
    BASE.get().unwrap_or(&state.cfg)
}

fn root() -> Option<PathBuf> {
    std::env::var_os("GAUDIUM_MODEL_REGISTRY")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
}

// Only opt-in sites can manage from the LAN. Never use forwarded client
// addresses or treat a browser header as proof of a trusted network.
fn trusted_peer(peer: std::net::Ipv4Addr, rules: &str) -> bool {
    peer.is_private()
        && rules.lines().any(|line| {
            let Some((addr, width)) = line.trim().split_once('/') else {
                return false;
            };
            let (Ok(net), Ok(bits)) = (addr.parse::<std::net::Ipv4Addr>(), width.parse::<u32>())
            else {
                return false;
            };
            (24..=32).contains(&bits) && (u32::from(net) ^ u32::from(peer)).leading_zeros() >= bits
        })
}

/// A request that a proxy or tunnel passed on: its TCP peer is the proxy, not the client.
pub(super) fn forwarded(headers: &HashMap<String, String>) -> bool {
    ["forwarded", "x-forwarded-for", "x-real-ip", "cf-connecting-ip", "via"]
        .iter()
        .any(|h| headers.contains_key(*h))
}

// TODO(rusty-bends-overhaul): a forwarded request is never trusted by its peer address.
pub(super) fn trusted_browser(req: &HttpRequest, conn: &Conn) -> bool {
    if forwarded(&req.headers) {
        return false;
    }
    let Some(std::net::IpAddr::V4(peer)) = conn.peer else {
        return false;
    };
    let Some(host) = req.headers.get("host") else {
        return false;
    };
    let Some(dir) = root() else { return false };
    matches!(conn.protocol(), crate::core::listener::ConnProtocol::Tls)
        && req
            .headers
            .get("sec-fetch-site")
            .is_some_and(|s| s == "same-origin")
        && (req.method == "GET"
            || req
                .headers
                .get("origin")
                .is_some_and(|s| s == &format!("https://{host}")))
        && fs::read_to_string(dir.join("hosts"))
            .is_ok_and(|s| s.lines().any(|h| h.eq_ignore_ascii_case(host)))
        && fs::read_to_string(dir.join("networks")).is_ok_and(|s| trusted_peer(peer, &s))
}

#[test]
fn browser_network_must_be_explicit_and_private() {
    let peer = std::net::Ipv4Addr::new(10, 42, 3, 8);
    assert!(trusted_peer(peer, &format!("{peer}/32")));
    assert!(!trusted_peer(peer, &format!("{peer}/8")));
    assert!(!trusted_peer(peer, ""));
    assert!(!trusted_peer(
        std::net::Ipv4Addr::LOCALHOST,
        &format!("{}/32", std::net::Ipv4Addr::LOCALHOST)
    ));
}

fn field<'a>(v: &'a JsonValue, k: &str) -> &'a str {
    v.get(k).and_then(JsonValue::as_str).unwrap_or("").trim()
}
fn label(name: &str) -> Result<&str, String> {
    if name.is_empty()
        || name.len() > 100
        || name.starts_with('.')
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return Err("Use 1–100 letters, digits, dots, dashes or underscores for the name.".into());
    }
    Ok(name)
}
fn location(base: &Path, raw: &str) -> Result<PathBuf, String> {
    let path = Path::new(raw);
    if !path.is_absolute() {
        return Err("Enter an absolute checkpoint path on the server.".into());
    }
    let p = path
        .canonicalize()
        .map_err(|_| "Checkpoint path does not exist on the server.")?;
    let roots = fs::read_to_string(base.join("roots"))
        .map_err(|_| "Model directories have not been configured.")?;
    if !roots
        .lines()
        .filter(|l| l.starts_with('/'))
        .filter_map(|l| Path::new(l).canonicalize().ok())
        .any(|r| p != r && p.starts_with(r))
    {
        return Err("Choose a checkpoint inside a configured model directory.".into());
    }
    Ok(p)
}

fn add(cfg: &mut ServerConfig, base: &Path, v: &JsonValue) -> Result<String, String> {
    let id = label(field(v, "id"))?;
    if cfg.models.iter().any(|m| m.id.eq_ignore_ascii_case(id)) {
        return Err("That model name is already registered.".into());
    }
    let dir = location(base, field(v, "path"))?;
    let draft = field(v, "draft");
    let draft_model = if draft.is_empty() {
        None
    } else {
        Some(location(base, draft)?)
    };
    let ctx = v
        .get("context")
        .and_then(JsonValue::as_u64)
        .ok_or("Enter a context length.")?;
    if !(1..=cfg.max_ctx).contains(&ctx) {
        return Err(format!(
            "Context must be between 1 and {} tokens.",
            cfg.max_ctx
        ));
    }
    // The context above is the model's total; `parallel` slots share it (`ctx_budget`).
    let slots = match v.get("parallel") {
        None => 1,
        Some(p) => p
            .as_u64()
            .filter(|&n| crate::verified::ln_lanes_arg_ok(n, crate::engine::MAX_EMBED_LANES))
            .ok_or_else(|| {
                format!(
                    "Parallel slots must be between 1 and {}.",
                    crate::engine::MAX_EMBED_LANES
                )
            })?,
    };
    let text = ModelText::open(&dir)?;
    let spec = text.spec()?;
    spec.validate().map_err(|e| e.to_string())?;
    text.tokenizer_for(&spec)?;
    if dir.is_dir()
        && !fs::read_dir(&dir)
            .map_err(|e| e.to_string())?
            .flatten()
            .any(|e| {
                e.path().extension().is_some_and(|ext| ext == "safetensors") && e.path().is_file()
            })
    {
        return Err("No Safetensors weights in this directory.".into());
    }
    if let Some(d) = &draft_model {
        if d == &dir || !d.join("config.json").is_file() {
            return Err("Choose a separate drafter directory with config.json.".into());
        }
    }
    cfg.models.push(ModelSpecEntry {
        id: id.into(),
        dir: dir.clone(),
    });
    cfg.per_model.push((
        id.into(),
        ModelRunOptions {
            draft_model,
            max_ctx: Some(ctx),
            parallel: Some(slots),
            ..Default::default()
        },
    ));
    if !super::embed_settings_of(cfg, id, &spec).is_ok_and(|(emb, _, _)| emb) {
        super::ctx_budget::CtxBudget::of(cfg, id).per_slot()?;
    }
    if cfg.mock_engine.is_none() {
        let (engine, _) = engine_config_of(cfg, id, &dir, served_max_ctx(cfg, id, &dir));
        let cap = crate::media::probe::probe_hw_media()
            .map(|p| p.dram_size_bytes)
            .filter(|&n| n > 0);
        if let Some(crate::engine::LaunchCheck::Refused(reason)) =
            crate::engine::launch_check(&engine, cap)?
        {
            return Err(reason);
        }
    }
    Ok(format!(
        r#"{{"id":{},"path":{},"draft":{},"context":{ctx},"parallel":{slots}}}"#,
        jq(id),
        jq(field(v, "path")),
        jq(draft)
    ))
}

fn active(base: &Path) -> Result<String, String> {
    match fs::read_to_string(base.join("active")) {
        Ok(s) => Ok(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(e.to_string()),
    }
}

/// Replace `name` in the registry with `text`, private to the server's user. A power cut leaves
/// the old file or the new one, never a part.
pub(super) fn publish(base: &Path, name: &str, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let editing = base.join("editing");
    let mut open = fs::OpenOptions::new();
    open.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut open, 0o600);
    let mut file = open.open(&editing)?;
    #[cfg(unix)]
    file.set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600))?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    rename(base, "editing", name)
}

fn rename(base: &Path, from: &str, to: &str) -> std::io::Result<()> {
    fs::rename(base.join(from), base.join(to))?;
    #[cfg(unix)]
    fs::File::open(base)?.sync_all()?;
    Ok(())
}

pub(super) fn restore(cfg: &mut ServerConfig) -> Result<(), String> {
    let Some(base) = root() else { return Ok(()) };
    TRIAL.store(restore_from(cfg, &base)?, Ordering::Release);
    let _ = BASE.set(cfg.clone());
    RESTORED.store(true, Ordering::Release);
    Ok(())
}

/// Applies the registry to `cfg`; `true` when it is a trial that [`commit`] must confirm.
// TODO(rusty-bends-overhaul): `pending` is tried once (it becomes `trial` before it is read),
// and only a new entry can fail a start: an accepted one that no longer loads is skipped.
pub(super) fn restore_from(cfg: &mut ServerConfig, base: &Path) -> Result<bool, String> {
    let accepted = active(base)?;
    let trial = base.join("pending").exists();
    let lines = if trial {
        rename(base, "pending", "trial").map_err(|e| e.to_string())?;
        fs::read_to_string(base.join("trial")).map_err(|e| e.to_string())?
    } else {
        accepted.clone()
    };
    // (a context is checked with the drafter its model ends up with)
    let (sizes, entries): (Vec<_>, Vec<_>) = lines.lines().partition(|l| context_entry(l).is_some());
    for line in entries.into_iter().chain(sizes) {
        // a refused entry may have changed the configuration before it was refused
        let mut next = cfg.clone();
        match apply(&mut next, base, line) {
            Ok(()) => *cfg = next,
            Err(e) if !trial || accepted.lines().any(|l| l == line) => {
                eprintln!("[server] WARNING: skipped a model registry entry: {e} ({line})");
            }
            Err(e) => return Err(format!("model registry: {e}")),
        }
    }
    Ok(trial)
}

/// The model and context of an entry that changes only the context of a served model.
fn context_entry(line: &str) -> Option<(String, u64)> {
    let v = json::parse_json(line).ok()?;
    if v.get("path").is_some() || v.get("head").is_some() {
        return None;
    }
    Some((field(&v, "id").to_string(), v.get("context")?.as_u64()?))
}

fn apply(cfg: &mut ServerConfig, base: &Path, line: &str) -> Result<(), String> {
    if let Some((id, ctx)) = context_entry(line) {
        let (next, _) = context::with(cfg, &id, ctx)?;
        // (the start itself says what it leaves out)
        context::check(&next, &id)?;
        *cfg = next;
        return Ok(());
    }
    let v = json::parse_json(line).map_err(|_| "Invalid server registry")?;
    if v.get("head").is_none() {
        return add(cfg, base, &v).map(|_| ());
    }
    let id = label(field(&v, "id"))?;
    let id = cfg
        .models
        .iter()
        .find(|m| m.id.eq_ignore_ascii_case(id))
        .map(|m| m.id.clone())
        .ok_or("The model of this DFusion head is not served.")?;
    let o = cfg
        .dfusion
        .as_mut()
        .ok_or("DFusion storage is not configured")?;
    let name = label(field(&v, "head"))?;
    o.model = Some(id);
    o.file = o.file.with_file_name(name);
    o.modes = crate::dfusion::Modes::parse("paused")?;
    Ok(())
}

pub(super) fn commit() -> Result<(), String> {
    if TRIAL.swap(false, Ordering::AcqRel) {
        let dir = root().ok_or("Missing registry")?;
        rename(&dir, "trial", "active").map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub(super) fn heads(state: &AppState, id: &str) -> Result<(PathBuf, Vec<(String, String)>), String> {
    let idx = state.model_named(id).ok_or("Unknown model")?;
    let m = &state.models[idx];
    let mut cfg = state.cfg.clone();
    let options = cfg
        .dfusion
        .as_mut()
        .ok_or("No DFusion storage configured")?;
    options.model = Some(id.to_string());
    let options = options.clone();
    let dir = options
        .file
        .parent()
        .ok_or("No checkpoint folder")?
        .to_owned();
    let (mut target, _) = engine_config_of(&cfg, id, &m.dir, m.max_ctx);
    if let Some(direct::Comparison::Aliases(routes)) = &state.comparison {
        if let Some(r) = routes.get(id) {
            r.configure(&mut target);
        }
    }
    let mut files = fs::read_dir(&dir)
        .map_err(|e| e.to_string())?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("dfusion" | "dfusion-head")
            )
        })
        .collect::<Vec<_>>();
    files.sort();
    let mut rows = Vec::new();
    for (i, steps, active, readonly) in crate::dfusion::Runtime::compatible_files(
        options.clone(),
        &target,
        state.is_direct(idx),
        &files,
    )? {
        let Some(name) = files[i].file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if label(name).is_err() {
            continue;
        }
        let current = files[i] == options.file && fusion::selected(&state.cfg, id);
        rows.push((name.into(),format!(r#"{{"name":{},"current":{current},"steps":{steps},"active":{active},"readonly":{readonly}}}"#,jq(name))));
    }
    Ok((dir, rows))
}

pub(super) fn handle(
    state: &AppState,
    req: &HttpRequest,
    local: bool,
    stream: &mut Conn,
    action: &str,
    v: &JsonValue,
) {
    let Some(base) = root().filter(|_| RESTORED.load(Ordering::Acquire)) else {
        return write_error(
            stream,
            403,
            "permission_error",
            "Model management is not enabled on this server.",
        );
    };
    let allowed = (local || state.cfg.api_key.is_some() || trusted_browser(req, stream))
        && req
            .headers
            .get("sec-fetch-site")
            .is_none_or(|s| matches!(s.as_str(), "same-origin" | "none"))
        && req
            .headers
            .get("content-type")
            .is_some_and(|s| s.split(';').next() == Some("application/json"));
    if !allowed {
        return write_error(
            stream,
            403,
            "permission_error",
            "Open Gaudium over HTTPS on the local network to manage models.",
        );
    }
    if action == "management" {
        let mut choices = Vec::new();
        if let Ok(roots) = fs::read_to_string(base.join("roots")) {
            for dir in roots.lines().filter(|l| l.starts_with('/')) {
                let Ok(entries) = fs::read_dir(dir) else {
                    continue;
                };
                for entry in entries.flatten().take(512) {
                    let path = entry.path();
                    if path.join("config.json").is_file()
                        || (path.is_file() && path.extension().is_some_and(|e| e == "gguf"))
                    {
                        choices.push(jq(&path.to_string_lossy()));
                    }
                }
            }
        }
        choices.sort();
        return write_json(
            stream,
            200,
            &format!(r#"{{"ok":true,"folders":[{}]}}"#, choices.join(",")),
        );
    }
    let settled = || {
        let slot = state.slot.lock().unwrap();
        slot.switching_for.is_none()
            && matches!(slot.lifecycle, Lifecycle::Ready(_) | Lifecycle::Parked | Lifecycle::Failed(_))
    };
    let served = served(state);
    if action == "context_limits" {
        // (the checks note which features a model can take, as its load does)
        if !settled() {
            return write_error(stream, 409, "invalid_request_error", "Wait for the model to load.");
        }
        return match context::describe(state, served, field(v, "id")) {
            Ok(data) => write_json(stream, 200, &data),
            Err(msg) => write_error(stream, 400, "invalid_request_error", &msg),
        };
    }
    let (mut refused, mut notice) = (400, None);
    let _edit = EDIT.lock().unwrap_or_else(|e| e.into_inner());
    let result = (|| -> Result<Option<String>, String> {
        let id = label(field(v, "id"))?;
        if action == "heads" {
            let (_, rows) = heads(state, id)?;
            return Ok(Some(format!(
                r#"{{"heads":[{}]}}"#,
                rows.into_iter().map(|r| r.1).collect::<Vec<_>>().join(",")
            )));
        }
        // TODO(rusty-bends-overhaul): refuse edits during active work, then
        // use the normal shutdown path to drain every owner before reopening.
        let idle = || {
            let slot = state.slot.lock().unwrap();
            if slot.active_requests != 0
                || slot.waiting.iter().any(|&n| n != 0)
                || slot.switching_for.is_some()
                || !matches!(
                    slot.lifecycle,
                    Lifecycle::Ready(_) | Lifecycle::Parked | Lifecycle::Failed(_)
                )
                || crate::signals::term_requested()
            {
                return Err("Wait for generation or switching to finish.".to_string());
            }
            Ok(slot)
        };
        // A client that waits asks again and again: refuse before the slow checks.
        if let Err(e) = idle() {
            refused = 409;
            return Err(e);
        }
        let mut lines = active(&base)?;
        let record = if action == "register" {
            if lines.lines().count() >= 64 {
                return Err("Registry is full.".into());
            }
            add(&mut state.cfg.clone(), &base, v)?
        } else if action == "set_context" {
            String::new()
        } else {
            let (dir, rows) = heads(state, id)?;
            let name = label(field(v, "head"))?;
            if v.get("create").and_then(JsonValue::as_bool) == Some(true) {
                if !name.ends_with(".dfusion")
                    || dir.join(name).try_exists().map_err(|e| e.to_string())?
                {
                    return Err("Use a new checkpoint name ending in .dfusion.".into());
                }
            } else if !rows.iter().any(|r| r.0 == name) {
                return Err("Choose a compatible checkpoint.".into());
            }
            lines = lines
                .lines()
                .filter(|l| !l.starts_with("{\"head\":"))
                .map(|l| format!("{l}\n"))
                .collect();
            format!(r#"{{"head":{},"id":{}}}"#, jq(name), jq(id))
        };
        if !record.is_empty() {
            lines = format!("{lines}{record}\n");
        }
        // a head and a context change together in one restart
        if action != "register" && (action == "set_context" || v.get("context").is_some()) {
            let asked = v.get("context").and_then(JsonValue::as_u64).ok_or("Enter a context length in tokens.")?;
            let id = &state.models[state.model_named(id).ok_or("Unknown model")?].id;
            let mut next = served.clone();
            if !record.is_empty() {
                apply(&mut next, &base, &record)?;
            }
            let (next, ctx) = context::with(&next, id, asked)?;
            notice = context::check(&next, id)?;
            lines = lines
                .lines()
                .filter(|l| context_entry(l).is_none_or(|(own, _)| &own != id))
                .map(|l| format!("{l}\n"))
                .collect();
            lines += &format!("{{\"context\":{ctx},\"id\":{}}}\n", jq(id));
        }
        // (held until the trial is written, so no request starts in between)
        let _slot = idle().inspect_err(|_| refused = 409)?;
        publish(&base, "pending", &lines).map_err(|e| e.to_string())?;
        Ok(None)
    })();
    match result {
        Err(msg) => write_error(stream, refused, "invalid_request_error", &msg),
        Ok(Some(data)) => write_json(stream, 200, &data),
        Ok(None) => {
            write_json(stream, 200, &format!(r#"{{"restarting":true,"notice":{}}}"#, notice.as_deref().map_or("null".into(), jq)));
            crate::signals::term_flag().store(true, Ordering::Release);
        }
    }
}

#[test]
fn names_and_roots_are_bounded() {
    assert!(label("head-1.dfusion").is_ok());
    for bad in ["", "..", "a/b", "a\nb", "x=y"] {
        assert!(label(bad).is_err());
    }
    assert!(location(Path::new("."), "relative").is_err());
}

#[cfg(unix)]
#[test]
fn a_checkpoint_stays_inside_its_root_after_links_are_followed() {
    let base = std::env::temp_dir().join(format!("gaudium-registry-roots-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let (inside, outside) = (base.join("models/a"), base.join("private"));
    fs::create_dir_all(&inside).unwrap();
    fs::create_dir_all(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, base.join("models/link")).unwrap();
    let models = base.join("models");
    fs::write(base.join("roots"), models.to_str().unwrap()).unwrap();
    let at = |p: &Path| location(&base, p.to_str().unwrap());
    assert!(at(&inside).is_ok());
    for bad in [models.clone(), models.join("link"), models.join("../private"), outside] {
        assert!(at(&bad).is_err(), "{bad:?}");
    }
    fs::remove_dir_all(&base).unwrap();
}
