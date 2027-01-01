//! Optional private registry. Publish a replacement only after normal startup
//! admission succeeds. A failed trial is never retried by the supervisor.
use super::*;
use crate::dfusion::{Fit, Needs, Options, Origin, Runtime, Saved};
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
/// How a line begins that names a DFusion file.
const HEAD: &str = "{\"head\":";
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

/// Whether the model screen of this server can change how its models are loaded.
pub fn managed() -> bool {
    root().is_some()
}

/// Resolve a named option against the models available after registration.
pub fn require_model_alias(models: &[ModelSpecEntry], id: &str) -> Result<(), String> {
    if models.iter().any(|model| model.id == id) {
        Ok(())
    } else {
        Err(format!("unknown model alias '{id}'. Register it with --model {id}=<checkpoint>"))
    }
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

// TODO(proof #1217): a forwarded request is never trusted by its peer address.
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

#[cfg(test)]
pub(super) fn add_with(
    cfg: &mut ServerConfig,
    base: &Path,
    v: &JsonValue,
    selection: Option<&mut direct::Selection>,
    admit_now: bool,
) -> Result<String, String> {
    add_with_preflight_cap(cfg, base, v, selection, admit_now, None, &super::context::capacity_for)
}

#[cfg(test)]
pub(super) fn add_with_capacity(
    cfg: &mut ServerConfig,
    base: &Path,
    v: &JsonValue,
    selection: Option<&mut direct::Selection>,
    admit_now: bool,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
) -> Result<String, String> {
    add_with_preflight_cap(cfg, base, v, selection, admit_now, None, cap_of)
}

/// Deferred Stage 1A validations that a Phase 2 saved load entry (`context` / `formats`)
/// may supersede during [`restore_lines`]. Live registration passes [`Deferred::default`].
#[derive(Default)]
struct Deferred {
    /// A saved `Load::Context` entry exists for this alias, so base `CtxBudget::per_slot`
    /// is checked on the effective Phase 2 context instead of the superseded base context.
    context: bool,
    /// A saved `Load::Formats` entry parses to a drafter choice that may supersede a stale
    /// base or CLI drafter path; any validation error is carried to Phase 2 fallback.
    supersedes_draft: Option<formats::Drafter>,
}

fn add_with_preflight_cap(
    cfg: &mut ServerConfig,
    base: &Path,
    v: &JsonValue,
    mut selection: Option<&mut direct::Selection>,
    admit_now: bool,
    lanes_ready: Option<&dyn Fn() -> Result<(), String>>,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
) -> Result<String, String> {
    let (line, _) = bind(cfg, base, v, selection.as_deref_mut(), admit_now, &Deferred::default())?;
    if let Some(sel) = selection.filter(|_| admit_now) {
        let id = label(field(v, "id"))?;
        let dir = cfg.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir.clone();
        let cap = cap_of(cfg, id);
        sel.admit_added_with_preflight(cfg, id, &dir, cap.clone().ok().flatten(), lanes_ready.filter(|_| cfg.mock_engine.is_none()))?;
        // (a wrong option is told first: it needs no card)
        cap?;
    }
    Ok(line)
}

/// Adds the model of `v` to `cfg` and to its Direct owner, without a plan of its load, and gives its line of the
/// registry plus any deferred drafter error superseded by a Phase 2 `formats` entry.
/// `asked`: `v` is a new request, not a line of the registry.
fn bind(
    cfg: &mut ServerConfig,
    base: &Path,
    v: &JsonValue,
    selection: Option<&mut direct::Selection>,
    asked: bool,
    defer: &Deferred,
) -> Result<(String, Option<String>), String> {
    let id = label(field(v, "id"))?;
    if cfg.models.iter().any(|m| m.id.eq_ignore_ascii_case(id)) {
        return Err("That model name is already registered.".into());
    }
    let dir = location(base, field(v, "path"))?;
    if dir.join("model_index.json").is_file() {
        return Err("Image models cannot be registered as text models.".into());
    }
    // A drafter of the command line, its `mtp`, or a saved Phase 2 `formats` entry replaces the
    // kept one. The kept one is not read then, and may be gone; a new request (`asked`) names one
    // that is there, since it is kept for later starts.
    // TODO(proof #1217): the drafter a load reads is always checked, a replaced one never
    // refuses a start, and any deferred drafter error is enforced if Phase 2 skips `formats`.
    let draft = field(v, "draft");
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let replaced = own.is_some_and(|o| o.own_mtp || o.draft_model.is_some());
    let supersedes = |raw: &Path| {
        !asked
            && defer.supersedes_draft.as_ref().is_some_and(|next| match next {
                formats::Drafter::File(p) => p != raw,
                formats::Drafter::None | formats::Drafter::Own => true,
            })
    };
    let mut deferred_draft_err: Option<String> = None;
    let draft_model = if draft.is_empty() || replaced && !asked {
        None
    } else {
        match location(base, draft).and_then(|d| {
            if d == dir || !d.join("config.json").is_file() {
                Err("Choose a separate drafter directory with config.json.".into())
            } else {
                Ok(d)
            }
        }) {
            Ok(d) => Some(d),
            Err(e) if supersedes(Path::new(draft)) => {
                deferred_draft_err = Some(e);
                Some(PathBuf::from(draft))
            }
            Err(e) => return Err(e),
        }
    };
    let own_draft = own.filter(|o| !o.own_mtp).and_then(|o| o.draft_model.clone()).filter(|d| d.as_os_str() != "off");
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
            .filter(|&n| n >= 1)
            .ok_or_else(|| "Parallel slots must be at least 1.".to_string())?,
    };
    let text = ModelText::open(&dir)?;
    let spec = text.spec()?;
    spec.validate().map_err(|e| e.to_string())?;
    text.tokenizer_for(&spec)?;
    if dir.is_dir()
        && !crate::gguf::looks_like_gguf(&dir)
        && !fs::read_dir(&dir)
            .map_err(|e| e.to_string())?
            .flatten()
            .any(|e| {
                e.path().extension().is_some_and(|ext| ext == "safetensors") && e.path().is_file()
            })
    {
        return Err("No Safetensors weights in this directory.".into());
    }
    if let Some(d) = own_draft {
        let there = d.join("config.json").is_file() || crate::gguf::dflash2::is_dflash_gguf(&d);
        if !there || d.canonicalize().is_ok_and(|d| d == dir) {
            let err = format!("--draft-model {id}={} names no separate drafter.", d.display());
            if supersedes(&d) {
                deferred_draft_err.get_or_insert(err);
            } else {
                return Err(err);
            }
        }
    }
    cfg.models.push(ModelSpecEntry {
        id: id.into(),
        dir: dir.clone(),
    });
    // Preserve any prior per-model CLI options when registering or restoring an alias:
    // explicit CLI per-model flags take precedence over base registration fields, while
    // Phase 2 screen overrides (`context`, `formats`) apply on top. Never bake a temporary
    // CLI override into the serialized registration record (`slots`).
    // TODO(proof #1217): a registered alias merges into its existing per-model options
    // with uniform CLI-over-registration precedence, never pushing a shadowed duplicate entry
    // and never persisting a temporary CLI lane override into the registry record.
    if let Some((_, own)) = cfg.per_model.iter_mut().find(|(k, _)| k == id) {
        if own.draft_model.is_none() && !own.own_mtp {
            own.draft_model = draft_model;
        }
        own.max_ctx.get_or_insert(ctx);
        own.parallel.get_or_insert(slots);
    } else {
        cfg.per_model.push((
            id.into(),
            ModelRunOptions {
                draft_model,
                max_ctx: Some(ctx),
                parallel: Some(slots),
                ..Default::default()
            },
        ));
    }
    // When a saved Phase 2 `context` override exists for this alias, defer per-slot budget
    // checking until Phase 2 evaluates the effective context (and recheck on fallback if skipped).
    // TODO(proof #1217): no non-embedding alias survives restore with `per_slot()` failing,
    // while a valid saved context override is never rejected against a smaller superseded base context.
    if !defer.context {
        super::ctx_budget::CtxBudget::of(cfg, id).per_slot()?;
    }
    if let Some(sel) = selection {
        let family = sel.bind_added(cfg, id, &dir)?;
        // TODO(proof #1217): registration validates effective patches against the new
        // checkpoint before the request can write pending and restart the server.
        if asked && cfg.mock_engine.is_none() {
            crate::weight_patch::options().validate_alias(id, &dir, family != ModelFamily::NemoChonk)?;
        }
    } else if cfg.mock_engine.is_none() {
        crate::engine::direct_target::DirectTarget::from_spec(&text, &spec)
            .map_err(|e| format!("model '{id}': {e}"))?;
        return Err(format!("missing Direct owner for alias '{id}'"));
    }
    Ok((
        format!(
            r#"{{"id":{},"path":{},"draft":{},"context":{ctx},"parallel":{slots}}}"#,
            jq(id),
            jq(field(v, "path")),
            jq(draft)
        ),
        deferred_draft_err,
    ))
}

/// Adds the model of a request to `cfg` as the next start would, with the `formats` chosen for it, and gives
/// the lines that keep both. The model is admitted once, in those formats: it may fit in no others.
// TODO(proof #1217): the formats of a request are kept with its model or refuse it, never dropped.
pub(super) fn register(
    cfg: &ServerConfig,
    base: &Path,
    v: &JsonValue,
    selection: Option<&mut direct::Selection>,
    formats: Option<&JsonValue>,
    roots: &[PathBuf],
    preflight: &dyn Fn() -> Result<(), String>,
) -> Result<String, String> {
    register_with_capacity(cfg, base, v, selection, formats, roots, preflight, &super::context::capacity_for)
}

pub(super) fn register_with_capacity(
    cfg: &ServerConfig,
    base: &Path,
    v: &JsonValue,
    mut selection: Option<&mut direct::Selection>,
    formats: Option<&JsonValue>,
    roots: &[PathBuf],
    preflight: &dyn Fn() -> Result<(), String>,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
) -> Result<String, String> {
    let mut next = cfg.clone();
    let Some(formats) = formats else {
        return add_with_preflight_cap(&mut next, base, v, selection, true, Some(preflight), cap_of);
    };
    let (model, _) = bind(&mut next, base, v, selection.as_deref_mut(), true, &Deferred::default())?;
    let selection = selection.ok_or("Formats are chosen for a Direct model only.")?;
    let id = label(field(v, "id"))?;
    let line = crate::nic::options::planned_apart(|| {
        crate::nic::options::set_several_models(super::serves_several_models(&next));
        let _scope = direct::scope_selection(selection);
        let choice = formats::asked(&next, id, formats, roots)?;
        let chosen = formats::with(&next, id, &choice)?;
        formats::check_judged(&chosen, id, &choice)?;
        let cap = cap_of(&chosen, id);
        let hbm = cap.clone().ok().flatten();
        let line = formats::record_chosen(&chosen, id, &choice, hbm)?;
        if chosen.mock_engine.is_none() {
            let dir = &chosen.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir;
            selection.admit_added_with_preflight(&chosen, id, dir, hbm, Some(preflight))?;
        }
        // (a wrong option or preflight refusal is told first: it needs no card)
        cap?;
        Ok::<_, String>(line)
    })?;
    Ok(std::iter::once(model).chain(line).collect::<Vec<_>>().join("\n"))
}

fn active(base: &Path) -> Result<String, String> {
    match fs::read_to_string(base.join("active")) {
        Ok(s) => Ok(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(e.to_string()),
    }
}

/// Only the server names an edit. A caller may repeat its request, even with the same settings.
fn remember(base: &Path, id: &str, lines: &str) -> Result<String, String> {
    use std::io::Read;
    let mut bytes = [0u8; 16];
    fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|e| format!("Cannot name the settings change: {e}"))?;
    let name = format!("{:032x}", u128::from_le_bytes(bytes));
    let text = format!(
        r#"{{"change":{},"id":{},"before":{},"after":{}}}"#,
        jq(&name), jq(id), jq(&active(base)?), jq(lines)
    );
    publish(base, "change", &text).map_err(|e| e.to_string())?;
    Ok(name)
}

/// The registry as it was before the change `name`, all of it at once. Refused when that is not the last change that
/// the server took, whoever made the later one and for whichever model.
// TODO(proof #1217): what goes back is the state before the named change, and only while its own result is in force.
fn earlier(base: &Path, id: &str, name: &str) -> Result<String, String> {
    let kept = fs::read_to_string(base.join("change")).ok().and_then(|t| json::parse_json(&t).ok());
    let text = |k: &str| kept.as_ref().and_then(|v| v.get(k)).and_then(JsonValue::as_str);
    match text("before") {
        Some(before) if text("change") == Some(name)
            && text("id") == Some(id)
            && !base.join("pending").try_exists().map_err(|e| e.to_string())?
            && !base.join("trial").try_exists().map_err(|e| e.to_string())?
            && text("after") == Some(&active(base)?) => Ok(before.into()),
        _ => Err("The settings were changed again in between, so the earlier ones are not put back.".into()),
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

/// Writes `name` beside the registry of a server that has one.
pub(super) fn keep(name: &str, text: &str) -> std::io::Result<()> {
    let _edit = EDIT.lock().unwrap_or_else(|e| e.into_inner());
    root().filter(|_| RESTORED.load(Ordering::Acquire)).map_or(Ok(()), |base| publish(&base, name, text))
}

fn rename(base: &Path, from: &str, to: &str) -> std::io::Result<()> {
    fs::rename(base.join(from), base.join(to))?;
    #[cfg(unix)]
    fs::File::open(base)?.sync_all()?;
    Ok(())
}

pub(super) fn restore(cfg: &mut ServerConfig) -> Result<(), String> {
    restore_with(cfg, None)
}

pub(super) fn restore_with(
    cfg: &mut ServerConfig,
    selection: Option<&mut direct::Selection>,
) -> Result<(), String> {
    let Some(base) = root() else { return Ok(()) };
    super::first_load::restore(&base);
    // Per-alias command options can target entries supplied by this registry. A name that nothing
    // registers must still fail before calibration or opening a device. Only the command line's
    // names count: the restore notes a saved record of a model that is no longer registered under
    // a name of its own. An accepted model that was skipped takes no other model down with it.
    // TODO(proof #1217): every alias the command line names is served or was skipped as
    // an accepted registration, no saved record alone fails a start, and a start refused here arms
    // no trial for `commit`.
    let mut named: Vec<String> = cfg.per_model.iter().map(|(id, _)| id.clone()).collect();
    for (id, _) in &crate::nic::options::configured().probes_by_model {
        if !named.iter().any(|n| n == id) {
            named.push(id.clone());
        }
    }
    let trial = restore_checked(cfg, &base, selection, &context::capacity_for, &|cfg, selection, skipped| {
        let was_skipped = |id: &str| skipped.iter().any(|entry| entry.id == id);
        for id in &named {
            if was_skipped(id) {
                eprintln!("[server] WARNING: the options of model '{id}' are not used: its registry entry was skipped");
            } else {
                require_model_alias(&cfg.models, id)?;
            }
        }
        // TODO(proof #1217): only aliases that survived restore can receive a patch,
        // and every selected tensor is checked before arming the trial or calibrating a model.
        if let Some(selection) = selection {
            selection.check_restored_targets(|qwen4| {
                skipped.iter().find(|entry| entry.could_use_nic(&base, qwen4)).map(|entry| entry.id.as_str())
            })?;
            if cfg.mock_engine.is_none() {
                crate::weight_patch::options().validate_restored_aliases(cfg, selection.ids(), was_skipped)?;
            }
        }
        Ok(())
    })?;
    TRIAL.store(trial, Ordering::Release);
    // (changes are judged against this for as long as the server runs)
    let mut base = cfg.clone();
    fusion::keep(&mut base);
    let _ = BASE.set(base);
    RESTORED.store(true, Ordering::Release);
    Ok(())
}

/// An accepted registration left out of this start.
struct SkippedRegistration {
    id: String,
    path: String,
}

impl SkippedRegistration {
    fn could_use_nic(&self, base: &Path, qwen4: bool) -> bool {
        // A saved registration names a checkpoint, without recording its family.
        // A vanished checkpoint is a possible former owner. If it still has known
        // metadata, that metadata must match the option's Direct family.
        let Ok(dir) = location(base, &self.path) else { return true };
        if dir.join("model_index.json").is_file() {
            return false;
        }
        let Ok(text) = ModelText::open(&dir) else { return true };
        let Ok(spec) = text.spec() else { return true };
        crate::engine::direct_target::DirectTarget::from_spec(&text, &spec)
            .is_ok_and(|owner| (owner.family == crate::model_spec::ModelFamily::Qwen4Moe) == qwen4)
    }
}

/// Applies the registry to `cfg`; `true` when it is a trial that [`commit`] must confirm.
// TODO(proof #1217): `pending` is tried once (it becomes `trial` before it is read),
// and only a new entry can fail a start: an accepted one that no longer loads is skipped.
#[cfg(test)]
pub(super) fn restore_from(cfg: &mut ServerConfig, base: &Path) -> Result<bool, String> {
    restore_from_with(cfg, base, None)
}

/// Applies the registry to `cfg`, binding any added text aliases into `selection` before
/// evaluating saved context and format entries.
// TODO(proof #1217): Phase 2 context/format entries always observe the Direct owner
// of every Phase 1 addition, and skipped/refused entries never leak into `cfg` or `selection`.
#[cfg(test)]
pub(super) fn restore_from_with(
    cfg: &mut ServerConfig,
    base: &Path,
    selection: Option<&mut direct::Selection>,
) -> Result<bool, String> {
    restore_from_with_capacity(cfg, base, selection, &context::capacity_for)
}

#[cfg(test)]
pub(super) fn restore_from_with_capacity(
    cfg: &mut ServerConfig,
    base: &Path,
    selection: Option<&mut direct::Selection>,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
) -> Result<bool, String> {
    restore_checked(cfg, base, selection, cap_of, &|_, _, _| Ok(()))
}

/// Restores with `options`, the checks of the command line's options against the restored aliases. A card
/// that could not be read (`cap_of`) refuses the start after them: a wrong option is told first.
// TODO(proof #1217): a refused trial leaves `cfg` and `selection` as they were.
fn restore_checked(
    cfg: &mut ServerConfig,
    base: &Path,
    mut selection: Option<&mut direct::Selection>,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
    options: &dyn Fn(&ServerConfig, Option<&direct::Selection>, &[SkippedRegistration]) -> Result<(), String>,
) -> Result<bool, String> {
    let before = (cfg.clone(), selection.as_deref().cloned());
    let restored = restore_lines(cfg, base, selection.as_deref_mut(), cap_of).and_then(|(trial, unread, skipped)| {
        options(cfg, selection.as_deref(), &skipped)?;
        unread.map_or(Ok(trial), Err)
    });
    if restored.is_err() {
        *cfg = before.0;
        if let (Some(selection), Some(was)) = (selection, before.1) {
            *selection = was;
        }
    }
    restored
}

/// Whether `why` refuses alias `id` only because its card could not be read (`cap`). That says nothing
/// about the registry entry: it stays, and the start fails with what the card said. A malformed card
/// list is a wrong option instead.
// TODO(proof #1217): no accepted entry is skipped because a card cannot be read.
fn card_unread(cfg: &ServerConfig, id: &str, why: &str, cap: &Result<Option<u64>, String>) -> bool {
    cap.as_ref().is_err_and(|card| why.contains(card.as_str())) && context::cards_well_formed(cfg, id)
}

/// Applies the registry: whether it is a trial, and why the card of a restored alias could not be read,
/// with which no start may go on, and the accepted registrations left out of the start.
fn restore_lines(
    cfg: &mut ServerConfig,
    base: &Path,
    mut selection: Option<&mut direct::Selection>,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
) -> Result<(bool, Option<String>, Vec<SkippedRegistration>), String> {
    let unread = std::cell::RefCell::new(None::<String>);
    let note_unread = |id: &str, cap: Result<Option<u64>, String>| {
        if let Err(why) = cap {
            unread.borrow_mut().get_or_insert_with(|| format!("Direct alias {id}: {why}"));
        }
    };
    let accepted = active(base)?;
    let trial = base.join("pending").exists();
    let lines = if trial {
        rename(base, "pending", "trial").map_err(|e| e.to_string())?;
        fs::read_to_string(base.join("trial")).map_err(|e| e.to_string())?
    } else {
        accepted.clone()
    };
    // (the context and the formats of a model are checked together, with the drafter it ends up with)
    let (loads, entries): (Vec<_>, Vec<_>) = lines.lines().partition(|l| load_entry(l).is_some());
    let old = |line: &str| !trial || accepted.lines().any(|l| l == line);
    // (of each kind the last line counts, with whether it is new)
    type Kept<T> = Option<(T, bool)>;
    let mut models = Vec::<(String, Kept<room::Room>, Kept<JsonValue>)>::new();
    for (line, (id, load)) in loads.iter().filter_map(|l| Some((l, load_entry(l)?))) {
        let i = models.iter().position(|(own, ..)| *own == id).unwrap_or_else(|| {
            models.push((id, None, None));
            models.len() - 1
        });
        match load {
            Load::Context(room) => models[i].1 = Some((room, !old(line))),
            Load::Formats(v) => models[i].2 = Some((v, !old(line))),
        }
    }
    // When a trial removes an accepted `context` or `formats` line (such as resetting saved
    // formats back to defaults), any refusal of that alias's resulting default load belongs to
    // the trial rather than a stale accepted entry.
    // TODO(proof #1217): a trial that removes an accepted format or context override
    // fails and rolls back to `active` if the resulting load is refused, never dropping the alias.
    let mut accepted_loads = std::collections::BTreeMap::<String, (bool, bool)>::new();
    if trial {
        for (id, load) in accepted.lines().filter_map(load_entry) {
            let slot = accepted_loads.entry(id).or_default();
            match load {
                Load::Context(_) => slot.0 = true,
                Load::Formats(_) => slot.1 = true,
            }
        }
        // A CLI alias has no registration line. If its last override disappeared,
        // check its defaults with the other loads once all owners have been bound.
        for model in &cfg.models {
            if accepted_loads.contains_key(&model.id) && !models.iter().any(|(id, ..)| id == &model.id) {
                models.push((model.id.clone(), None, None));
            }
        }
    }
    let removed_load_for = |id: &str, has_ctx: bool, has_fmt: bool| -> (bool, bool) {
        if !trial {
            return (false, false);
        }
        let Some(&(had_ctx, had_fmt)) = accepted_loads.get(id) else {
            return (false, false);
        };
        (had_ctx && !has_ctx, had_fmt && !has_fmt)
    };
    struct AddedEntry {
        id: String,
        is_new: bool,
        load_removed: bool,
        has_load: bool,
        load_is_new: bool,
        deferred_draft_err: Option<String>,
        prior_per_model: Option<ModelRunOptions>,
        prior_dfusion: Option<crate::dfusion::Options>,
    }
    let rollback_added = |cfg: &mut ServerConfig, sel: Option<&mut direct::Selection>, entry: &AddedEntry| {
        cfg.models.retain(|m| m.id != entry.id);
        match &entry.prior_per_model {
            Some(prior) => {
                if let Some((_, own)) = cfg.per_model.iter_mut().find(|(k, _)| k == &entry.id) {
                    *own = prior.clone();
                }
            }
            None => cfg.per_model.retain(|(k, _)| k != &entry.id),
        }
        if cfg
            .dfusion
            .as_ref()
            .and_then(|o| o.model.as_deref())
            == Some(entry.id.as_str())
        {
            cfg.dfusion = entry.prior_dfusion.clone();
        }
        if let Some(sel_mut) = sel {
            sel_mut.remove_alias(&entry.id);
        }
    };
    // Whether a refusal of `entry` is one of what this trial brings, not of a kept model.
    let of_trial = |cfg: &ServerConfig, entry: &AddedEntry| {
        let new_head = cfg.dfusion.as_ref().is_some_and(|o| o.origin == Origin::New) && fusion::selected(cfg, &entry.id);
        entry.is_new || entry.load_removed || new_head
    };
    let has_load = |id: &str| models.iter().any(|(own, ..)| own == id);
    let mut kept_dfusion = cfg.dfusion.clone();
    let mut added = Vec::<AddedEntry>::new();
    // Stage 1A: bind every candidate registry entry before running model-set-dependent
    // Direct admission so entry order cannot change single- vs multi-model policy.
    // TODO(proof #1217): registry Direct admission is independent of line order
    // across additions because all candidate owners bind before policy checks run.
    for line in entries {
        // a refused entry may have changed the configuration before it was refused
        let mut next = cfg.clone();
        let mut next_sel = selection.as_deref().cloned();
        let prior_dfusion = cfg.dfusion.clone();
        let (defer, entry_removed_load) = json::parse_json(line)
            .ok()
            .filter(|v| v.get("head").is_none())
            .map(|v| {
                let id = field(&v, "id");
                let saved = models.iter().find(|(own, ..)| own == id);
                let has_ctx = saved.is_some_and(|(_, ctx, _)| ctx.is_some());
                let has_fmt = saved.is_some_and(|(_, _, fmt)| fmt.is_some());
                let (rc, rf) = removed_load_for(id, has_ctx, has_fmt);
                (
                    Deferred {
                        context: has_ctx,
                        supersedes_draft: saved
                            .and_then(|(_, _, fmt)| fmt.as_ref())
                            .and_then(|(fmt, _)| formats::parse(fmt).ok())
                            .map(|c| c.drafter),
                    },
                    rc || rf,
                )
            })
            .unwrap_or_default();
        match apply_with_deferred(&mut next, base, line, next_sel.as_mut(), &defer) {
            Ok(added_info) => {
                if let Some(o) = next.dfusion.as_mut().filter(|_| line.starts_with(HEAD) && old(line)) {
                    o.origin = Origin::Kept;
                    kept_dfusion = Some(o.clone());
                }
                if let Some((id, deferred_draft_err)) = added_info {
                    let prior_per_model = cfg
                        .per_model
                        .iter()
                        .find(|(k, _)| k == &id)
                        .map(|(_, o)| o.clone());
                    let has_override = has_load(&id);
                    added.push(AddedEntry {
                        id,
                        is_new: !old(line),
                        load_removed: entry_removed_load,
                        has_load: has_override,
                        load_is_new: false,
                        deferred_draft_err,
                        prior_per_model,
                        prior_dfusion,
                    });
                }
                *cfg = next;
                if let (Some(sel), Some(updated)) = (selection.as_deref_mut(), next_sel) {
                    *sel = updated;
                }
            }
            Err(e) if old(line) && !entry_removed_load => {
                eprintln!("[server] WARNING: skipped a model registry entry: {e} ({line})");
            }
            Err(e) => return Err(format!("model registry: {e}")),
        }
    }
    // Stage 1B (include_loaded = false): admit additions without saved load overrides against
    // the complete candidate model set. Post-Phase-2 recheck (include_loaded = true): if Phase 2
    // removed an accepted entry and shrank the model set to <= 1, re-admit every surviving
    // added entry (including those with saved loads) so model-count-dependent policy stays
    // independent of record order.
    let admit_entries = |cfg: &mut ServerConfig,
                         selection: &mut Option<&mut direct::Selection>,
                         added: &mut Vec<AddedEntry>,
                         include_loaded: bool|
     -> Result<(), String> {
        let eligible = |e: &AddedEntry| include_loaded || !e.has_load;
        // (the mock engine plans as a card would)
        if selection.is_none() || !added.iter().any(eligible) {
            return Ok(());
        }
        loop {
            let mut removed = false;
            let mut i = 0;
            while i < added.len() {
                if !eligible(&added[i]) {
                    i += 1;
                    continue;
                }
                let id = added[i].id.clone();
                let Some(dir) = cfg.models.iter().find(|m| m.id == id).map(|m| m.dir.clone())
                else {
                    added.remove(i);
                    continue;
                };
                let cap = cap_of(cfg, &id);
                let verdict = selection
                    .as_deref()
                    .expect("checked Some")
                    .admit_added(cfg, &id, &dir, cap.clone().ok().flatten());
                if let Err(err) = verdict.or_else(|err| if card_unread(cfg, &id, &err, &cap) { Ok(()) } else { Err(err) }) {
                    if of_trial(cfg, &added[i]) || (include_loaded && added[i].load_is_new) {
                        return Err(format!("model registry: {err}"));
                    }
                    let entry = added.remove(i);
                    eprintln!(
                        "[server] WARNING: skipped a model registry entry: {err} ({})",
                        entry.id
                    );
                    rollback_added(cfg, selection.as_deref_mut(), &entry);
                    removed = true;
                    continue;
                }
                i += 1;
            }
            if !removed {
                break;
            }
        }
        for entry in added.iter().filter(|e| eligible(e)) {
            // (a wrong option is told first: it needs no card)
            note_unread(&entry.id, cap_of(cfg, &entry.id));
        }
        Ok(())
    };
    admit_entries(cfg, &mut selection, &mut added, false)?;
    let mut active_selection = selection.as_deref().map(direct::scope_selection);
    let mut phase2_removed = false;
    for (id, ctx, choice) in models {
        let (new_ctx, new_choice) = (ctx.is_some_and(|c| c.1), choice.as_ref().is_some_and(|c| c.1));
        let (ctx, choice) = (ctx.map(|c| c.0), choice.map(|c| c.0));
        let judged = with_load(cfg, &id, ctx, choice.as_ref()).and_then(|next| {
            let cap = cap_of(&next, &id);
            match context::check_with(&next, &id, cap.clone()) {
                Err(why) if !card_unread(&next, &id, &why, &cap) => Err(why),
                _ => {
                    note_unread(&id, cap);
                    Ok(next)
                }
            }
        });
        let e = match judged {
            Ok(next) => {
                *cfg = next;
                if let Some(entry) = added.iter_mut().find(|d| d.id == id) {
                    entry.load_is_new |= new_ctx || new_choice;
                }
                continue;
            }
            Err(e) => e,
        };
        // A newly chosen DFusion head in this trial must never discard a healthy accepted
        // saved context or format choice on its target alias.
        if cfg.dfusion.as_ref().is_some_and(|o| o.origin == Origin::New) && fusion::selected(cfg, &id) {
            let mut before_head = cfg.clone();
            before_head.dfusion = kept_dfusion.clone();
            if with_load_cap(&before_head, &id, ctx, choice.as_ref(), cap_of).is_ok() {
                return Err(format!("model registry: {e}"));
            }
        }
        let (rem_ctx, rem_fmt) = removed_load_for(&id, ctx.is_some(), choice.is_some());
        let trial_load = new_ctx || new_choice || rem_ctx || rem_fmt;
        // One of the two may go, when it is an accepted one. Beside a new one it goes only when it no longer
        // loads by itself: what the owner has just chosen is loaded as chosen or not at all.
        // Never keep `context_only` if the base/CLI drafter had a deferred validation error that only `formats` superseded,
        // or if the trial removed an accepted context override.
        let has_deferred_draft = added
            .iter()
            .any(|d| d.id == id && d.deferred_draft_err.is_some());
        let alone = |ctx, choice| with_load_cap(cfg, &id, ctx, choice, cap_of).ok();
        let context_only = || alone(ctx, None).filter(|_| !has_deferred_draft && !rem_ctx && choice.is_some() && !new_choice && (!new_ctx || formats::apply(cfg, &id, choice.as_ref().unwrap()).is_err()));
        let formats_only = || alone(None, choice.as_ref()).filter(|_| ctx.is_some() && choice.is_some() && !new_ctx && !rem_fmt && (!new_choice || room::with(cfg, &id, ctx.unwrap()).is_err()));
        let (kept, lost) = match context_only() {
            Some(next) => (Some(next), true),
            None => (formats_only(), false),
        };
        if kept.is_none() && trial_load {
            return Err(format!("model registry: {e}"));
        }
        eprintln!("[server] WARNING: skipped what the registry keeps for model {id}: {e}");
        // the model screen says that formats are not loaded
        let none = kept.is_none();
        if let Some(next) = kept {
            *cfg = next;
            if let Some(entry) = added.iter_mut().find(|d| d.id == id) {
                entry.load_is_new |= (lost && new_ctx) || (!lost && new_choice);
            }
        }
        if choice.is_some() && (lost || none) {
            formats::lost(cfg, &id, e);
        }
        // TODO(proof #1217): a deferred Phase 1 alias whose saved loads were all skipped
        // must pass deferred drafter/budget checks and fallback Direct admission, or fail a trial /
        // be removed transactionally with its Selection owner if accepted.
        if none {
            if let Some(pos) = added.iter().position(|d| d.id == id && d.has_load) {
                let mut fallback_err = added[pos].deferred_draft_err.clone();
                if fallback_err.is_none() {
                    if let Some(dir) = cfg.models.iter().find(|m| m.id == id).map(|m| m.dir.clone()) {
                        if cfg.mock_engine.is_none()
                            || ModelText::open(&dir)
                                .and_then(|t| t.spec())
                                .ok()
                                .is_none_or(|spec| !super::embed_settings_of(cfg, &id, &spec).is_ok_and(|(emb, _, _)| emb))
                        {
                            if let Err(err) = super::ctx_budget::CtxBudget::of(cfg, &id).per_slot() {
                                fallback_err = Some(err);
                            }
                        }
                        if fallback_err.is_none() {
                            if let Some(sel) = selection.as_deref() {
                                let cap = cap_of(cfg, &id);
                                match sel.admit_added(cfg, &id, &dir, cap.clone().ok().flatten()) {
                                    Err(err) if !card_unread(cfg, &id, &err, &cap) => fallback_err = Some(err),
                                    // (a wrong option is told first: it needs no card)
                                    _ => note_unread(&id, cap),
                                }
                            }
                        }
                    }
                }
                if let Some(err) = fallback_err {
                    if of_trial(cfg, &added[pos]) {
                        return Err(format!("model registry: {err}"));
                    }
                    let entry = added.remove(pos);
                    eprintln!(
                        "[server] WARNING: skipped a model registry entry: {err} ({})",
                        entry.id
                    );
                    drop(active_selection);
                    rollback_added(cfg, selection.as_deref_mut(), &entry);
                    active_selection = selection.as_deref().map(direct::scope_selection);
                    phase2_removed = true;
                }
            }
        }
    }
    drop(active_selection);
    if phase2_removed && !serves_several_models(cfg) {
        admit_entries(cfg, &mut selection, &mut added, true)?;
    }
    // TODO(proof #1217): only an accepted registration in this restore
    // can account for a missing option target. Its exact alias has no surviving model.
    let skipped = lines.lines().filter(|line| old(line)).filter_map(|line| {
        let v = json::parse_json(line).ok()?;
        let id = label(field(&v, "id")).ok()?;
        let path = field(&v, "path");
        (v.get("head").is_none() && Path::new(path).is_absolute() && !cfg.models.iter().any(|m| m.id == id))
            .then(|| SkippedRegistration { id: id.to_owned(), path: path.to_owned() })
    }).collect();
    Ok((trial, unread.take(), skipped))
}

/// `cfg` with the room and the formats that the registry keeps for model `id`.
fn with_load(
    cfg: &ServerConfig,
    id: &str,
    ctx: Option<room::Room>,
    choice: Option<&JsonValue>,
) -> Result<ServerConfig, String> {
    let next = match ctx {
        Some(ctx) => room::with(cfg, id, ctx)?.0,
        None => cfg.clone(),
    };
    match choice {
        Some(choice) => formats::apply(&next, id, choice),
        None => Ok(next),
    }
}

/// [`with_load`] after the checks of a start.
fn with_load_cap(
    cfg: &ServerConfig,
    id: &str,
    ctx: Option<room::Room>,
    choice: Option<&JsonValue>,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
) -> Result<ServerConfig, String> {
    let next = with_load(cfg, id, ctx, choice)?;
    // (the start itself says what it leaves out)
    context::check_with(&next, id, cap_of(&next, id))?;
    super::draft_tokens::check_model(&next, id)?;
    Ok(next)
}

/// What an entry changes of the load of a served model.
enum Load {
    /// (with the slots and the images that belong to it)
    Context(room::Room),
    Formats(JsonValue),
}

/// The model of an entry that changes only how a served model is loaded, and the change.
fn load_entry(line: &str) -> Option<(String, Load)> {
    let v = json::parse_json(line).ok()?;
    if v.get("path").is_some() || v.get("head").is_some() {
        return None;
    }
    let load = match v.get("formats") {
        Some(choice) => Load::Formats(choice.clone()),
        None => Load::Context(room::Room::of_record(&v)?),
    };
    Some((field(&v, "id").to_string(), load))
}

fn apply_with(
    cfg: &mut ServerConfig,
    base: &Path,
    line: &str,
    selection: Option<&mut direct::Selection>,
) -> Result<Option<String>, String> {
    apply_with_deferred(cfg, base, line, selection, &Deferred::default())
        .map(|opt| opt.map(|(id, _)| id))
}

fn apply_with_deferred(
    cfg: &mut ServerConfig,
    base: &Path,
    line: &str,
    selection: Option<&mut direct::Selection>,
    defer: &Deferred,
) -> Result<Option<(String, Option<String>)>, String> {
    let v = json::parse_json(line).map_err(|_| "Invalid server registry")?;
    if v.get("head").is_none() {
        let id = field(&v, "id").to_string();
        let (_, deferred_draft_err) = bind(cfg, base, &v, selection, false, defer)?;
        return Ok(Some((id, deferred_draft_err)));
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
    (o.origin, o.off) = (Origin::New, None);
    Ok(None)
}

/// Ends the start of a trial that changed a model of `refused`, so that the next start has the accepted settings
/// back. A model that is refused without a change is only left out.
pub(super) fn check_refusals(refused: &Refusals) -> Result<(), String> {
    if refused.is_empty() || !TRIAL.load(Ordering::Acquire) {
        return Ok(());
    }
    let dir = root().ok_or("Missing registry")?;
    let trial = fs::read_to_string(dir.join("trial")).map_err(|e| e.to_string())?;
    check_changes(&active(&dir)?, &trial, refused)
}

/// Whether `trial` has the entries of `accepted` for every model of `refused`.
// TODO(proof #1217): no trial that adds, removes or reorders an entry of a refused model is confirmed.
pub(super) fn check_changes(accepted: &str, trial: &str, refused: &Refusals) -> Result<(), String> {
    for (id, why) in refused {
        // (of each kind the last entry counts, so their order does too; an entry may spell the name in its own case)
        let of = |lines: &str| -> Vec<String> {
            let own = |line: &&str| json::parse_json(line).is_ok_and(|v| field(&v, "id").eq_ignore_ascii_case(id));
            lines.lines().filter(own).map(str::to_string).collect()
        };
        if of(accepted) != of(trial) {
            return Err(format!("model registry: {why}"));
        }
    }
    Ok(())
}

pub(super) fn commit() -> Result<(), String> {
    if TRIAL.swap(false, Ordering::AcqRel) {
        let dir = root().ok_or("Missing registry")?;
        rename(&dir, "trial", "active").map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The saved DFusion files of a model, held against the formats it is set to.
pub(super) struct Heads {
    dir: PathBuf,
    rows: Vec<Head>,
    /// What a new file is made for; the reason where these formats take none.
    fit: Result<Fit, String>,
}

struct Head {
    name: String,
    file: Saved,
    current: bool,
    /// Why it does not fit the formats asked about.
    misfit: Option<String>,
    /// The served model and its formats that it does fit, where they are not those asked about.
    other: Option<(String, formats::Choice)>,
}

impl Heads {
    pub(super) fn json(&self) -> String {
        let set = self.fit.as_ref().ok().and_then(Fit::needs);
        let rows = self.rows.iter().map(|h| {
            let needs = h.file.needs();
            let words = |of: Option<&Needs>, beside| jq(&of.map_or(String::new(), |n| n.beside(beside)));
            format!(
                r#"{{"name":{},"current":{},"steps":{},"active":{},"readonly":{},"fits":{},"needs":{},"have":{},"why":{},"entry":{},"formats":{}}}"#,
                jq(&h.name), h.current, h.file.steps(), h.file.active(), h.file.readonly(), h.misfit.is_none(),
                words(needs, set), words(set, needs), h.misfit.as_deref().map_or("null".into(), jq), h.other.as_ref().map_or("null".into(), |(entry, _)| jq(entry)),
                h.other.as_ref().map_or("null".into(), |(_, c)| formats::json_of(c))
            )
        });
        format!(r#"{{"heads":[{}]}}"#, rows.collect::<Vec<_>>().join(","))
    }
}

/// The saved files of model `id`, for the formats `asked` or those it is set to.
pub(super) fn heads(state: &AppState, id: &str, asked: Option<&formats::Choice>, roots: &[PathBuf]) -> Result<Heads, String> {
    let idx = state.model_named(id).ok_or("Unknown model")?;
    let m = &state.models[idx];
    let id = m.id.as_str();
    let attached = fusion::selected(&state.cfg, id);
    if direct::family_of(id).is_some() {
        return heads_of(served(state), id, asked, roots, attached, None);
    }
    let mut cfg = state.cfg.clone();
    if let Some(o) = &mut cfg.dfusion {
        (o.model, o.off) = (Some(id.to_string()), None);
    }
    let (mut target, _) = engine_config_of(&cfg, id, &m.dir, m.max_ctx);
    if let Some(direct::Comparison::Aliases(routes)) = &state.comparison {
        if let Some(r) = routes.get(id) {
            r.configure(&mut target);
        }
    }
    heads_of(&cfg, id, None, roots, attached, Some(&target))
}

/// [`heads`] with the options of `cfg`. A file of other formats is listed with the formats it needs, when this
/// server can load them. One of another model is left out, except the one that is `attached`. `fixed`: the
/// load of a model whose formats the screen cannot change.
// TODO(proof #1217): a listed file fits either the formats asked about or the ones listed with it, or
// it is the attached one and says why it does not.
pub(super) fn heads_of(
    cfg: &ServerConfig, id: &str, asked: Option<&formats::Choice>, roots: &[PathBuf], attached: bool,
    fixed: Option<&crate::engine::EngineConfig>,
) -> Result<Heads, String> {
    let mut cfg = cfg.clone();
    let options = cfg.dfusion.as_mut().ok_or("No DFusion storage configured")?;
    (options.model, options.off) = (Some(id.to_string()), None);
    let options = options.clone();
    let dir = options.file.parent().ok_or("No checkpoint folder")?.to_owned();
    let fit_of = |id: &str, choice: Option<&formats::Choice>| -> Result<Fit, String> {
        if let Some(target) = fixed {
            return Runtime::fit(options.clone(), target);
        }
        let mut set = choice.map_or_else(|| Ok(cfg.clone()), |c| formats::with(&cfg, id, c))?;
        // (a seed is planned for the model that the file is attached to)
        set.dfusion = Some(Options { model: Some(id.into()), ..options.clone() });
        let (engine, cards) = direct::load_as_run(&set, id).ok_or("Unknown model")??;
        fusion::fit(options.clone(), &engine, cards)
    };
    let fit = fit_of(id, asked);
    let mut paths = fs::read_dir(&dir)
        .map_err(|e| e.to_string())?
        .flatten()
        .map(|e| e.path())
        .filter(|p| matches!(p.extension().and_then(|s| s.to_str()), Some("dfusion" | "dfusion-head")))
        .collect::<Vec<_>>();
    paths.sort();
    // (many files need the same formats)
    let mut others = Vec::<(Needs, Option<((String, formats::Choice), Fit)>)>::new();
    let mut rows = Vec::new();
    for path in paths {
        let Some(name) = path.file_name().and_then(|s| s.to_str()).filter(|n| label(n).is_ok()) else { continue };
        let Ok(Some(file)) = Saved::read(&path, &options) else { continue };
        let current = attached && path == options.file;
        let misfit = fit.as_ref().map_or_else(|e| Some(e.clone()), |f| f.check(&file).err());
        let mut other = None;
        if misfit.is_some() {
            other = file.needs().filter(|_| fixed.is_none()).and_then(|needs| {
            let i = others.iter().position(|(n, _)| n == needs).unwrap_or_else(|| {
                let choice = formats::matching(&cfg, id, asked, needs, roots);
                others.push((needs.clone(), choice.and_then(|c| fit_of(&c.0, Some(&c.1)).ok().map(|f| (c, f)))));
                others.len() - 1
            });
            others[i].1.as_ref().filter(|(_, fit)| fit.check(&file).is_ok()).map(|(choice, _)| choice.clone())
            });
            if other.is_none() && !current {
                continue;
            }
        }
        rows.push(Head { name: name.into(), file, current, misfit, other });
    }
    match &fit {
        Err(e) if rows.is_empty() => Err(e.clone()),
        _ => Ok(Heads { dir, rows, fit }),
    }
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
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let preflight: &dyn Fn() -> Result<(), String> =
        &crate::engine::qwen4::direct::worker::preflight_lanes;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let preflight: &dyn Fn() -> Result<(), String> = &|| Ok(());
    handle_in(state, req, local, stream, action, v, &base, preflight);
}

pub(super) fn handle_in(
    state: &AppState,
    req: &HttpRequest,
    local: bool,
    stream: &mut Conn,
    action: &str,
    v: &JsonValue,
    base: &Path,
    preflight: &dyn Fn() -> Result<(), String>,
) {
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
    let roots: Vec<PathBuf> = fs::read_to_string(base.join("roots")).unwrap_or_default().lines().filter(|l| l.starts_with('/')).map(PathBuf::from).collect();
    let choice = v.get("formats").filter(|f| !matches!(f, JsonValue::Null));
    if matches!(action, "context_limits" | "load_options") {
        // (the checks note which features a model can take, as its load does)
        if !settled() {
            return write_error(stream, 409, "invalid_request_error", "Wait for the model to load.");
        }
        let id = field(v, "id");
        let described = || {
            // (sizes and formats are checked with the slots and the images on the screen)
            let mut seen = room::on_screen(served, id, v)?;
            let parts = (action == "load_options").then(|| formats::describe(&seen, id, v, &roots)).transpose()?;
            if let Some(choice) = choice {
                let choice = formats::asked(&seen, id, choice, &roots)?;
                formats::refuse_unbuilt(&seen, id, &choice)?;
                seen = formats::with(&seen, id, &choice)?;
            }
            let Some(parts) = parts else { return context::describe(state, &seen, id) };
            let room = room::describe(state, &seen, id, v.get("context").and_then(JsonValue::as_u64))?;
            Ok(format!("{},{room}}}", parts.strip_suffix('}').ok_or("The choices could not be described.")?))
        };
        return match described() {
            Ok(data) => write_json(stream, 200, &data),
            Err(msg) => write_error(stream, 400, "invalid_request_error", &msg),
        };
    }
    let (mut refused, mut notice) = (400, None);
    let mut change = None;
    let _edit = EDIT.lock().unwrap_or_else(|e| e.into_inner());
    let result = (|| -> Result<Option<String>, String> {
        let id = label(field(v, "id"))?;
        let asked = |id: &str| choice.map(|c| formats::asked(served, id, c, &roots)).transpose();
        if action == "heads" {
            return Ok(Some(heads(state, id, asked(id)?.as_ref(), &roots)?.json()));
        }
        // TODO(proof #1217): refuse edits during active work, then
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
        let mut lines = active(base)?;
        let record = if action == "register" {
            if lines.lines().count() >= 64 {
                return Err("Registry is full.".into());
            }
            let mut sel = match &state.comparison {
                Some(direct::Comparison::Aliases(_)) => direct::selection_snapshot(),
                _ => None,
            };
            register(served, base, v, sel.as_mut(), choice, &roots, preflight)?
        } else if matches!(action, "set_context" | "set_formats") {
            String::new()
        } else if action == "undo" {
            let name = super::load_origin::client_tag(v.get("change").and_then(JsonValue::as_str))
                .ok_or("Name the change to take back.")?;
            lines = earlier(base, id, name)?;
            String::new()
        } else {
            let saved = heads(state, id, asked(id)?.as_ref(), &roots)?;
            let mut name = label(field(v, "head"))?.to_string();
            if v.get("create").and_then(JsonValue::as_bool) == Some(true) {
                // (the name says what the file needs, so files of several formats lie side by side)
                let stem = name.strip_suffix(".dfusion").ok_or("Use a new checkpoint name ending in .dfusion.")?;
                name = saved.fit?.file_name(stem);
                if saved.dir.join(label(&name)?).try_exists().map_err(|e| e.to_string())? {
                    return Err(format!("There is already a draft named {name}. Use a new name."));
                }
            } else {
                let head = saved.rows.into_iter().find(|h| h.name == name).ok_or("Choose a compatible checkpoint.")?;
                if let Some(why) = head.misfit {
                    return Err(format!("{why}. Choose its formats together with it."));
                }
            }
            lines = lines
                .lines()
                .filter(|l| !l.starts_with(HEAD))
                .map(|l| format!("{l}\n"))
                .collect();
            format!(r#"{{"head":{},"id":{}}}"#, jq(&name), jq(id))
        };
        if !record.is_empty() {
            lines = format!("{lines}{record}\n");
        }
        // a head, a context and the formats change together in one restart
        let sized = action == "set_context" || (action != "undo" && room::changes(v));
        if action == "set_formats" && choice.is_none() {
            return Err("Choose the formats to load.".into());
        }
        if !matches!(action, "register" | "undo") && (sized || choice.is_some()) {
            let id = &state.models[state.model_named(id).ok_or("Unknown model")?].id;
            let mut next = served.clone();
            if !record.is_empty() {
                apply_with(&mut next, base, &record, None)?;
            }
            let mut kept = Vec::new();
            if sized {
                let (sized, room) = room::with(&next, id, room::asked(&next, id, v)?)?;
                next = sized;
                kept.push(room.record(id));
            }
            if let Some(choice) = choice {
                let (line, chosen) = formats::record(&next, id, &formats::asked(&next, id, choice, &roots)?)?;
                next = chosen;
                kept.extend(line);
            }
            // (what the next start does with a file kept from other formats is checked and said now)
            fusion::leave_out_misfit(&mut next)?;
            context::check_draft_k(&next)?;
            notice = context::check(&next, id)?;
            if let Some(why) = fusion::off(&next, id) {
                notice = Some(notice.take().into_iter().chain([format!("DFusion stays off. {why}.")]).collect::<Vec<_>>().join(" "));
            }
            // TODO(proof #1217): an edit replaces only this model's lines of the kinds it brings, and
            // formats that no longer load: the new context was not checked with them.
            let replaced = |l: &str| load_entry(l).is_some_and(|(own, load)| own == *id && match load {
                Load::Context(_) => sized,
                Load::Formats(_) => choice.is_some() || formats::are_lost(served, id),
            });
            lines = lines.lines().filter(|l| !replaced(l)).map(str::to_string).chain(kept).map(|l| l + "\n").collect();
        }
        use super::first_load::{by_person, Pick, CHOSEN};
        let chosen = Pick::asked(id, v, by_person(&req.headers, v))?.line();
        // (held until the trial is written, so no request starts in between)
        let _slot = idle().inspect_err(|_| refused = 409)?;
        publish(base, CHOSEN, &chosen).map_err(|e| e.to_string())?;
        if action == "undo" {
            // TODO(proof #1217): consume the record under EDIT before publishing even a byte-identical restore.
            publish(base, "change", "").map_err(|e| e.to_string())?;
        } else {
            change = Some(remember(base, id, &lines)?);
        }
        publish(base, "pending", &lines).map_err(|e| e.to_string())?;
        Ok(None)
    })();
    match result {
        Err(msg) => write_error(stream, refused, "invalid_request_error", &msg),
        Ok(Some(data)) => write_json(stream, 200, &data),
        Ok(None) => {
            write_json(stream, 200, &format!(r#"{{"restarting":true,"change":{},"notice":{}}}"#, change.as_deref().map_or("null".into(), jq), notice.as_deref().map_or("null".into(), jq)));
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
