"""Build the optional resident bench against a committed engine, in a private export."""
import fcntl
import hashlib
import json
import sys
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "gaudium/src/engine/rapid"
CARDS = Path("gaudium/src/engine/nemochonk/cards")
STAGE = CARDS / "direct_stage"
MODULE = "crate::engine::nemochonk::cards::direct_stage::rapid"
# The owner of each operation still does all its own preparation and binding.
# The bench sees a DAG only after dataflow and storage-reuse edges are complete.
HOOKS = (
    (STAGE / "session.rs", "let text = Object::elf(raw, \".text\")\n            .map_err(|e| format!(\"extract .text from {}: {e}\", p.file))?;\n        let auth = p\n            .spec",
     """let candidate = super::rapid::pinned_kernel(p);
        let (raw, handle, spec) = match &candidate {
            Some(c) => (c.elf.as_ref(), c.handle, KernelSpec { text_sha384: c.pin, ..p.spec }),
            None => (raw.as_slice(), handle, p.spec),
        };
        let text = Object::elf(raw, ".text")
            .map_err(|e| format!("extract .text from {}: {e}", p.file))?;
        let auth = spec"""),
    (CARDS / "prefill_cache/compile.rs", "order.issue(binder.with_tiled_reuse(nodes, reuse)?, orders).map_err(Into::into)",
     f"Ok({MODULE}::issue(order.issue(binder.with_tiled_reuse(nodes, reuse)?, orders)?)?)"),
    (CARDS / "decode_stage_join/compile.rs", "let nodes = order.issue(nodes)?;",
     f"let nodes = {MODULE}::issue(order.issue(nodes)?)?;"),
    (CARDS / "decode_cache/wide_moe.rs", "if sched.is_v2() { Ok(wired) } else { order.issue(wired).map_err(Into::into) }",
     f"let nodes = if sched.is_v2() {{ wired }} else {{ order.issue(wired)? }};\n                Ok({MODULE}::issue(nodes)?)"),
    # A site schedule orders the chain first. Rapid then works on the program serving would issue.
    (STAGE / "prefill_chain.rs", """            match priority {
                Some(policy) => Ok(policy.issue(nodes)?),
                None => Ok(nodes),
            }""", f"""            let nodes = match priority {{
                Some(policy) => policy.issue(nodes)?,
                None => nodes,
            }};
            Ok({MODULE}::issue(nodes)?)"""),
    (STAGE / "session.rs", "let text = Object::elf(raw, \".text\")\n            .map_err(|e| format!(\"extract .text from {}: {e}\", def.file))?;",
     """let candidate = super::rapid::bound_kernel(def.file);
        let (raw, handle) = match &candidate {
            Some(c) => (c.elf.as_ref(), c.handle),
            None => (raw.as_slice(), handle),
        };
        let text = Object::elf(raw, ".text")
            .map_err(|e| format!("extract .text from {}: {e}", def.file))?;"""),
    (STAGE / "session.rs", "            text_sha384: def.pin,\n            operands: def.operands,",
     "            text_sha384: candidate.as_ref().map_or(def.pin, |c| c.pin),\n            operands: def.operands,"),
)
# These edits exist only in the private runner. The normal workers already
# own device selection, transfers, failure propagation and full teardown.
WORKER = Path("gaudium/src/engine/multi_card/worker")
LIVE = STAGE / "live_worker.rs"
# The engine's scheduler, which the runner uses too.
SCHEDULER = Path("gaudium/src/engine/direct_schedule/priority.rs")
# The command and the reply number of a Rapid operation on the worker socket.
TAGS = (60, 160)
HOOKS += (
    (LIVE, "    let all_pcis_csv = r_str(&mut sock)?;",
     """    let all_pcis_csv = r_str(&mut sock)?;
    let rapid_root = PathBuf::from(r_str(&mut sock)?);
    let rapid_reserve = r_u64(&mut sock)?;"""),
    (LIVE, "                    w_str(&mut sock, &all_pcis_csv)?;",
     """                    w_str(&mut sock, &all_pcis_csv)?;
                    w_str(&mut sock, &rapid_root)?;
                    w_u64(&mut sock, rapid_reserve)?;"""),
    # No worker of this binary starts without the bundle and reserve of the Rapid coordinator.
    (LIVE, "    let _ = prefill_buckets_from_env()?;\n    mask_tail_from_env()?;",
     """    let (rapid_root, rapid_reserve) = super::rapid::handed()?;
    let _ = prefill_buckets_from_env()?;
    mask_tail_from_env()?;"""),
    (LIVE, "let include_mtp = open.has_drafter || (open.world_size > 1 && spec.mtp.is_some());",
     "let include_mtp = false; // This private binary runs the K=0 trunk on every rank."),
    (LIVE, """        let arena = StageArenaPlan::plan_with_formats(
            &spec,
            &placement,
            &arena_budget(stage, vision_weights(&spec, open.has_vision, open.vision_max_patches)?)?,
            state_opts,
            open.tile_rows,
            gdp_state_slots,
            gdp_max_draft_rows,
            &formats,
        )?;""",
     """        let _ = (gdp_state_slots, gdp_max_draft_rows);
        let (arena, _) = super::rapid::stage_arena(
            &spec, &placement, &arena_budget(stage, vision_weights(&spec, open.has_vision, open.vision_max_patches)?)?, state_opts,
            (rapid_reserve != u64::MAX).then_some(rapid_reserve), &formats,
        )?;
        super::rapid::check_worker(&open, &arena)?;"""),
    (LIVE, "        Ok((backend, shared))",
     """        super::rapid::install(rapid_root, report.uploaded_bytes, open.world_size);
        Ok((backend, shared))"""),
    (WORKER / "mod.rs", "pub enum WorkerCmd {", "pub enum WorkerCmd {\n    Rapid(String),"),
    (WORKER / "mod.rs", "pub enum WorkerReply {", "pub enum WorkerReply {\n    Rapid(String, Vec<f32>),"),
    (WORKER / "wire_cmd.rs", "        WorkerCmd::Close => {", f"""        WorkerCmd::Rapid(cmd) => {{ put_u8(w, {TAGS[0]})?; put_str(w, cmd)?; }}
        WorkerCmd::Close => {{"""),
    (WORKER / "wire_cmd.rs", "        TAG_CLOSE => Ok(WorkerCmd::Close),",
     f"        {TAGS[0]} => Ok(WorkerCmd::Rapid(get_str(r)?)),\n        TAG_CLOSE => Ok(WorkerCmd::Close),"),
    (WORKER / "wire_cmd.rs", "        WorkerReply::Ack => put_u8(w, RTAG_ACK)?,",
     f"""        WorkerReply::Rapid(msg, scores) => {{ put_u8(w, {TAGS[1]})?; put_str(w, msg)?; put_f32_slice(w, scores)?; }}
        WorkerReply::Ack => put_u8(w, RTAG_ACK)?,"""),
    (WORKER / "wire_cmd.rs", "        RTAG_ACK => Ok(WorkerReply::Ack),",
     f"        {TAGS[1]} => Ok(WorkerReply::Rapid(get_str(r)?, get_f32_vec(r)?)),\n        RTAG_ACK => Ok(WorkerReply::Ack),"),
    (WORKER / "serve.rs", "pub trait CardStageBackend {", """pub trait CardStageBackend {
    fn rapid(&mut self, _: &str) -> Result<(String, Vec<f32>), String> { Err("not a Rapid worker".into()) }"""),
    (STAGE / "backend.rs", "impl CardStageBackend for DirectStageBackend {",
     """impl CardStageBackend for DirectStageBackend {
    fn rapid(&mut self, operation: &str) -> Result<(String, Vec<f32>), String> {
        super::rapid::worker(self, operation)
    }"""),
    (WORKER / "serve.rs", "                | WorkerCmd::SetDecodeCache { .. }",
     "                | WorkerCmd::Rapid(_)\n                | WorkerCmd::SetDecodeCache { .. }"),
    (WORKER / "serve.rs", "        WorkerCmd::SetDecodeCache { enabled } => {",
     """        WorkerCmd::Rapid(cmd) => {
            async_b.flush_all_tx(transport, sock)?;
            let (msg, scores) = backend.rapid(&cmd)?;
            return Ok((WorkerReply::Rapid(msg, scores), None));
        }
        WorkerCmd::SetDecodeCache { enabled } => {"""),
    # A timed step names its token as serving does. The full scores follow on request, outside the timer.
    (STAGE / "heads.rs", "        let h_bf16 = self.download_bf16(s_hfinal)?;\n",
     """        let h_bf16 = self.download_bf16(s_hfinal)?;
        super::rapid::scored([s_hfinal, s_logits], rows, vocab_size, unemb_logits_in_fp32, head_layout);
"""),
    (STAGE / "heads.rs", "return Ok((direct_f32_rows::tokens(of, &best_bytes)?, Vec::new(), h_bf16));",
     "return Ok((super::rapid::picked(direct_f32_rows::tokens(of, &best_bytes), rows), Vec::new(), h_bf16));"),
)
# The options the engine resolved but does not keep on its backend, and its own rule for the tile width.
HOOKS += (
    (STAGE / "backend/open.rs", "        let stage_order = default_order.decode(schedule.decode(stage_order));",
     f"""        let stage_order = default_order.decode(schedule.decode(stage_order));
        // (a named preset, or the one the engine chose for this load by itself)
        {MODULE}::opened("schedule", if schedule != Schedule::Default {{ &schedule }} else {{ &default_order }});"""),
    (STAGE / "backend/open.rs", "        if prewarm_enabled {\n",
     f"""        {MODULE}::opened("prewarm", &u8::from(prewarm_enabled));
        if prewarm_enabled {{\n"""),
    (CARDS.parent / "runtime/scheduler.rs", "    fn rows_per_tile(&self, length: usize, reused: usize) -> u32 {",
     "    pub(crate) fn rows_per_tile(&self, length: usize, reused: usize) -> u32 {"),
)
APPEND = {STAGE / "mod.rs": "\npub mod rapid;\n"}
MAIN = """fn main() {
    if let Err(e) = gaudium::engine::nemochonk::cards::direct_stage::rapid::run() {
        eprintln!("Rapid stopped: {e}");
        std::process::exit(1);
    }
}
"""


def git(tree, *args):
    return subprocess.check_output(["git", "-C", str(tree), *args], stderr=subprocess.PIPE)


def revision(tree, ref):
    try:
        return git(tree, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot find engine revision {ref!r} in {tree}. Use --engine COMMIT") from exc


# TODO(rusty-bends-overhaul): a Rapid frame never shares its number with a frame of the engine.
def check_tags(source):
    used = {int(n) for n in re.findall(r"const R?TAG_[A-Z0-9_]+: u8 = (\d+);", source)}
    if not used:
        raise ValueError("cannot read the worker message numbers of this engine. Update the adapter")
    taken = sorted(used.intersection(TAGS))
    if taken:
        raise ValueError(f"the engine now uses worker message number {taken[0]}. Choose a free one in TAGS")


def check_scheduler(tree, rev):
    try:
        git(tree, "cat-file", "-e", f"{rev}:{SCHEDULER}")
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"{rev[:12]} is older than this runner: it has no {SCHEDULER}. "
                         "Select a newer engine with --engine COMMIT, or use the runner of that commit") from exc


def edits(tree, rev):
    check_scheduler(tree, rev)
    check_tags("".join(git(tree, "show", f"{rev}:{WORKER / name}").decode() for name in ("wire_io.rs", "wire_cmd.rs")))
    files = {}
    for path, before, after in HOOKS:
        if path not in files:
            try:
                files[path] = git(tree, "show", f"{rev}:{path}").decode()
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"{rev[:12]} has no {path}. Select the NemoChonk Direct V2 engine with --engine COMMIT") from exc
        found = files[path].count(before)
        if found != 1:
            raise ValueError(f"{rev[:12]} is incompatible at {path} ({before.splitlines()[0]!r}, {found} matches). Update the adapter before booking a card")
        files[path] = files[path].replace(before, after)
    serve = WORKER / "serve.rs"
    guard = "Self::EncodeImages { .. } | Self::SetDecodeCache { .. } | Self::Close => true,"
    if files[serve].count(guard) != 2:
        raise ValueError("incompatible interleaving rules. Check both worker scheduling guards")
    files[serve] = files[serve].replace(guard, "Self::Rapid(_) | " + guard)
    for path, suffix in APPEND.items():
        files[path] = git(tree, "show", f"{rev}:{path}").decode() + suffix
    # Name the engine's own constants. Shape-dependent contracts are learned
    # from the control bind and applied again at each replacement launch.
    for relative in ("recurrent/mod.rs", "sparse/kernels.rs"):
        path = CARDS.parent / relative
        src = git(tree, "show", f"{rev}:{path}").decode()
        names = re.findall(r"\bconst ([A-Z0-9_]+): Kernel = Kernel \{", src)
        if not names:
            raise ValueError(f"no pinned kernels in {path}")
        files[path] = src + '\npub(crate) fn rapid_pins() -> Vec<(&\'static str, [u8; 48])> {\n    [' + ", ".join(names) + '].into_iter().map(|k| (k.file, k.pin)).collect()\n}\n'
    path = CARDS.parent / "sparse/mod.rs"
    files[path] = git(tree, "show", f"{rev}:{path}").decode() + "\npub(crate) use kernels::rapid_pins;\n"
    return files


def export(tree, rev, target):
    changed = edits(tree, rev)
    with subprocess.Popen(["git", "-C", str(tree), "archive", rev], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", str(target)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise ValueError("engine export failed")
    for path, text in changed.items():
        (target / path).write_text(text)
    shutil.copytree(RUST, target / STAGE / "rapid", dirs_exist_ok=True)
    binary = target / "gaudium/src/bin/rapid-stage.rs"
    binary.parent.mkdir(exist_ok=True)
    binary.write_text(MAIN)


def check(tree, rev):
    """Type-check the engine of one revision with the runner added. Nothing is kept."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        export(tree, rev, target)
        done = subprocess.run(["cargo", "check", "--locked", "-p", "gaudium", "--bin", "rapid-stage"], cwd=target / "gaudium")
        if done.returncode:
            raise ValueError(f"{rev[:12]} does not compile with the runner added. Fit the adapter and the runner to this engine")


def build(tree, rev, dest):
    """Cargo checks the exported engine and dependency identities on cache misses."""
    dest = Path(dest).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    with (dest/".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build(tree, rev, dest)


def _build(tree, rev, dest):
    compiler = subprocess.check_output(["rustc", "-vV"])
    inputs = [Path(__file__), *sorted(RUST.glob("*.rs"))]
    digest = hashlib.sha256(rev.encode() + compiler)
    for path in inputs:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_TARGET"):
        digest.update(f"{key}={os.environ.get(key, '')}\n".encode())
    cache = dest / digest.hexdigest()
    result = cache / "rapid-stage"
    if result.is_file() and (cache / "sha256").is_file() and (cache / "sha256").read_text().strip() == hashlib.sha256(result.read_bytes()).hexdigest():
        return result
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        target = Path(tmp)
        export(tree, rev, target)
        # Use Cargo's reported executable, including when a site supplies a shared target directory.
        cmd = ["cargo", "build", "--locked", "--release", "-p", "gaudium", "--bin", "rapid-stage", "--message-format=json"]
        built = None
        with subprocess.Popen(cmd, cwd=target / "gaudium", stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                item = json.loads(line)
                if item.get("reason") == "compiler-message":
                    message = item["message"]
                    detail = message.get("rendered", "")
                    if message["level"] == "error" or "direct_stage/rapid/" in detail:
                        print(detail, file=sys.stderr)
                if item.get("target", {}).get("name") == "rapid-stage" and item.get("executable"):
                    built = Path(item["executable"])
        if proc.returncode or not built:
            raise ValueError("engine build failed. No card requested")
        cache.mkdir(exist_ok=True)
        saved = target / "rapid-stage"
        shutil.copy2(built, saved)
        (target / "sha256").write_text(hashlib.sha256(saved.read_bytes()).hexdigest())
        saved.replace(result)
        (target / "sha256").replace(cache / "sha256")
        return result
