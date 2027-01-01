//! Direct routes of several aliases, from the command line and from the model registry. The
//! servers here run the mock engine or stop before a load, so none of them opens a card.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

#[path = "support/bin_path.rs"]
mod bin_path;

use gaudium::json::{parse_json, JsonValue};
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[path = "support/server_addr.rs"]
mod server_addr;

const QWEN3: &str = r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],
    "hidden_size":4096,"intermediate_size":12288,"vocab_size":151936,"num_hidden_layers":36,
    "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
    "max_position_embeddings":40960,"eos_token_id":258}"#;

/// The geometry of Qwen4-35B-A3B, text only.
fn qwen4() -> String {
    let layers = [r#""linear_attention","linear_attention","linear_attention","full_attention""#; 10].join(",");
    format!(r#"{{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{{
        "model_type":"qwen4_moe_text","layer_types":[{layers}],"num_hidden_layers":40,"full_attention_interval":4,
        "hidden_size":2048,"vocab_size":248320,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        "hc_count":4,"hc_lowrank":256,"heads_per_ngram":8,"ngram_size":3,"ngram_vocab_size_base":10000000,
        "make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,"ple_conv_kernel_size":4,"ple_embed_dim":2048,
        "ple_layer_ids":[2],"indexer_budget":2048,"indexer_compress_ratio":4,"indexer_head_dim":128,"indexer_kv_heads":1,
        "indexer_n_heads":4,"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,
        "linear_num_value_heads":32,"linear_value_head_dim":128,"moe_intermediate_size":512,
        "shared_expert_intermediate_size":512,"num_experts":256,"num_experts_per_tok":8,"rms_norm_eps":1e-06,
        "max_position_embeddings":1048576,"output_gate_type":"sigmoid","hidden_act":"silu","eos_token_id":258,
        "rope_parameters":{{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,
        "rope_theta":10000000,"rope_type":"default"}}}}}}"#)
}

struct Site(PathBuf);

impl Site {
    fn new(label: &str) -> Self {
        let site = Self(std::env::temp_dir().join(format!("direct-routes-{label}-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&site.0);
        std::fs::create_dir_all(site.0.join("registry")).unwrap();
        std::fs::write(site.0.join("h6"), "x").unwrap();
        site
    }

    fn at(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().into()
    }

    /// A checkpoint of `config` that has no weights.
    fn model(&self, name: &str, config: &str) -> String {
        let dir = self.0.join("models").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
        let special = [("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true)];
        std::fs::write(dir.join("tokenizer.json"), gaudium::tokenizer::test_tokenizer_json(&special)).unwrap();
        dir.to_str().unwrap().into()
    }

    fn entry(&self, id: &str, dir: &str, context: u64) -> String {
        format!("{{\"id\":\"{id}\",\"path\":\"{dir}\",\"draft\":\"\",\"context\":{context}}}\n")
    }

    /// Publishes `name` of the registry, whose checkpoints all lie in this site.
    fn registry(&self, name: &str, lines: &str) {
        std::fs::write(self.at("registry/roots"), self.at("models")).unwrap();
        std::fs::write(self.0.join("registry").join(name), lines).unwrap();
    }

    fn serve(&self, managed: bool, args: &[&str]) -> Server {
        self.serve_behind(&[], managed, args)
    }

    /// `front`: the global options.
    fn serve_behind(&self, front: &[&str], managed: bool, args: &[&str]) -> Server {
        let mut run = Command::new(bin_path::gaudium());
        // Reset inherited SIGHUP/SIGQUIT ignores so positive stop-signal tests do not depend on the caller's shell (#1168).
        #[cfg(unix)]
        #[allow(unsafe_code)]
        {
            use std::os::unix::process::CommandExt;
            extern "C" {
                fn signal(sig: i32, handler: usize) -> usize;
            }
            // SAFETY: async-signal-safe reset of SIGHUP (1) and SIGQUIT (3) to SIG_DFL (0) in the child before exec.
            unsafe {
                run.pre_exec(|| {
                    signal(1, 0);
                    signal(3, 0);
                    Ok(())
                });
            }
        }
        self.serve_by(run, front, managed, args)
    }

    /// `run`: what starts the program.
    fn serve_by(&self, run: Command, front: &[&str], managed: bool, args: &[&str]) -> Server {
        static NEXT_LOG: AtomicUsize = AtomicUsize::new(0);
        let log = self.0.join(format!("log-{}", NEXT_LOG.fetch_add(1, Ordering::Relaxed)));
        let to = std::fs::File::create(&log).unwrap();
        self.serve_by_logging(run, front, managed, args, log, to)
    }

    /// As [`Self::serve_behind`], with the server's messages written to `to`, which `log` can be read from.
    fn serve_logging(&self, front: &[&str], managed: bool, args: &[&str], log: PathBuf, to: std::fs::File) -> Server {
        self.serve_by_logging(Command::new(bin_path::gaudium()), front, managed, args, log, to)
    }

    fn serve_by_logging(&self, mut run: Command, front: &[&str], managed: bool, args: &[&str], log: PathBuf, to: std::fs::File) -> Server {
        for name in ["GAUDIUM_MODEL", "GAUDIUM_H6", "GAUDIUM_KERNELS", "GAUDIUM_FP8_ACT", "GAUDIUM_QUEUE_CONFIG", "GAUDIUM_MODEL_REGISTRY", "GAUDIUM_CARDS", "IG_PCI"] {
            run.env_remove(name);
        }
        if managed {
            run.env("GAUDIUM_MODEL_REGISTRY", self.at("registry"));
        }
        let child = run
            .args(front)
            .args(["--serve", "--host", "127.0.0.1", "--port", "0", "--lazy", "--kernels", "missing"])
            .args(args)
            .stdout(Stdio::null())
            .stderr(to)
            .spawn()
            .unwrap();
        Server { child, log, addr: None }
    }
}

impl Drop for Site {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Server {
    child: Child,
    log: PathBuf,
    addr: Option<SocketAddr>,
}

impl Server {
    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap()
    }

    /// Waits until the server answers (`true`) or has ended (`false`).
    /// A hang timeout or unreadable log panics instead of being mistaken for a refusal.
    fn up(&mut self) -> bool {
        match server_addr::wait_for_listening(&mut self.child, &self.log) {
            Ok(addr) => {
                self.addr = Some(addr);
                true
            }
            Err(server_addr::WaitError::Exited(_)) => false,
            Err(other) => panic!("{other}"),
        }
    }

    fn ask(&self, path: &str, body: Option<&str>) -> JsonValue {
        let (ok, reply) = self.send(path, body);
        assert!(ok, "{path}: {reply}\n{}", self.log());
        parse_json(&reply).unwrap_or_else(|e| panic!("{path}: {e:?} in {reply}"))
    }

    fn send(&self, path: &str, body: Option<&str>) -> (bool, String) {
        let mut to = TcpStream::connect(self.addr.expect("server is listening")).unwrap();
        to.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let method = if body.is_some() { "POST" } else { "GET" };
        let body = body.unwrap_or("");
        write!(to, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut reply = String::new();
        to.read_to_string(&mut reply).unwrap();
        let (head, body) = reply.split_once("\r\n\r\n").unwrap();
        (head.starts_with("HTTP/1.1 200"), body.to_string())
    }

    fn ids(&self) -> Vec<String> {
        let all = self.ask("/v1/models", None);
        all.get("data").unwrap().as_array().unwrap().iter().map(|m| text(m, &["id"])).collect()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn field<'a>(v: &'a JsonValue, path: &[&str]) -> &'a JsonValue {
    path.iter().fold(v, |v, name| v.get(name).unwrap_or_else(|| panic!("no {name} in {v:?}")))
}

fn text(v: &JsonValue, path: &[&str]) -> String {
    field(v, path).as_str().unwrap().into()
}

/// How often the log says which build runs.
fn builds_named(log: &str) -> usize {
    log.matches(concat!("[server] gaudium ", env!("CARGO_PKG_VERSION"))).count()
}

#[test]
fn two_aliases_of_one_checkpoint_keep_their_own_settings_through_a_switch_and_back() {
    let site = Site::new("settings");
    let (dir, h6) = (site.model("q3", QWEN3), site.at("h6"));
    let (a, b) = (format!("a={dir}"), format!("b={dir}"));
    let table = site.at("scales.act");
    let spec = gaudium::engine::model_spec(Path::new(&dir)).unwrap();
    let scales = (0..spec.n_layers).flat_map(|layer| ["h", "core", "h2", "m"].map(move |site| {
        (format!("L{layer}_{site}"), gaudium::fp8::ActScale { k: 2, amax: 30.0, rms: 1.0 })
    })).collect();
    gaudium::engine::fp8_pack::Q3Source::of(Path::new(&dir)).unwrap()
        .store(Path::new(&dir), Path::new(&table), &scales, &Default::default(), "test").unwrap();
    gaudium::engine::fp8_pack::load_act_table(Path::new(&table), &spec).unwrap();
    let fp8_act = format!("b={table}");
    let mut server = site.serve(false, &[
        "--mock-engine", "--mock-speed", "10000", "--h6", &h6, "--model", &a, "--model", &b, "--max-ctx", "32768",
        "--model-ctx", "a=8192", "--parallel", "a=1", "--kv-cache", "a=bf16", "--precision", "a=bf16",
        "--model-ctx", "b=32768", "--parallel", "b=2", "--kv-cache", "b=fp8", "--precision", "b=fp8", "--fp8-act", &fp8_act,
    ]);
    assert!(server.up(), "{}", server.log());
    let offered = server.ask("/v1/models", None);
    for id in ["a", "b", "a"] {
        let (total, slots, kv) = if id == "a" { (8192, 1, "BF16") } else { (32768, 2, "FP8") };
        let listed = field(&offered, &["data"]).as_array().unwrap().iter().find(|m| text(m, &["id"]) == id).unwrap();
        let reply = server.ask("/v1/completions", Some(&format!(r#"{{"model":"{id}","prompt":"hi","max_tokens":4}}"#)));
        assert_eq!(text(&reply, &["model"]), id);
        let engine = server.ask("/gaudium/engine", None);
        let info = field(&engine, &["info"]);
        assert_eq!(text(info, &["model"]), id);
        assert_eq!(text(info, &["model_desc", "precision", "kv"]), kv);
        assert_eq!(text(info, &["precision"]), if id == "a" { "bf16" } else { "fp8" });
        for budget in [field(info, &["context_budget"]), field(listed, &["meta", "context_budget"])] {
            assert_eq!(field(budget, &["total"]).as_u64(), Some(total), "{id}");
            assert_eq!(field(budget, &["slots"]).as_u64(), Some(slots), "{id}");
            assert_eq!(field(budget, &["per_slot"]).as_u64(), Some(total / slots), "{id}");
        }
    }
    assert_eq!(builds_named(&server.log()), 1, "{}", server.log());
}

#[test]
fn a_text_model_of_the_registry_runs_on_the_direct_owner_of_its_checkpoint() {
    let site = Site::new("registry");
    let (dir, h6) = (site.model("q3", QWEN3), site.at("h6"));
    let a = format!("a={dir}");
    // `b` shares the owner of `a`. No Direct owner takes the context of `c`, and nothing names an H6
    // file for the family of `d`: accepted entries that no longer load never stop the server.
    let other = site.model("q4", &qwen4());
    site.registry("active", &[
        site.entry("c", &dir, 2048), site.entry("d", &other, 4096), site.entry("b", &dir, 4096),
    ].concat());
    let args = ["--mock-engine", "--mock-speed", "10000", "--q3-direct", &h6, "--q3-direct-model", "a", "--model", &a, "--max-ctx", "8192", "--parallel", "1"];
    // (nor do the options that the command line gives them)
    let named = [&args[..], &["--model-ctx", "c=2048", "--parallel", "d=1"]].concat();
    let mut server = site.serve(true, &named);
    assert!(server.up(), "{}", server.log());
    assert_eq!(server.ids(), ["a", "b"], "{}", server.log());
    let log = server.log();
    for id in ["c", "d"] {
        assert!(log.contains(&format!("the options of model '{id}' are not used")), "{log}");
    }
    assert!(!log.contains("the options of model 'a'") && !log.contains("the options of model 'b'"), "{log}");
    assert!(log.contains("multiple of 4096") && log.contains("Direct needs an H6 file for --q4-direct-model 'd'"), "{log}");
    let reply = server.ask("/v1/completions", Some(r#"{"model":"b","prompt":"hi","max_tokens":4}"#));
    assert_eq!(text(&reply, &["model"]), "b");
    drop(server);
    // a new entry that no owner takes ends its trial, and the next start has the accepted ones
    site.registry("pending", &[site.entry("b", &dir, 4096), site.entry("new", &dir, 2048)].concat());
    let mut trial = site.serve(true, &args);
    assert!(!trial.up() && trial.log().contains("model registry: Direct alias new"), "{}", trial.log());
    let mut next = site.serve(true, &args);
    assert!(next.up(), "{}", next.log());
    assert_eq!(next.ids(), ["a", "b"]);
    // a model that a person adds is judged by its owner before the restart, and served behind it
    next.ask("/v1/completions", Some(r#"{"model":"a","prompt":"hi","max_tokens":4}"#));
    let add = |context| format!(r#"{{"action":"register","id":"late","path":"{dir}","draft":"","context":{context}}}"#);
    let (taken, why) = next.send("/gaudium/engine", Some(&add(2048)));
    assert!(!taken && why.contains("multiple of 4096"), "{why}");
    let (taken, why) = next.send("/gaudium/engine", Some(&add(4096)));
    assert!(taken && why.contains("restarting"), "{why}");
    let end = Instant::now() + Duration::from_secs(60);
    while next.child.try_wait().unwrap().is_none() {
        assert!(Instant::now() < end, "{}", next.log());
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut last = site.serve(true, &args);
    assert!(last.up(), "{}", last.log());
    assert_eq!(last.ids(), ["a", "b", "late"]);
}

/// A log like a file on a disk that stalls: while it is stalled, a write to it waits.
struct StallingLog {
    fifo: PathBuf,
    stalled: Arc<Mutex<bool>>,
}

impl StallingLog {
    const NONBLOCK: i32 = 0o4000;

    /// The log, the server's end of it, and the file that holds what arrived.
    fn new(site: &Site) -> (Self, std::fs::File, PathBuf) {
        let (fifo, arrived) = (site.0.join("fifo"), site.0.join("arrived"));
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let mut from = OpenOptions::new().read(true).custom_flags(Self::NONBLOCK).open(&fifo).unwrap();
        let to = OpenOptions::new().write(true).open(&fifo).unwrap();
        let mut kept = std::fs::File::create(&arrived).unwrap();
        let stalled = Arc::new(Mutex::new(false));
        let held = Arc::downgrade(&stalled);
        std::thread::spawn(move || {
            let mut bytes = [0; 4096];
            while let Some(stalled) = held.upgrade() {
                let none = match stalled.lock().unwrap() {
                    still if *still => true,
                    _reading => match from.read(&mut bytes) {
                        Ok(n) => kept.write_all(&bytes[..n]).map(|()| n == 0).unwrap(),
                        Err(_) => true,
                    },
                };
                drop(stalled);
                if none {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        });
        (Self { fifo, stalled }, to, arrived)
    }

    /// From here on a write waits, until [`Self::goes_on`].
    fn stall(&self) {
        *self.stalled.lock().unwrap() = true;
        let mut fill = OpenOptions::new().write(true).custom_flags(Self::NONBLOCK).open(&self.fifo).unwrap();
        while fill.write(b"\n").is_ok() {}
    }

    fn goes_on(&self) {
        *self.stalled.lock().unwrap() = false;
    }
}

/// #1082: a line of the log that waited for the disk held the end of a reply back, by seconds.
#[test]
fn a_reply_does_not_wait_for_a_log_that_stalls() {
    let site = Site::new("stalled-log");
    let (dir, h6) = (site.model("q3", QWEN3), site.at("h6"));
    let model = format!("a={dir}");
    let (log, to, arrived) = StallingLog::new(&site);
    let args = ["--mock-engine", "--mock-speed", "10000", "--verbose", "--h6", &h6, "--model", &model, "--max-ctx", "16384", "--parallel", "2"];
    let mut server = site.serve_logging(&[], false, &args, arrived, to);
    assert!(server.up(), "{}", server.log());
    let body = r#"{"model":"a","prompt":"hi","max_tokens":8,"stream":true}"#;
    // (the first request loads the model)
    assert!(server.send("/v1/completions", Some(body)).0, "{}", server.log());

    log.stall();
    let (server, (said, replies)) = (&server, std::sync::mpsc::channel());
    std::thread::scope(|s| {
        for _ in 0..2 {
            let said = said.clone();
            s.spawn(move || said.send(server.send("/v1/completions", Some(body))));
        }
        let ended: Vec<_> = (0..2).map(|_| replies.recv_timeout(Duration::from_secs(20))).collect();
        log.goes_on();
        for reply in ended {
            let (ok, reply) = reply.expect("the reply waited for the log");
            assert!(ok && reply.contains("[DONE]"), "{reply}");
        }
    });
    // and nothing it said is lost
    let end = Instant::now() + Duration::from_secs(20);
    while (1..=3).any(|n| !server.log().contains(&format!("request {n} (cmpl-gaudium-{n}): token callback"))) {
        assert!(Instant::now() < end, "{}", server.log());
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// `tools/steer/dimmer.py` against a server: it makes a reading from the prompt rows the server captures,
/// makes the same one again with a server that runs with it, and grades the patch.
#[test]
fn the_steering_tool_measures_with_the_rows_a_server_captures() {
    let site = Site::new("steer-tool");
    let (dir, h6, work) = (site.model("q3", QWEN3), site.at("h6"), site.at("work"));
    let model = Path::new(&dir);
    std::fs::write(model.join("chat_template.jinja"), "{{ messages[0]['content'] }}{% if enable_thinking %} think:{% else %} say:{% endif %}").unwrap();
    let ends: Vec<String> = gaudium::tokenizer::Tokenizer::from_file(&model.join("tokenizer.json")).unwrap()
        .encode("nk:", false).iter().map(i32::to_string).collect();
    let direction: Vec<u8> = (0..4096).flat_map(|_| (1.0f32 / 64.0).to_le_bytes()).collect();
    let [patch, draft, made, again] = ["patch", "draft", "made", "again"].map(|name| site.at(&format!("{name}.json")));
    std::fs::write(&patch, format!(
        r#"{{"format":"gaudium-patch-1","name":"tool","model":"m","hidden":4096,"x_base":128,"steer":{{"layers":[{{"layer":1,
        "direction":"{}","mean_base":0,"std_base":1,"mean_target":1,"threshold":0.5}}],"trigger_layer":1,"alpha_range":[-1,2],
        "rule":{{"alpha":1,"release":0.5,"ramp":0,"hold":"request"}}}}}}"#,
        gaudium::vision::media::base64_encode(&direction))).unwrap();
    let split = |kind: &str| ["derive", "val", "test"].map(|s| format!(r#""{s}":["{kind} {s} one","{kind} {s} two"]"#)).join(",");
    std::fs::create_dir(&work).unwrap();
    std::fs::write(Path::new(&work).join("prompts.json"), format!(
        r#"{{"n":2,"seed":0,"target_label":"t","base_label":"b","target":{{{}}},"base":{{{}}}}}"#, split("fox fox fox"), split("sky sky sky"))).unwrap();

    let rows = site.at("rows");
    let alias = format!("m={dir}");
    let serve = |patch: &str| {
        let mut server = site.serve_behind(
            &["--steer", patch, "--tap-capture", &rows, "--tap-capture-tensors", "steer_prompt,prompt_logits"], false,
            &["--mock-engine", "--mock-speed", "100000", "--q3-direct", &h6, "--q3-direct-model", "m", "--model", &alias, "--max-ctx", "8192", "--parallel", "1"]);
        assert!(server.up(), "{}", server.log());
        server
    };
    let tool = |step: &str, server: Option<&Server>, more: &[&str]| {
        let mut run = Command::new("python3");
        run.args(["-B", concat!(env!("CARGO_MANIFEST_DIR"), "/../tools/steer/dimmer.py"), step, "--work", &work, "--served", "m"]).args(more);
        if let Some(server) = server {
            run.args(["--base", &format!("http://{}", server.addr.expect("server is listening")), "--capture-dir", &rows]);
        }
        let out = run.output().unwrap();
        assert!(out.status.success(), "{step}: {}\n{}", String::from_utf8_lossy(&out.stderr), server.map_or(String::new(), Server::log));
    };
    let ends = ends.join(",");
    let form = ["--thinking", "--back", "1", "--ends-with", &ends];
    let json = |file: &str| parse_json(&std::fs::read_to_string(file).unwrap()).unwrap();
    let num = |v: &JsonValue, path: &[&str]| field(v, path).as_f64().unwrap();

    tool("draft", None, &[&form[..], &["--patch", &patch, "--out", &draft]].concat());
    let first = serve(&draft);
    tool("reading", Some(&first), &[&form[..], &["--patch", &draft, "--out", &made]].concat());
    drop(first);
    let finished = json(&made);
    let reading = &field(&finished, &["steer", "prompt"]).as_array().unwrap()[0];
    let [base, line, target] = ["mean_base", "threshold", "mean_target"].map(|name| num(reading, &[name]));
    assert!(base < line && line < target, "{base} {line} {target}");

    // the same prompts have the same rows, whatever the server knows of them
    let second = serve(&made);
    tool("reading", Some(&second), &[&form[..], &["--patch", &made, "--out", &again]].concat());
    assert!(std::fs::read(&made).unwrap() == std::fs::read(&again).unwrap());

    tool("card", Some(&second), &["--doses", "0,1.0", "--max-new", "8"]);
    let card = json(&site.at("work/card.json"));
    assert_eq!(num(&card, &["tripwire", "threshold"]), 0.5);
    assert!(matches!(field(&card, &["tripwire", "reading"]), JsonValue::Null));
    let kl = |dose: &str| num(&card, &["doses", dose, "kl"]);
    assert!(kl("0.0") == 0.0 && kl("1.0") > 0.0, "{} {}", kl("0.0"), kl("1.0"));
}

/// A fault signal ends the whole program as SIGTERM does, with a code of its own: 70 where the starts are counted, else 71.
#[test]
fn a_fault_signal_ends_the_program_in_order() {
    let site = Site::new("fault");
    let (dir, h6) = (site.model("q3", QWEN3), site.at("h6"));
    let model = format!("a={dir}");
    let args = ["--mock-engine", "--mock-speed", "10000", "--q3-direct", &h6, "--q3-direct-model", "a", "--model", &model, "--max-ctx", "8192", "--parallel", "1"];
    std::thread::scope(|s| {
        for (signal, counted, code, word) in [
            ("ILL", true, 70, "went well: no card is open"),
            ("ILL", false, 71, "nothing counts how often"),
            ("TRAP", false, 71, "nothing counts how often"),
            ("ABRT", false, 71, "nothing counts how often"),
            ("BUS", false, 71, "nothing counts how often"),
            ("FPE", true, 70, "went well: no card is open"),
            ("SEGV", true, 70, "went well: no card is open"),
            ("SEGV", false, 71, "nothing counts how often"),
            ("TERM", false, 0, ""),
            ("HUP", false, 0, ""),
            ("QUIT", false, 0, ""),
        ] {
            let site = &site;
            let base_args = &args;
            s.spawn(move || {
                // Each counted case gets its own directory so multiple counted signals do not
                // share the 2-restarts-per-30-minutes limit.
                let count = counted.then(|| {
                    let c = site.at(&format!("count-{signal}"));
                    std::fs::create_dir(&c).unwrap();
                    c
                });
                let full_args: Vec<&str> = match &count {
                    Some(c) => base_args.iter().copied().chain(["--exit-on-card-fault", c.as_str()]).collect(),
                    None => base_args.to_vec(),
                };
                let mut server = site.serve(false, &full_args);
                assert!(server.up(), "{}", server.log());
                // (a load has its handlers taken and set again)
                server.ask("/v1/completions", Some(r#"{"model":"a","prompt":"hi","max_tokens":4}"#));
                let begun = Instant::now();
                assert!(Command::new("kill").args([&format!("-{signal}"), &server.child.id().to_string()]).status().unwrap().success());
                while server.child.try_wait().unwrap().is_none() {
                    assert!(begun.elapsed() < Duration::from_secs(60), "{signal}: {}", server.log());
                    std::thread::sleep(Duration::from_millis(20));
                }
                let (ended, log) = (server.child.wait().unwrap(), server.log());
                assert!(ended.code() == Some(code) && log.contains(word), "{signal}: {ended:?} {log}");
                assert_eq!(log.contains("gaudium: a panic"), !["TERM", "HUP", "QUIT"].contains(&signal), "{signal}: {log}");
            });
        }
    });
}

/// As `nohup` and a shell's background start it: the terminal's end and Ctrl-\ are nothing to it, also behind a load.
#[test]
fn a_program_started_with_a_signal_ignored_goes_on() {
    let site = Site::new("ignored");
    let (dir, h6) = (site.model("q3", QWEN3), site.at("h6"));
    let model = format!("a={dir}");
    let args = ["--mock-engine", "--mock-speed", "10000", "--q3-direct", &h6, "--q3-direct-model", "a", "--model", &model, "--max-ctx", "8192", "--parallel", "1"];
    let mut run = Command::new("sh");
    run.args(["-c", "trap '' HUP QUIT; exec \"$0\" \"$@\""]).arg(bin_path::gaudium());
    let mut server = site.serve_by(run, &[], false, &args);
    assert!(server.up(), "{}", server.log());
    let send = |signal: &str, to: u32| assert!(Command::new("kill").args([signal, &to.to_string()]).status().unwrap().success());
    for signal in ["-HUP", "-QUIT"] {
        send(signal, server.child.id());
        let (ok, answer) = server.send("/v1/completions", Some(r#"{"model":"a","prompt":"hi","max_tokens":4}"#));
        assert!(ok, "{signal}: {answer} {}", server.log());
    }
    std::thread::sleep(Duration::from_millis(300));
    assert!(server.child.try_wait().unwrap().is_none(), "{}", server.log());
    send("-TERM", server.child.id());
    let begun = Instant::now();
    while server.child.try_wait().unwrap().is_none() {
        assert!(begun.elapsed() < Duration::from_secs(60), "{}", server.log());
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(server.child.wait().unwrap().code(), Some(0), "{}", server.log());
}

/// A Direct server with `--steer` emits the `Mode::Auto` prompt-boundary steering frame on
/// `"gaudium_insight": true` SSE streams, omits `gaudium_insight` when not requested, and emits
/// no steering frame when steering is disabled for a request (#1066).
#[test]
fn mock_direct_server_emits_prompt_steer_frame_and_isolates_requests() {
    let site = Site::new("steer-sse");
    let (dir, h6) = (site.model("q3", QWEN3), site.at("h6"));
    let direction: Vec<u8> = (0..4096).flat_map(|_| (1.0f32 / 64.0).to_le_bytes()).collect();
    let patch = site.at("patch.json");
    // Threshold far below any plausible projection so Mode::Auto deterministically arms at alpha=1.0.
    std::fs::write(&patch, format!(
        r#"{{"format":"gaudium-patch-1","name":"sse-test","model":"m","hidden":4096,"x_base":128,"steer":{{"layers":[{{"layer":1,
        "direction":"{}","mean_base":-10,"std_base":1,"mean_target":10,"threshold":-100.0}}],"trigger_layer":1,"alpha_range":[-1,2],
        "rule":{{"alpha":1.0,"release":-100.0,"ramp":0,"hold":"request"}}}}}}"#,
        gaudium::vision::media::base64_encode(&direction))).unwrap();
    let alias = format!("m={dir}");
    let mut server = site.serve_behind(
        &["--steer", &patch], false,
        &["--mock-engine", "--mock-speed", "100000", "--q3-direct", &h6, "--q3-direct-model", "m", "--model", &alias, "--max-ctx", "8192", "--parallel", "1"],
    );
    assert!(server.up(), "{}", server.log());

    let sse_events = |body: &str| -> Vec<JsonValue> {
        let (ok, raw) = server.send("/v1/chat/completions", Some(body));
        assert!(ok, "SSE request failed: {raw}\n{}", server.log());
        raw.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| parse_json(data).unwrap_or_else(|e| panic!("bad SSE json {e:?}: {data}")))
            .collect()
    };

    // 1. Mode::Auto + gaudium_insight: true -> receives exactly one prompt:true frame, armed=true, applied=1.0.
    let auto_events = sse_events(
        r#"{"model":"m","messages":[{"role":"user","content":"hello world"}],"stream":true,"max_tokens":4,"gaudium_insight":true,"gaudium_steer":{"enabled":true,"mode":"auto"}}"#,
    );
    let mut steer_frames = Vec::new();
    let mut saw_unavailable = false;
    for ev in &auto_events {
        if let Some(ins) = ev.get("gaudium_insight") {
            if ins.get("unavailable").is_some() {
                saw_unavailable = true;
            }
            if let Some(arr) = ins.get("steer").and_then(JsonValue::as_array) {
                steer_frames.extend(arr.iter().cloned());
            }
        }
    }
    assert!(!saw_unavailable, "Mode::Auto prompt frame should not report unavailable: {auto_events:?}");
    assert_eq!(steer_frames.len(), 1, "expected exactly 1 prompt steering frame: {steer_frames:?}");
    let f = &steer_frames[0];
    assert_eq!(f.get("prompt").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(f.get("armed").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(f.get("mode").and_then(JsonValue::as_str), Some("auto"));
    assert_eq!(f.get("applied").and_then(JsonValue::as_f64), Some(1.0));
    assert_eq!(f.get("dot").and_then(JsonValue::as_array).map(|a| a.len()), Some(1));
    assert_eq!(f.get("norm").and_then(JsonValue::as_array).map(|a| a.len()), Some(1));

    // 2. gaudium_insight: false -> zero gaudium_insight chunks on the stream.
    let no_ins_events = sse_events(
        r#"{"model":"m","messages":[{"role":"user","content":"hello world"}],"stream":true,"max_tokens":4,"gaudium_insight":false,"gaudium_steer":{"enabled":true,"mode":"auto"}}"#,
    );
    assert!(
        no_ins_events.iter().all(|ev| ev.get("gaudium_insight").is_none()),
        "request without gaudium_insight must emit no insight frames: {no_ins_events:?}"
    );

    // 3. Steering disabled + gaudium_insight: true -> zero steering frames emitted.
    let off_events = sse_events(
        r#"{"model":"m","messages":[{"role":"user","content":"hello world"}],"stream":true,"max_tokens":4,"gaudium_insight":true,"gaudium_steer":{"enabled":false}}"#,
    );
    assert!(
        off_events
            .iter()
            .filter_map(|ev| ev.get("gaudium_insight").and_then(|i| i.get("steer")))
            .next()
            .is_none(),
        "request with steering disabled must emit no steering frames: {off_events:?}"
    );
}
