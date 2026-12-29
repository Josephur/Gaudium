//! Direct routes of several aliases, from the command line and from the model registry. The
//! servers here run the mock engine or stop before a load, so none of them opens a card.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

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
        static NEXT_LOG: AtomicUsize = AtomicUsize::new(0);
        let log = self.0.join(format!("log-{}", NEXT_LOG.fetch_add(1, Ordering::Relaxed)));
        let to = std::fs::File::create(&log).unwrap();
        self.serve_logging(managed, args, log, to)
    }

    /// As [`Self::serve`], with the server's messages written to `to`, which `log` can be read from.
    fn serve_logging(&self, managed: bool, args: &[&str], log: PathBuf, to: std::fs::File) -> Server {
        let mut run = Command::new(env!("CARGO_BIN_EXE_gaudium"));
        for name in ["GAUDIUM_MODEL", "GAUDIUM_H6", "GAUDIUM_KERNELS", "GAUDIUM_FP8_ACT", "GAUDIUM_QUEUE_CONFIG", "GAUDIUM_MODEL_REGISTRY", "GAUDIUM_CARDS", "IG_PCI"] {
            run.env_remove(name);
        }
        if managed {
            run.env("GAUDIUM_MODEL_REGISTRY", self.at("registry"));
        }
        let child = run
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
    fn up(&mut self) -> bool {
        let end = Instant::now() + Duration::from_secs(120);
        while Instant::now() < end {
            if self.child.try_wait().unwrap().is_some() {
                return false;
            }
            if let Some(addr) = server_addr::listening_addr(&self.log()) {
                self.addr = Some(addr);
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("neither up nor ended: {}", self.log());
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

/// The card queue stands for the calibration: with a queue it is refused where it would start.
#[test]
fn a_qwen4_plan_is_refused_before_the_scales_of_any_alias_are_measured() {
    let site = Site::new("plan");
    let (dir, h6, queue) = (site.model("q4", &qwen4()), site.at("h6"), site.at(""));
    let (a, b) = (format!("a={dir}"), format!("b={dir}"));
    let common = [
        "--model", &a, "--model", &b, "--parallel", "2", "--max-ctx", "8192", "--precision", "a=fp8-all", "--precision", "b=fp8-all",
        "--card-queue", "/bin/true", "--card-queue-dir", &queue, "--card-owner", "test",
    ];
    let refused = |more: &[&str]| {
        let mut server = site.serve(false, &[&common[..], more].concat());
        assert!(!server.up(), "{more:?}");
        // before a calibration could start, and once
        assert_eq!(builds_named(&server.log()), 1, "{}", server.log());
        server.log()
    };
    let named = ["--q4-direct", &h6, "--q4-direct-model", "a", "--q4-direct-model", "b"];
    for owners in [&["--h6", &h6][..], &["--q4-direct", &h6], &named] {
        let measures = refused(owners);
        assert!(measures.contains("need a table of activation scales"), "{owners:?} {measures}");
        for (choice, why) in [
            (&["--q4-direct-plan", "bogus"][..], "--q4-direct-plan needs"),
            (&["--q4-direct-g2r1", "bogus"], "--q4-direct-g2r1 needs"),
        ] {
            let log = refused(&[owners, choice].concat());
            assert!(log.contains(why) && !log.contains("activation scales"), "{owners:?} {choice:?} {log}");
        }
    }
    // several lanes read neither choice, so naming one is refused, also that of an ordinary run (#838)
    let token = ["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"];
    let log = refused(&[&named[..], &token].concat());
    assert!(log.contains("Direct alias a: Qwen4 Direct batch") && !log.contains("activation scales"), "{log}");
    // one lane runs that one and no other
    let one = [&named[..], &["--parallel", "a=1", "--parallel", "b=1"]].concat();
    assert!(refused(&[&one[..], &token].concat()).contains("need a table of activation scales"));
    let log = refused(&[&one[..], &["--q4-direct-plan", "windowed"]].concat());
    assert!(log.contains("(1-lane) runs with") && !log.contains("activation scales"), "{log}");
    assert!(!Path::new(&format!("{dir}-gaudium-pc")).exists());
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
    let mut server = site.serve_logging(false, &args, arrived, to);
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
