//! Reads the suite's file: images, questions, accepted answers and methods.

use std::path::{Path, PathBuf};

use crate::json::{parse_json, JsonValue};
use crate::decisions::vs_method_opt_in;

/// One accepted-answer check: the answer must hold one word of every group (case-insensitive).
pub type Expect = Vec<Vec<String>>;

#[derive(Debug, Clone, PartialEq)]
pub struct ImageCase {
    pub name: String,
    /// Image files, in prompt order (relative paths are relative to the suite file).
    pub images: Vec<PathBuf>,
    pub prompt: String,
    pub expect: Expect,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Method {
    pub name: String,
    /// `gaudium --generate` options of the method (`{models}`: the models directory).
    pub args: Vec<String>,
    /// The suite file marks the method as an opt-in mode that may fork from K=0 at a traced
    /// tie (AGENTS.md section 7.2); see [`Method::opt_in`].
    pub opt_in_forks: bool,
    /// Optional non-empty reason when this row is tracked visibly as deferred on Direct rather
    /// than spawned as a live child process (for example pending checkpoint MTP, #784).
    pub deferred: Option<String>,
}

impl Method {
    /// Whether this method is visibly deferred instead of runnable on the current Direct runtime.
    pub fn is_deferred(&self) -> bool {
        self.deferred.is_some()
    }

    /// The method counts as opt-in only when the suite file marks it so AND its own options
    /// select an opt-in form (a draft tree, or the DeltaNet verify on the MME): a default mode
    /// labelled opt-in by mistake is still held to exact identity. The shell reads the form off
    /// the options; the rule is the verified `vs_method_opt_in` (`gaudium/decisions/src/vision_suite.rs`).
    pub fn opt_in(&self) -> bool {
        let tree = self.args.iter().any(|a| a == "--tree");
        let mme = self
            .args
            .windows(2)
            .any(|w| w[0] == "--gdn-verify" && w[1] == "mme");
        vs_method_opt_in(self.opt_in_forks, tree || mme)
    }

    /// Like [`Method::opt_in`], but uses the option flags extracted by the real `--generate`
    /// parser so option values that look like flags (e.g. `--system --tree`) cannot relax
    /// identity judging.
    pub fn opt_in_with_flags(&self, parsed_flags: &[String]) -> bool {
        let tree = parsed_flags.iter().any(|a| a == "--tree");
        let mme = parsed_flags.iter().any(|a| a == "--gdn-verify=mme");
        vs_method_opt_in(self.opt_in_forks, tree || mme)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelRow {
    pub name: String,
    /// Model directory or file (relative: inside the models directory).
    pub model: String,
    pub args: Vec<String>,
    /// Pictures this model gets in place of the cases' (`"images": {"a.png": "b.png"}`): the same
    /// picture at another size, where the model itself misreads the shared one.
    pub images: Vec<(PathBuf, PathBuf)>,
    pub methods: Vec<Method>,
}

impl ModelRow {
    /// The file this model is shown for a case's image `img`.
    pub fn image<'a>(&'a self, img: &'a Path) -> &'a Path {
        self.images
            .iter()
            .find(|(of, _)| of == img)
            .map_or(img, |(_, own)| own)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Suite {
    /// Directory of the suite file (image paths are relative to it).
    pub dir: PathBuf,
    /// Options of every row (prompt form, token count).
    pub args: Vec<String>,
    /// `--sampling` values, in order (the first one is also the after request's first).
    pub samplings: Vec<String>,
    pub text_prompt: String,
    pub text_expect: Expect,
    pub cases: Vec<ImageCase>,
    pub models: Vec<ModelRow>,
}

fn strs(v: Option<&JsonValue>, what: &str) -> Result<Vec<String>, String> {
    let Some(v) = v else {
        return Ok(Vec::new());
    };
    v.as_array()
        .ok_or_else(|| format!("{what}: expected a list of strings"))?
        .iter()
        .map(|s| {
            s.as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("{what}: expected a list of strings"))
        })
        .collect()
}

fn text(o: &JsonValue, key: &str, what: &str) -> Result<String, String> {
    o.get(key)
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("{what}: missing string '{key}'"))
}

fn expect(o: &JsonValue, what: &str) -> Result<Expect, String> {
    let groups = o
        .get("expect")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("{what}: missing 'expect' (a list of lists of accepted words)"))?;
    let e: Expect = groups
        .iter()
        .map(|g| strs(Some(g), &format!("{what}: expect")))
        .collect::<Result<_, _>>()?;
    if e.is_empty() || e.iter().any(Vec::is_empty) {
        return Err(format!("{what}: every expect group needs an accepted word"));
    }
    Ok(e)
}

impl Suite {
    pub fn parse(json: &str, dir: &Path) -> Result<Self, String> {
        let j = parse_json(json).map_err(|e| format!("suite file: {e}"))?;
        let text_req = j.get("text").ok_or("suite file: missing 'text'")?;
        let mut cases = Vec::new();
        for c in j.get("cases").and_then(JsonValue::as_array).unwrap_or(&[]) {
            let name = text(c, "name", "case")?;
            let what = format!("case '{name}'");
            let images: Vec<PathBuf> = strs(c.get("images"), &what)?
                .into_iter()
                .map(PathBuf::from)
                .collect();
            if images.is_empty() {
                return Err(format!("{what}: no images"));
            }
            cases.push(ImageCase {
                prompt: text(c, "prompt", &what)?,
                expect: expect(c, &what)?,
                images,
                name,
            });
        }
        if cases.is_empty() {
            return Err("suite file: no image cases".into());
        }
        let mut models = Vec::new();
        for m in j.get("models").and_then(JsonValue::as_array).unwrap_or(&[]) {
            let name = text(m, "name", "model")?;
            let what = format!("model '{name}'");
            let mut methods = Vec::new();
            for k in m.get("methods").and_then(JsonValue::as_array).unwrap_or(&[]) {
                let mname = text(k, "name", &what)?;
                let deferred = match k.get("deferred") {
                    None | Some(JsonValue::Null) => None,
                    Some(v) => {
                        let why = v
                            .as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                format!(
                                    "{what} method '{mname}': 'deferred' must be a non-empty string"
                                )
                            })?;
                        Some(why.to_string())
                    }
                };
                methods.push(Method {
                    args: strs(k.get("args"), &format!("{what} method '{mname}'"))?,
                    opt_in_forks: k
                        .get("opt_in_forks")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false),
                    deferred,
                    name: mname,
                });
            }
            if methods.is_empty() {
                return Err(format!("{what}: no methods"));
            }
            let mut seen: Vec<&str> = methods.iter().map(|k| k.name.as_str()).collect();
            seen.sort_unstable();
            if seen.windows(2).any(|w| w[0] == w[1]) {
                return Err(format!("{what}: method names must be unique"));
            }
            let mut images = Vec::new();
            if let Some(v) = m.get("images") {
                let JsonValue::Object(pairs) = v else {
                    return Err(format!("{what}: 'images' maps a case's image to this model's"));
                };
                for (of, own) in pairs {
                    let own = own
                        .as_str()
                        .ok_or_else(|| format!("{what}: 'images' maps names to names"))?;
                    if !cases.iter().any(|c| c.images.iter().any(|i| i == Path::new(of))) {
                        return Err(format!("{what}: no case shows the image '{of}'"));
                    }
                    images.push((PathBuf::from(of), PathBuf::from(own)));
                }
            }
            models.push(ModelRow {
                images,
                model: text(m, "model", &what)?,
                args: strs(m.get("args"), &what)?,
                methods,
                name,
            });
        }
        if models.is_empty() {
            return Err("suite file: no models".into());
        }
        let samplings = strs(j.get("samplings"), "samplings")?;
        if samplings.is_empty() {
            return Err("suite file: no sampler settings".into());
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            args: strs(j.get("args"), "args")?,
            samplings,
            text_prompt: text(text_req, "prompt", "text request")?,
            text_expect: expect(text_req, "text request")?,
            cases,
            models,
        })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let json = std::fs::read_to_string(path)
            .map_err(|e| format!("read suite file {}: {e}", path.display()))?;
        Self::parse(&json, path.parent().unwrap_or(Path::new(".")))
    }

    /// Requests of one child: the text request, the image cases, in this order.
    pub fn n_requests(&self) -> usize {
        1 + self.cases.len()
    }

    pub(super) fn image_path(&self, p: &Path) -> PathBuf {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.dir.join(p)
        }
    }
}
