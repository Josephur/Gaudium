//! The identity of the chat page: a digest of the files it consists of. The server writes it into the page it serves and
//! names it in the `hello` event, so that a page left open over an update can tell that it is old (docs/ui.md 2).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use crate::synapse::recipe_cache::Sha256;

/// The files of the chat page below the Web UI directory. Other pages and the tests beside them are not part of it.
const PARTS: [&str; 5] = ["index.html", "css", "img", "js", "vendor"];
/// Where `index.html` takes the identity.
const PLACE: &str = "<meta name=\"gaudium-page\" content=\"\">";
/// The files are looked at again after this long at the earliest.
const LOOK_EVERY: Duration = Duration::from_secs(10);
/// Folders deeper than this are not followed (a link to a parent folder would never end).
const DEEPEST: usize = 8;

#[derive(PartialEq)]
struct File {
    name: String,
    path: PathBuf,
    bytes: u64,
    changed: Option<SystemTime>,
}

struct Seen {
    at: Instant,
    files: Vec<File>,
    id: Option<String>,
}

/// The identity as it was last worked out. The files are read again only when a size or a time changed.
#[derive(Default)]
pub(super) struct Page(Mutex<Option<Seen>>);

impl Page {
    /// The identity of the page below `root`; `None` without an `index.html` there.
    pub(super) fn id(&self, root: &Path) -> Option<String> {
        self.id_at(root, Instant::now())
    }

    fn id_at(&self, root: &Path, now: Instant) -> Option<String> {
        let mut seen = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = seen.as_mut() {
            if now.saturating_duration_since(s.at) < LOOK_EVERY {
                return s.id.clone();
            }
        }
        let files = files_of(root);
        if let Some(s) = seen.as_mut() {
            if s.files == files {
                s.at = now;
                return s.id.clone();
            }
        }
        let id = digest(&files);
        *seen = Some(Seen { at: now, files, id: id.clone() });
        id
    }

    /// `index.html` with the identity written into it; the same bytes when it has no place for one.
    pub(super) fn stamped(&self, root: &Path, html: Vec<u8>) -> Vec<u8> {
        let Some(id) = self.id(root) else { return html };
        match String::from_utf8(html) {
            Ok(text) => text.replacen(PLACE, &PLACE.replace("\"\"", &format!("\"{id}\"")), 1).into_bytes(),
            Err(e) => e.into_bytes(),
        }
    }
}

fn files_of(root: &Path) -> Vec<File> {
    let mut out = Vec::new();
    for part in PARTS {
        add(&root.join(part), part.to_string(), 0, &mut out);
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn add(path: &Path, name: String, depth: usize, out: &mut Vec<File>) {
    let Ok(meta) = fs::metadata(path) else { return };
    if meta.is_file() {
        out.push(File { name, path: path.to_path_buf(), bytes: meta.len(), changed: meta.modified().ok() });
    } else if meta.is_dir() && depth < DEEPEST {
        let Ok(dir) = fs::read_dir(path) else { return };
        for entry in dir.flatten() {
            let leaf = entry.file_name().to_string_lossy().into_owned();
            add(&entry.path(), format!("{name}/{leaf}"), depth + 1, out);
        }
    }
}

/// Names, sizes and contents, so that a copy with other times is the same page.
fn digest(files: &[File]) -> Option<String> {
    if !files.iter().any(|f| f.name == "index.html") {
        return None;
    }
    let mut h = Sha256::new();
    for f in files {
        let bytes = fs::read(&f.path).ok()?;
        h.update_u64(f.name.len() as u64);
        h.update(f.name.as_bytes());
        h.update_u64(bytes.len() as u64);
        h.update(&bytes);
    }
    Some(h.finalize_hex()[..16].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_identity_follows_the_contents_of_the_page_and_nothing_else() {
        let root = std::env::temp_dir().join(format!("gaudium-ui-page-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("js/lib")).unwrap();
        fs::create_dir_all(root.join("test")).unwrap();
        let page = Page::default();
        let t0 = Instant::now();
        let later = |n: u32| t0 + LOOK_EVERY * n;
        assert_eq!(page.id_at(&root, t0), None, "no index.html, no page");

        fs::write(root.join("index.html"), format!("<head>{PLACE}</head>")).unwrap();
        fs::write(root.join("js/lib/a.js"), "one").unwrap();
        let first = page.id_at(&root, later(1)).unwrap();
        assert_eq!(first.len(), 16);

        // a file that is not part of the page, and the same contents written again, change nothing
        fs::write(root.join("test/a.test.mjs"), "x").unwrap();
        fs::write(root.join("images.html"), "x").unwrap();
        fs::write(root.join("js/lib/a.js"), "one").unwrap();
        assert_eq!(page.id_at(&root, later(2)).unwrap(), first);

        // another content is another page, seen at the next look and not before
        fs::write(root.join("js/lib/a.js"), "one more").unwrap();
        assert_eq!(page.id_at(&root, later(2)).unwrap(), first);
        let second = page.id_at(&root, later(3)).unwrap();
        assert_ne!(second, first);

        // back to the old files: the old identity
        fs::write(root.join("js/lib/a.js"), "one").unwrap();
        assert_eq!(page.id_at(&root, later(4)).unwrap(), first);

        let fresh = Page::default();
        let html = fs::read(root.join("index.html")).unwrap();
        assert_eq!(
            String::from_utf8(fresh.stamped(&root, html)).unwrap(),
            format!("<head><meta name=\"gaudium-page\" content=\"{first}\"></head>")
        );
        assert_eq!(fresh.stamped(&root, b"<head></head>".to_vec()), b"<head></head>");
        fs::remove_dir_all(&root).unwrap();
    }
}
