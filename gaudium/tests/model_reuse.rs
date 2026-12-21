//! Catch large copied engine blocks, including copies in newly added families.
//! Smaller helpers and renamed implementations still need human review.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn collect(dir: &Path, files: &mut Vec<(PathBuf, String)>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if entry.file_type().unwrap().is_dir() {
            collect(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let source = std::fs::read_to_string(&path).unwrap();
            files.push((path, source));
        }
    }
}

#[test]
fn large_engine_blocks_have_one_owner() {
    const WINDOW: usize = 64;
    let mut files = Vec::new();
    collect(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine"),
        &mut files,
    );
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut ids = HashMap::new();
    let lines: Vec<Vec<_>> = files
        .iter()
        .map(|(_, src)| {
            src.lines()
                .enumerate()
                .filter_map(|(line, text)| {
                    let text = text.trim();
                    if text.is_empty() || text.starts_with("//") {
                        return None;
                    }
                    let next = ids.len();
                    Some((line + 1, *ids.entry(text).or_insert(next)))
                })
                .collect()
        })
        .collect();
    let mut seen = HashMap::new();
    for (file, rows) in lines.iter().enumerate() {
        for block in rows.windows(WINDOW) {
            // Index by first line and verify the entire candidate before failing.
            let key = [0, 8, 16, 24, 32, 40, 48, 56, 63].map(|i| block[i].1);
            let candidates = seen
                .entry(key)
                .or_insert_with(Vec::<(usize, &[(usize, usize)])>::new);
            for &(prior, other) in candidates.iter() {
                if file != prior && block.iter().zip(other).all(|(a, b)| a.1 == b.1) {
                    panic!(
                        "Share the repeated {WINDOW}-line block in {}:{} and {}:{}",
                        files[prior].0.display(),
                        other[0].0,
                        files[file].0.display(),
                        block[0].0
                    );
                }
            }
            candidates.push((file, block));
        }
    }
}
