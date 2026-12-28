//! A reusable grouped draft head. The six payloads are already in device order.
//! Rebuild the host's token-to-tile index from the token lanes instead of storing
//! two independently mutable descriptions of a row's position.
use super::{entry, lane, pack_measured, GroupsPlan, PackedGroups, COUNT_BITS, TILE};
use crate::{fp8::f32_to_bf16_rne, synapse::recipe_cache::Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const VERSION: &[u8; 8] = b"DGRP0001";
const FORMAT: &str = "bf16/mean-sketch/e4m3/centres-bf16/tiles16-meta512-le";

pub(crate) struct Table {
    path: PathBuf,
    key: [u8; 32],
    plan: GroupsPlan,
    order: Vec<i32>,
}

#[derive(Default, Debug)]
pub(crate) struct Times {
    pub hit: bool,
    pub group: f64,
    pub pack: f64,
    pub cache: f64,
}

// TODO(rusty-bends-overhaul): a repeated key names the same source, format, grouping recipe, tile layout and ordered vocabulary.
impl Table {
    pub(crate) fn new(
        dir: &Path,
        mut source: Sha256,
        plan: GroupsPlan,
        order: Vec<i32>,
    ) -> Result<Self, String> {
        if plan != GroupsPlan::new(plan.shape, u64::from(plan.dim), order.len())? {
            return Err("inconsistent grouped head plan".into());
        }
        source.update(VERSION);
        source.update_str(FORMAT);
        for n in [
            plan.dim as usize,
            plan.tiles as usize,
            plan.shape.groups,
            plan.shape.fixed,
            plan.shape.recent,
            plan.shape.listed,
            super::SKETCH,
            super::ROUNDS,
            super::LEARN_FROM,
            super::EXACT_ROUNDS,
            super::NEAR,
            TILE,
            COUNT_BITS as usize,
            order.len(),
        ] {
            source.update_u64(n as u64);
        }
        for id in &order {
            source.update(&id.to_le_bytes());
        }
        let key = source.finalize();
        let name: String = key.iter().map(|b| format!("{b:02x}")).collect();
        let path = dir.join(format!("{name}.groups"));
        Ok(Self {
            path,
            key,
            plan,
            order,
        })
    }

    /// Reserve one thread to reload. On a miss, split the stage's workers
    /// between building the table and packing the remaining weights.
    // TODO(rusty-bends-overhaul): with one worker run sequentially, otherwise reserve at least one for each producer.
    pub(crate) fn workers(&self, fair: usize) -> usize {
        // A private table next to a shared checkpoint can exist but be
        // unreadable to this process. Reserve packing workers in that case.
        if File::open(&self.path).is_ok() {
            1
        } else {
            (fair / 2).clamp(1, 16)
        }
    }

    pub(crate) fn load(&self, raw: &[u8], threads: usize) -> Result<(PackedGroups, Times), String> {
        self.load_from(raw, threads, File::open(&self.path))
    }

    // TODO(rusty-bends-overhaul): never replace a private table or accept an invalid readable table.
    fn load_from(
        &self,
        raw: &[u8],
        threads: usize,
        opened: io::Result<File>,
    ) -> Result<(PackedGroups, Times), String> {
        let start = Instant::now();
        if raw.len() as u64 != self.order.len() as u64 * u64::from(self.plan.dim) * 2 {
            return Err("grouped head source length".into());
        }
        // In addition to the checkpoint fingerprint, bind the exact source
        // bytes. This covers edits between the checkpoint's shard samples.
        let mut hash = Sha256::new();
        hash.update(raw);
        let publish = match opened {
            Ok(file) => {
                let packed = self.read(file, hash).map_err(|e| {
                    format!("invalid grouped draft head {}: {e}", self.path.display())
                })?;
                return Ok((
                    packed,
                    Times {
                        hit: true,
                        cache: start.elapsed().as_secs_f64(),
                        ..Times::default()
                    },
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => true,
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => false,
            Err(e) => {
                return Err(format!(
                    "read grouped draft head {}: {e}",
                    self.path.display()
                ))
            }
        };
        let group_start = Instant::now();
        let mut pack_start = group_start;
        let packed = pack_measured(raw, &self.plan, &self.order, threads, || {
            pack_start = Instant::now()
        })?;
        let save_start = Instant::now();
        if publish {
            if let Err(e) = self.publish(&packed, hash) {
                // Read-only model directories support uncached loading as before.
                eprintln!(
                    "could not save grouped draft head {}: {e}",
                    self.path.display()
                );
            }
        }
        Ok((
            packed,
            Times {
                hit: false,
                group: (pack_start - group_start).as_secs_f64(),
                pack: (save_start - pack_start).as_secs_f64(),
                cache: ((group_start - start) + save_start.elapsed()).as_secs_f64(),
            },
        ))
    }

    fn publish(&self, packed: &PackedGroups, mut hash: Sha256) -> io::Result<()> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(self.path.parent().unwrap())?;
        let tmp = self.path.with_extension(format!(
            "{}.{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp)?;
        let save = || -> io::Result<()> {
            for bytes in [
                VERSION.as_slice(),
                &self.key,
                &(packed.used_tiles as u32).to_le_bytes(),
            ]
            .into_iter()
            .chain(packed.parts.iter().map(Vec::as_slice))
            {
                hash.update(bytes);
                file.write_all(bytes)?;
            }
            file.write_all(&hash.finalize())?;
            file.sync_all()?;
            fs::rename(&tmp, &self.path)
        };
        let result = save();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    // TODO(rusty-bends-overhaul): allocate only plan-bounded payloads and return only an exact, fully checked table.
    fn read(&self, mut file: File, mut hash: Sha256) -> io::Result<PackedGroups> {
        let mut header = [0u8; 44];
        file.read_exact(&mut header)?;
        hash.update(&header);
        let used_tiles = u32::from_le_bytes(header[40..].try_into().unwrap()) as usize;
        if &header[..8] != VERSION
            || header[8..40] != self.key
            || used_tiles > self.plan.tiles as usize
            || used_tiles < self.order.len().div_ceil(TILE)
        {
            return Err(io::Error::other("foreign identity, version or tile count"));
        }
        let mut sizes = self.plan.parts().map(|(_, bytes)| bytes);
        sizes[4] = used_tiles as u64 * TILE as u64 * u64::from(self.plan.dim);
        sizes[5] = used_tiles as u64 * 512;
        if file.metadata()?.len() != header.len() as u64 + sizes.iter().sum::<u64>() + 32 {
            return Err(io::Error::other("wrong table length"));
        }
        let mut parts: [Vec<u8>; 6] = Default::default();
        for (dst, size) in parts.iter_mut().zip(sizes) {
            dst.resize(usize::try_from(size).map_err(io::Error::other)?, 0);
            file.read_exact(dst)?;
            hash.update(dst);
        }
        let mut digest = [0u8; 32];
        file.read_exact(&mut digest)?;
        if digest != hash.finalize() {
            return Err(io::Error::other("source or payload checksum mismatch"));
        }
        let mut packed = PackedGroups {
            parts,
            tile_of: vec![u32::MAX; self.order.len()],
            used_tiles,
            largest: 0,
        };
        self.index(&mut packed)?;
        Ok(packed)
    }

    // TODO(rusty-bends-overhaul): the table names contiguous in-bounds group tiles and every token occupies exactly one row.
    fn index(&self, packed: &mut PackedGroups) -> io::Result<()> {
        let [_, _, counts, table, _, meta] = &packed.parts;
        let shape = self.plan.shape;
        let id_at = |row: usize| {
            let at = row / TILE * 512 + 4 * lane(row % TILE);
            i32::from_le_bytes(meta[at..at + 4].try_into().unwrap())
        };
        for row in 0..packed.used_tiles * TILE {
            let id = id_at(row);
            if row < shape.fixed && id != self.order[row] {
                return Err(io::Error::other("fixed token order"));
            }
            if id == -1 {
                continue;
            }
            let slot = packed
                .tile_of
                .get_mut(id as usize)
                .ok_or_else(|| io::Error::other("token index"))?;
            if *slot != u32::MAX {
                return Err(io::Error::other("duplicate token"));
            }
            *slot = (row / TILE) as u32;
        }
        let mut first = shape.fixed / TILE;
        for g in 0..shape.groups {
            let at = entry(g) * 4;
            let word = u32::from_le_bytes(table[at..at + 4].try_into().unwrap());
            let count = (word & ((1 << COUNT_BITS) - 1)) as usize;
            if (word >> COUNT_BITS) as usize != first
                || first + count > packed.used_tiles
                || counts[2 * g..2 * g + 2] != f32_to_bf16_rne(count as f32).to_le_bytes()
            {
                return Err(io::Error::other("invalid group tile interval"));
            }
            let rows = (first * TILE..(first + count) * TILE)
                .filter(|&r| id_at(r) != -1)
                .count();
            if rows.div_ceil(TILE) != count {
                return Err(io::Error::other("empty group tiles"));
            }
            packed.largest = packed.largest.max(rows);
            first += count;
        }
        if first != packed.used_tiles || packed.tile_of.contains(&u32::MAX) {
            return Err(io::Error::other("incomplete table"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{pack_with_threads, GroupShape};
    use super::*;

    fn fixture() -> (GroupsPlan, Vec<i32>, Vec<u8>) {
        let shape = GroupShape {
            groups: 256,
            fixed: 1024,
            recent: 1024,
            listed: 1024,
        };
        let n = 6144;
        let plan = GroupsPlan::new(shape, 256, n).unwrap();
        let raw = (0..n * 256)
            .flat_map(|i| {
                let f = ((i as u32).wrapping_mul(2654435761) >> 20) as f32 / 4096.0 - 0.5;
                f32_to_bf16_rne(f).to_le_bytes()
            })
            .collect();
        (plan, (0..n as i32).rev().collect(), raw)
    }

    fn source(n: u64) -> Sha256 {
        let mut h = Sha256::new();
        h.update_u64(n);
        h
    }

    #[test]
    fn grouped_head_cache_builds_then_reloads_exact_tables_and_tile_map() {
        let dir =
            std::env::temp_dir().join(format!("draft-cache-round-trip-{}", std::process::id()));
        let (plan, order, raw) = fixture();
        let t = Table::new(&dir, source(1), plan, order.clone()).unwrap();
        assert_eq!(
            (t.workers(1), t.workers(2), t.workers(10), t.workers(100)),
            (1, 1, 5, 16)
        );
        let (fresh, timing) = t.load(&raw, 5).unwrap();
        assert!(!timing.hit && t.path.exists());
        assert_eq!(t.workers(10), 1);
        let (loaded, timing) = t.load(&raw, 1).unwrap();
        assert!(timing.hit);
        assert_eq!(fresh, loaded);
        assert_eq!(loaded, pack_with_threads(&raw, &plan, &order, 1).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn private_cache_is_an_uncached_load_and_stays_untouched() {
        let dir = std::env::temp_dir().join(format!("draft-cache-private-{}", std::process::id()));
        let (plan, order, raw) = fixture();
        let table = Table::new(&dir, source(1), plan, order.clone()).unwrap();
        fs::create_dir_all(&dir).unwrap();
        fs::write(&table.path, b"private").unwrap();
        // Inject the open error so the test also works under a privileged UID.
        let denied = Err(io::Error::from(io::ErrorKind::PermissionDenied));
        let (packed, timing) = table.load_from(&raw, 2, denied).unwrap();
        assert!(!timing.hit);
        assert_eq!(packed, pack_with_threads(&raw, &plan, &order, 1).unwrap());
        assert_eq!(fs::read(&table.path).unwrap(), b"private");
        assert!(table.load(&raw, 1).unwrap_err().contains("invalid grouped"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn grouped_head_cache_rejects_damage_foreign_source_and_out_of_range_tiles() {
        let dir = std::env::temp_dir().join(format!("draft-cache-refuse-{}", std::process::id()));
        let (plan, mut order, mut raw) = fixture();
        let t = Table::new(&dir, source(1), plan, order.clone()).unwrap();
        let (mut packed, _) = t.load(&raw, 2).unwrap();
        let other = Table::new(&dir, source(2), plan, order.clone()).unwrap();
        assert_ne!(t.path, other.path);
        fs::copy(&t.path, &other.path).unwrap();
        assert!(other.load(&raw, 1).unwrap_err().contains("foreign"));
        order.swap(1, 2);
        assert_ne!(
            t.path,
            Table::new(&dir, source(1), plan, order).unwrap().path
        );
        raw[0] ^= 1;
        assert!(t.load(&raw, 1).unwrap_err().contains("checksum"));
        raw[0] ^= 1;
        let mut bytes = fs::read(&t.path).unwrap();
        bytes[44] ^= 1;
        fs::write(&t.path, &bytes).unwrap();
        assert!(t.load(&raw, 1).unwrap_err().contains("checksum"));
        fs::write(&t.path, &bytes[..128]).unwrap();
        assert!(t.load(&raw, 1).unwrap_err().contains("length"));
        bytes[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(&t.path, &bytes).unwrap();
        assert!(t.load(&raw, 1).unwrap_err().contains("tile count"));
        // Recompute a valid checksum on a bad table to exercise the
        // independent device bounds check.
        packed.parts[3][..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut hash = Sha256::new();
        hash.update(&raw);
        t.publish(&packed, hash).unwrap();
        assert!(t.load(&raw, 1).unwrap_err().contains("interval"));
        fs::remove_dir_all(dir).unwrap();
    }
}
