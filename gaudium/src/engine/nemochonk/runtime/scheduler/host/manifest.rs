//! A single directory for the RAM state and the first bytes of the checksummed
//! file payload. Ordered lengths define disjoint slices without trusting offsets.
use super::*;
use std::sync::atomic::AtomicU64;

pub(super) fn new_epoch() -> u64 {
    static NEXT: std::sync::LazyLock<AtomicU64> = std::sync::LazyLock::new(|| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        AtomicU64::new(now.max(1))
    });
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    pub epoch: u64,
    pub sizes: Vec<u64>,
    pub total: u64,
    pub rows: u64,
}

impl Layout {
    pub(super) fn header_size(ranks: usize) -> usize {
        56 + 8 * ranks
    }

    pub(super) fn encode(&self, tokens: &[i32], valid: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::header_size(self.sizes.len()));
        bytes.extend(token_hash(tokens));
        for n in [valid as u64, self.epoch, self.rows]
            .iter()
            .chain(&self.sizes)
        {
            bytes.extend(n.to_le_bytes());
        }
        bytes
    }

    // TODO(rusty-bends-overhaul): every nonempty rank slice fits the checked total and the manifest names exactly this prefix.
    pub(super) fn decode(
        header: &[u8],
        tokens: &[i32],
        ranks: usize,
    ) -> Result<(usize, Self), String> {
        Self::decode_key(header, tokens.len(), token_hash(tokens), ranks)
    }

    pub(super) fn decode_key(
        header: &[u8],
        len: usize,
        hash: [u8; 32],
        ranks: usize,
    ) -> Result<(usize, Self), String> {
        if ranks == 0 || header.len() != Self::header_size(ranks) || header[..32] != hash {
            return Err("invalid prefix manifest".into());
        }
        let mut words = header[32..]
            .chunks_exact(8)
            .map(|s| u64::from_le_bytes(s.try_into().unwrap()));
        let valid = words.next().unwrap();
        let epoch = words.next().unwrap();
        let rows = words.next().unwrap();
        let sizes: Vec<_> = words.collect();
        let total = sizes
            .iter()
            .try_fold(0u64, |a, &n| a.checked_add(n))
            .ok_or("prefix size overflow")?;
        if epoch == 0 || valid >= len as u64 || sizes.contains(&0) || rows > total {
            return Err("inconsistent stage prefix directory".into());
        }
        Ok((
            valid as usize,
            Self {
                epoch,
                sizes,
                total,
                rows,
            },
        ))
    }
}

pub(super) fn directory(
    store: &HostCache,
    id: u64,
    tokens: &[i32],
    ranks: usize,
) -> Result<(usize, Layout), String> {
    let mut dir = vec![0; Layout::header_size(ranks)];
    store.copy_out(id, tokens, &[], 1, None, 0, &mut dir)?;
    let result = Layout::decode(&dir, tokens, ranks)?;
    if result.1.total > store.bytes_of(id) {
        return Err("stage extents exceed snapshot".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_requires_the_whole_rank_set_and_exact_prefix() {
        let layout = Layout {
            epoch: new_epoch(),
            sizes: vec![4, 12, 32, 16],
            total: 64,
            rows: 48,
        };
        assert_ne!(layout.epoch, new_epoch());
        let tokens = [15, 23, 8];
        let header = layout.encode(&tokens, 2);
        let decode = |bytes: &[u8]| Layout::decode(bytes, &tokens, 4);
        assert_eq!(decode(&header).unwrap(), (2, layout));
        assert!(Layout::decode(&header, &[15, 23, 9], 4).is_err());
        assert!(Layout::decode(&header, &tokens, 3).is_err());
        assert!(decode(&header[..header.len() - 1]).is_err());
        for (offset, word) in [(32, 3), (40, 0), (48, 65), (56, 0), (64, u64::MAX)] {
            let mut bad = header.clone();
            bad[offset..offset + 8].copy_from_slice(&word.to_le_bytes());
            assert!(decode(&bad).is_err());
        }
    }

    #[test]
    fn stale_epoch_rank_or_sequence_cannot_acknowledge_a_snapshot() {
        for (seq, epoch, rank) in [(1, 7, 0), (0, 8, 0), (0, 7, 1)] {
            let (tx, rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let Microbatch::Host { reply, .. } = rx.recv().unwrap() else {
                    panic!()
                };
                reply
                    .send(WorkerReply::Prefix {
                        step_seq: seq,
                        epoch,
                        rank,
                        data: PrefixData {
                            total: 1,
                            rows_bytes: 0,
                            bytes: vec![1],
                        },
                    })
                    .unwrap();
            });
            let mut next = 0;
            let mut link = Link {
                stages: &[tx],
                next: &mut next,
                lane: 0,
            };
            assert!(link
                .exchange(0, 7, 16, 0, PrefixOp::Read { offset: 0 })
                .is_err());
            worker.join().unwrap();
        }
    }
}
