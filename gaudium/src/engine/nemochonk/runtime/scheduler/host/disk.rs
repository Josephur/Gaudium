//! Disk files carry the stage images in rank order. Their sizes come from
//! the destination workers, never from untrusted file offsets.
use super::*;
use std::io::Read;

pub(super) enum Candidate<'a> {
    Flushing(&'a Lease),
    Ram {
        id: u64,
        pos: usize,
    },
    Stream {
        reader: crate::prompt_store::VerifiedReader,
        layout: Layout,
        pos: usize,
    },
}

impl Host {
    // TODO(rusty-bends-overhaul): only shifted inputs wholly inside this text prefix are persisted.
    pub(super) fn file_valid(&self, pos: usize) -> usize {
        if self.mtp {
            pos - 1
        } else {
            0
        }
    }

    // TODO(rusty-bends-overhaul): only complete READ tiles strictly before the end are saved. The shifted suffix is never persisted.
    pub(in super::super) fn save_row(&self, len: usize) -> Option<usize> {
        use crate::prompt_store::SaveAt;
        let last = len.checked_sub(1)?;
        let upper = match self.disk.as_ref()?.save_at()? {
            SaveAt::Last => last,
            SaveAt::Row(row) if row <= last as u64 => row as usize,
            SaveAt::Row(_) => return None,
        };
        let tile = self.tile as usize;
        let pos = upper / tile * tile;
        (pos != 0).then_some(pos)
    }

    // TODO(rusty-bends-overhaul): the optional RAM anchor also leaves at least one live prompt token.
    pub(in super::super) fn anchor(&self, len: usize, boundaries: bool) -> Option<usize> {
        self.save_row(len).or_else(|| {
            let tile = self.tile as usize;
            let pos = len.saturating_sub(1) / tile * tile;
            (boundaries && self.shared.is_some() && pos > 0).then_some(pos)
        })
    }

    // TODO(rusty-bends-overhaul): only keyed text files with matching destination extents enter the verified reader.
    pub(super) fn page_in(
        &self,
        link: &mut Link<'_>,
        store: &mut HostCache,
        job: &LaneJob,
        above: usize,
        limit: &mut usize,
        keep_ram: bool,
    ) -> Result<Option<Candidate<'static>>, String> {
        let Some(disk) = &self.disk else {
            return Ok(None);
        };
        if store.snapshot_staging(STAGING).is_none() || job.cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(saved) = disk.find(&job.prompt[..*limit], above as u64, self.tile) else {
            return Ok(None);
        };
        let pos = saved.rows as usize;
        *limit = pos;
        let valid = self.file_valid(pos);
        let ranks = link.stages.len();
        let size = Layout::header_size(ranks);
        let [bytes, extra] = saved.body();
        if extra != 0 || bytes <= size as u64 {
            return Ok(None);
        }
        if saved.other_build {
            crate::engine::direct_files::warn_other_build();
        }
        let Ok(mut reader) = saved.reader(bytes) else {
            return Ok(None);
        };
        let mut header = vec![0; size];
        if reader.read_exact(&mut header).is_err() {
            return Ok(None);
        }
        let Ok((shifted, layout)) = Layout::decode(&header, &job.prompt[..pos], ranks) else {
            return Ok(None);
        };
        // TODO(rusty-bends-overhaul): verify the complete directory against all destinations before uploading the first byte.
        if shifted != valid
            || layout.total != bytes - size as u64
            || link
                .measure(layout.epoch, pos, valid, PrefixOp::Layout)?
                .as_ref()
                != Some(&layout)
        {
            return Ok(None);
        }
        // Never evict a valid shorter match to validate an untrusted file.
        if self.shared.is_none() || keep_ram {
            return Ok(Some(Candidate::Stream {
                reader,
                layout,
                pos,
            }));
        }
        let id = layout.capture(
            store,
            self.id,
            &job.prompt[..pos],
            valid,
            &job.cancel,
            |_, dst| {
                for block in dst.chunks_mut(crate::prompt_store::BLOCK) {
                    if job.cancel.load(Ordering::Relaxed) || reader.read_exact(block).is_err() {
                        return Ok(false);
                    }
                }
                Ok(true)
            },
        )?;
        Ok(id.map(|id| Candidate::Ram { id, pos }))
    }
}
