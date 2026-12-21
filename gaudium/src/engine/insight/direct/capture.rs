//! The rows a calibrating load keeps for its model's probes.
//!
//! A load that is given a capture file in place of a probes file writes
//! the committed rows of the calibration unit there, step by step, as the
//! shared tap hook sees them. So every Direct engine captures the same way
//! and none has capture code of its own. The owner of the run reads the
//! file between requests. Nothing here talks to a NIC core.
//!
//! Layout (little endian): `GDMCAL01`, u32 unit, u32 values per row; then
//! records of u32 request, u32 rows, u64 reply token of row 0, and the
//! rows as BF16 values.
use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

const MAGIC: &[u8; 8] = b"GDMCAL01";
const HEADER: u64 = 16;
const RECORD: u64 = 16;
/// Most rows of one record: the widest step the taps take.
const MAX_ROWS: u32 = crate::nic::layout::MAX_STEP_ROWS as u32;

fn header(unit: u64, hidden: u64) -> Result<[u8; HEADER as usize], String> {
    let (unit, hidden) = (
        u32::try_from(unit).map_err(|_| "calibration unit out of range")?,
        u32::try_from(hidden).map_err(|_| "calibration row too wide")?,
    );
    let mut h = [0; HEADER as usize];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&unit.to_le_bytes());
    h[12..].copy_from_slice(&hidden.to_le_bytes());
    Ok(h)
}

pub(crate) struct Writer {
    file: File,
    hidden: u64,
    /// Requests that began with a tap, so far.
    requests: u32,
}

impl Writer {
    /// Starts the capture at `path`, private to its owner, or appends to
    /// the one this load already began for exactly this unit and row
    /// width. A file of another shape is refused. The run's owner removes
    /// a stale file before the load.
    pub(crate) fn open(path: &Path, unit: u64, hidden: u64) -> Result<Self, String> {
        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        let want = header(unit, hidden)?;
        let len = file
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        if len == 0 {
            file.write_all(&want)
                .map_err(|e| format!("write {}: {e}", path.display()))?;
        } else {
            let mut found = [0; HEADER as usize];
            file.seek(SeekFrom::Start(0))
                .and_then(|_| file.read_exact(&mut found))
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            if found != want {
                return Err("the calibration capture is for another unit or row width".into());
            }
        }
        Ok(Self {
            file,
            hidden,
            requests: 0,
        })
    }

    pub(crate) fn begin(&mut self) {
        self.requests = self.requests.saturating_add(1);
    }

    /// The committed `rows` of a step's plane, whose rows lie `stride`
    /// bytes apart. Row `i` read reply token `gen_from + i`.
    // TODO(rusty-bends-overhaul): every row copied lies inside the plane
    // that was read, and a record is written whole or not at all.
    pub(crate) fn rows(
        &mut self,
        gen_from: u64,
        plane: &[u8],
        stride: u64,
        rows: &[u32],
    ) -> Result<(), String> {
        let width = self.hidden * 2;
        if self.requests == 0 || rows.is_empty() || rows.len() > MAX_ROWS as usize || stride < width
        {
            return Err("invalid calibration rows".into());
        }
        let mut record = Vec::with_capacity(RECORD as usize + rows.len() * width as usize);
        record.extend_from_slice(&(self.requests - 1).to_le_bytes());
        record.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        record.extend_from_slice(&gen_from.to_le_bytes());
        for &row in rows {
            let start = u64::from(row) * stride;
            let bytes = usize::try_from(start)
                .ok()
                .and_then(|a| plane.get(a..a.checked_add(width as usize)?))
                .ok_or("calibration row outside its plane")?;
            record.extend_from_slice(bytes);
        }
        // One write per record: a reader never sees a torn record's tail
        // as a complete one, because it takes whole records only.
        self.file
            .write_all(&record)
            .map_err(|e| format!("write calibration rows: {e}"))
    }
}

/// The rows of one step.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Record {
    pub request: u32,
    pub gen_from: u64,
    /// `rows * hidden` BF16 values as bytes.
    pub rows: Vec<u8>,
}

pub(crate) struct Reader {
    file: File,
    at: u64,
    pub unit: u64,
    pub hidden: u64,
}

impl Reader {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut h = [0; HEADER as usize];
        file.read_exact(&mut h)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if &h[..8] != MAGIC {
            return Err("not a calibration capture".into());
        }
        let word = |at: usize| u64::from(u32::from_le_bytes([h[at], h[at + 1], h[at + 2], h[at + 3]]));
        let (unit, hidden) = (word(8), word(12));
        if hidden == 0 {
            return Err("empty calibration rows".into());
        }
        Ok(Self {
            file,
            at: HEADER,
            unit,
            hidden,
        })
    }

    /// Every whole record written since the last call.
    // TODO(rusty-bends-overhaul): lengths are capped before any allocation.
    pub(crate) fn take(&mut self) -> Result<Vec<Record>, String> {
        let end = self
            .file
            .metadata()
            .map_err(|e| format!("calibration capture: {e}"))?
            .len();
        let mut out = Vec::new();
        while end.saturating_sub(self.at) >= RECORD {
            let mut head = [0; RECORD as usize];
            self.file
                .seek(SeekFrom::Start(self.at))
                .and_then(|_| self.file.read_exact(&mut head))
                .map_err(|e| format!("read calibration capture: {e}"))?;
            let request = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
            let rows = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
            let gen_from = u64::from_le_bytes(head[8..].try_into().map_err(|_| "bad record")?);
            if rows == 0 || rows > MAX_ROWS {
                return Err("corrupt calibration capture".into());
            }
            let bytes = u64::from(rows) * self.hidden * 2;
            if end - self.at - RECORD < bytes {
                break; // still being written
            }
            let mut data = vec![0; bytes as usize];
            self.file
                .read_exact(&mut data)
                .map_err(|e| format!("read calibration capture: {e}"))?;
            self.at += RECORD + bytes;
            out.push(Record {
                request,
                gen_from,
                rows: data,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("gaudium-cal-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(crate::nic::probes::CAPTURE_NAME)
    }

    #[test]
    fn committed_rows_come_back_by_request_and_reply_token() {
        let path = scratch("rows");
        let mut w = Writer::open(&path, 59, 3).unwrap();
        // a plane of four rows, eight bytes apart, of which six are a row
        let plane: Vec<u8> = (0..32).collect();
        assert!(w.rows(0, &plane, 8, &[0]).is_err(), "no request began");
        w.begin();
        w.rows(0, &plane, 8, &[0, 2]).unwrap();
        w.begin();
        w.rows(5, &plane, 8, &[3]).unwrap();
        assert!(w.rows(6, &plane, 8, &[4]).is_err(), "a row past the plane");
        assert!(w.rows(6, &plane, 4, &[0]).is_err(), "rows closer than their width");
        assert!(w.rows(6, &plane, 8, &[]).is_err());
        let mut r = Reader::open(&path).unwrap();
        assert_eq!((r.unit, r.hidden), (59, 3));
        let got = r.take().unwrap();
        assert_eq!(
            got,
            vec![
                Record { request: 0, gen_from: 0, rows: vec![0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 20, 21] },
                Record { request: 1, gen_from: 5, rows: vec![24, 25, 26, 27, 28, 29] },
            ]
        );
        assert!(r.take().unwrap().is_empty());
        w.rows(6, &plane, 8, &[1]).unwrap();
        assert_eq!(r.take().unwrap().len(), 1);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_capture_of_another_run_is_refused_and_a_torn_record_waits() {
        let path = scratch("other");
        drop(Writer::open(&path, 59, 3).unwrap());
        assert!(Writer::open(&path, 58, 3).is_err());
        assert!(Writer::open(&path, 59, 4).is_err());
        assert!(Writer::open(&path, 59, 3).is_ok(), "the same load may bind again");
        assert!(Writer::open(&path.with_file_name("no-such-dir/x"), 59, 3).is_err());
        // a record whose rows are not all there yet is not handed out
        let mut torn = OpenOptions::new().append(true).open(&path).unwrap();
        let mut head = Vec::new();
        head.extend_from_slice(&0u32.to_le_bytes());
        head.extend_from_slice(&2u32.to_le_bytes());
        head.extend_from_slice(&0u64.to_le_bytes());
        head.extend_from_slice(&[7; 6]);
        torn.write_all(&head).unwrap();
        let mut r = Reader::open(&path).unwrap();
        assert!(r.take().unwrap().is_empty());
        torn.write_all(&[8; 6]).unwrap();
        assert_eq!(r.take().unwrap()[0].rows.len(), 12);
        // a foreign file is no capture
        std::fs::write(&path, b"something else..").unwrap();
        assert!(Reader::open(&path).is_err());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
