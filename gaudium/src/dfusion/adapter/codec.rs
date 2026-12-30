//! The bytes of an adapter in a checkpoint: lengths, checksums and the checks on reading.

use std::mem::size_of;

use super::features::validate_rank;
use super::{
    Adapter, CAL_DIM, CAND_DIM, CHECKPOINT_HEADER_LEN, CHECKPOINT_MAGIC, CHECKPOINT_VERSION,
    CTX_DIM, FLAG_HAS_OPTIMIZER, MAX_GRAD_NORM, MAX_WEIGHT_ABS,
};

impl Adapter {
    /// Encodes the adapter into deterministic portable little-endian bytes.
    ///
    /// Pass `optimizer = false` for a compact inference-only export (weights and
    /// metadata only, no Adam moments or step counters) or `true` for a full
    /// bit-exact resumable training checkpoint.
    pub(crate) fn encode(&self, optimizer: bool) -> Vec<u8> {
        let total_len = encoded_byte_len(self.rank, optimizer)
            .expect("valid adapter rank cannot overflow encoded length");
        let mut out = Vec::with_capacity(total_len);

        let flags = if optimizer { FLAG_HAS_OPTIMIZER } else { 0 };
        out.extend_from_slice(&CHECKPOINT_MAGIC);
        out.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        out.push(flags);
        out.push(0_u8); // reserved
        out.extend_from_slice(&(self.rank as u16).to_le_bytes());
        out.extend_from_slice(&(CTX_DIM as u16).to_le_bytes());
        out.extend_from_slice(&(CAND_DIM as u16).to_le_bytes());
        out.extend_from_slice(&(CAL_DIM as u16).to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.next_lane_id.to_le_bytes());
        out.extend_from_slice(&(if optimizer { self.steps } else { 0 }).to_le_bytes());
        out.extend_from_slice(&0_u64.to_le_bytes()); // checksum placeholder

        write_f32_slice(&mut out, &self.cal_w);
        write_f32_slice(&mut out, &self.u);
        write_f32_slice(&mut out, &self.v);

        if optimizer && !self.has_optimizer() {
            // A never-started optimizer serializes as the all-zero state.
            out.resize(total_len, 0);
        } else if optimizer {
            out.extend_from_slice(&self.cal_step.to_le_bytes());
            write_f32_slice(&mut out, &self.cal_m);
            write_f32_slice(&mut out, &self.cal_v);
            write_u16_slice(&mut out, &self.u_steps);
            write_u16_slice(&mut out, &self.v_steps);
            write_f32_slice(&mut out, &self.u_m);
            write_f32_slice(&mut out, &self.u_v);
            write_f32_slice(&mut out, &self.v_m);
            write_f32_slice(&mut out, &self.v_v);
        }

        let checksum = checkpoint_crc64(&out);
        out[40..48].copy_from_slice(&checksum.to_le_bytes());
        debug_assert_eq!(out.len(), total_len);
        out
    }

    /// Decodes an adapter from portable bytes, rejecting any malformed,
    /// truncated, trailing-garbage, corrupted, out-of-bounds, or non-finite
    /// payload **before** performing any heap allocations.
    ///
    /// Inference-only payloads keep only the weights and shape metadata.
    /// They carry no heap allocation for optimizer moments or clocks.
    // TODO(rusty-bends-overhaul): prove decode validates header bounds, exact length, CRC-64, and finiteness before any heap allocation
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < CHECKPOINT_HEADER_LEN {
            return Err(format!(
                "checkpoint too short: {} bytes (minimum {})",
                bytes.len(),
                CHECKPOINT_HEADER_LEN
            ));
        }

        let mut hdr = ByteReader::new(bytes);
        let magic = hdr.read_array::<4>()?;
        if magic != CHECKPOINT_MAGIC {
            return Err("invalid checkpoint magic".to_string());
        }
        let version = hdr.read_u16()?;
        if version != CHECKPOINT_VERSION {
            return Err(format!("unsupported checkpoint version {version}"));
        }
        let flags = hdr.read_u8()?;
        if (flags & !FLAG_HAS_OPTIMIZER) != 0 {
            return Err(format!("unsupported checkpoint flags 0x{flags:02x}"));
        }
        let has_optimizer = (flags & FLAG_HAS_OPTIMIZER) != 0;
        let reserved = hdr.read_u8()?;
        if reserved != 0 {
            return Err(format!(
                "non-zero checkpoint reserved byte 0x{reserved:02x}"
            ));
        }

        let rank = hdr.read_u16()? as usize;
        validate_rank(rank)?;

        let ctx_dim = hdr.read_u16()? as usize;
        if ctx_dim != CTX_DIM {
            return Err(format!(
                "checkpoint context dimension {ctx_dim} does not match expected {CTX_DIM}"
            ));
        }
        let cand_dim = hdr.read_u16()? as usize;
        if cand_dim != CAND_DIM {
            return Err(format!(
                "checkpoint candidate dimension {cand_dim} does not match expected {CAND_DIM}"
            ));
        }
        let cal_dim = hdr.read_u16()? as usize;
        if cal_dim != CAL_DIM {
            return Err(format!(
                "checkpoint calibration dimension {cal_dim} does not match expected {CAL_DIM}"
            ));
        }

        let seed = hdr.read_u64()?;
        let next_lane_id = hdr.read_u64()?;
        if next_lane_id < rank as u64 {
            return Err(format!(
                "checkpoint next_lane_id {next_lane_id} is smaller than rank {rank}"
            ));
        }
        let steps = hdr.read_u64()?;
        let stored_checksum = hdr.read_u64()?;

        let expected_len = encoded_byte_len(rank, has_optimizer)?;
        if bytes.len() != expected_len {
            return Err(format!(
                "checkpoint length mismatch: got {} bytes, expected {expected_len}",
                bytes.len()
            ));
        }

        let computed_checksum = checkpoint_crc64(bytes);
        if computed_checksum != stored_checksum {
            return Err("checkpoint CRC-64 checksum mismatch".to_string());
        }

        // Pre-validate every float and step counter directly from `bytes`
        // BEFORE performing any heap allocation.
        let u_len = CTX_DIM * rank;
        let v_len = CAND_DIM * rank;
        let mut scan = ByteReader::new(&bytes[CHECKPOINT_HEADER_LEN..]);

        validate_f32_stream(&mut scan, CAL_DIM, FloatConstraint::Weight, "cal_w")?;
        validate_f32_stream(&mut scan, u_len, FloatConstraint::Weight, "u")?;
        validate_f32_stream(&mut scan, v_len, FloatConstraint::Weight, "v")?;

        if has_optimizer {
            let cal_step = scan.read_u64()?;
            if cal_step > steps {
                return Err(format!(
                    "checkpoint cal_step {cal_step} exceeds total steps {steps}"
                ));
            }
            validate_f32_stream(&mut scan, CAL_DIM, FloatConstraint::Finite, "cal_m")?;
            validate_f32_stream(
                &mut scan,
                CAL_DIM,
                FloatConstraint::NonNegativeFinite,
                "cal_v",
            )?;
            validate_u16_le(&mut scan, u_len, steps, "u_steps")?;
            validate_u16_le(&mut scan, v_len, steps, "v_steps")?;
            validate_f32_stream(&mut scan, u_len, FloatConstraint::Finite, "u_m")?;
            validate_f32_stream(&mut scan, u_len, FloatConstraint::NonNegativeFinite, "u_v")?;
            validate_f32_stream(&mut scan, v_len, FloatConstraint::Finite, "v_m")?;
            validate_f32_stream(&mut scan, v_len, FloatConstraint::NonNegativeFinite, "v_v")?;
        }
        if scan.remaining() != 0 {
            return Err("checkpoint internal length accounting mismatch".to_string());
        }

        // All bounds, checksums, and float constraints verified: allocate exact buffers.
        let mut reader = ByteReader::new(&bytes[CHECKPOINT_HEADER_LEN..]);
        let mut cal_w = [0.0_f32; CAL_DIM];
        reader.read_f32_into(&mut cal_w)?;
        let u = reader.read_f32_vec(u_len)?;
        let v = reader.read_f32_vec(v_len)?;

        let (cal_step, cal_m, cal_v, u_steps, v_steps, u_m, u_v, v_m, v_v) = if has_optimizer {
            let cal_step = reader.read_u64()?;
            let mut cal_m = [0.0_f32; CAL_DIM];
            let mut cal_v = [0.0_f32; CAL_DIM];
            reader.read_f32_into(&mut cal_m)?;
            reader.read_f32_into(&mut cal_v)?;
            let u_steps = reader.read_u16_vec(u_len)?;
            let v_steps = reader.read_u16_vec(v_len)?;
            let u_m = reader.read_f32_vec(u_len)?;
            let u_v = reader.read_f32_vec(u_len)?;
            let v_m = reader.read_f32_vec(v_len)?;
            let v_v = reader.read_f32_vec(v_len)?;
            (cal_step, cal_m, cal_v, u_steps, v_steps, u_m, u_v, v_m, v_v)
        } else {
            (
                0_u64,
                [0.0_f32; CAL_DIM],
                [0.0_f32; CAL_DIM],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        Ok(Self {
            rank,
            seed,
            next_lane_id,
            steps,
            u,
            u_m,
            u_v,
            v,
            v_m,
            v_v,
            u_steps,
            v_steps,
            cal_w,
            cal_m,
            cal_v,
            cal_step,
        })
    }
}

pub(super) fn encoded_byte_len(rank: usize, optimizer: bool) -> Result<usize, String> {
    validate_rank(rank)?;
    let u_elems = CTX_DIM
        .checked_mul(rank)
        .ok_or_else(|| "encoded context factor length overflow".to_string())?;
    let v_elems = CAND_DIM
        .checked_mul(rank)
        .ok_or_else(|| "encoded candidate factor length overflow".to_string())?;
    let weight_elems = CAL_DIM
        .checked_add(u_elems)
        .and_then(|n| n.checked_add(v_elems))
        .ok_or_else(|| "encoded weight element count overflow".to_string())?;
    let weight_bytes = weight_elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| "encoded weight byte count overflow".to_string())?;

    let mut total = CHECKPOINT_HEADER_LEN
        .checked_add(weight_bytes)
        .ok_or_else(|| "encoded total byte count overflow".to_string())?;

    if optimizer {
        let moment_bytes = weight_bytes
            .checked_mul(2)
            .ok_or_else(|| "encoded moment byte count overflow".to_string())?;
        let step_elems = u_elems
            .checked_add(v_elems)
            .ok_or_else(|| "encoded step counter count overflow".to_string())?;
        let step_bytes = step_elems
            .checked_mul(size_of::<u16>())
            .and_then(|n| n.checked_add(size_of::<u64>())) // dense calibration clock
            .ok_or_else(|| "encoded step counter byte count overflow".to_string())?;
        total = total
            .checked_add(moment_bytes)
            .and_then(|n| n.checked_add(step_bytes))
            .ok_or_else(|| "encoded optimizer checkpoint byte count overflow".to_string())?;
    }

    Ok(total)
}

fn write_f32_slice(out: &mut Vec<u8>, values: &[f32]) {
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_u16_slice(out: &mut Vec<u8>, values: &[u16]) {
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

const CRC64_TABLE: [u64; 256] = make_crc64_table();

const fn make_crc64_table() -> [u64; 256] {
    // Standard CRC-64/XZ (ECMA-182 reflected polynomial).
    const POLY: u64 = 0xc96c_5795_d787_0f42;
    let mut table = [0_u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u64;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

fn crc64_update(mut crc: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        let idx = ((crc ^ (b as u64)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC64_TABLE[idx];
    }
    crc
}

pub(super) fn checkpoint_crc64(bytes: &[u8]) -> u64 {
    // Hash header prefix [0..40) and entire payload [48..), skipping the checksum slot [40..48).
    let mut crc = !0_u64;
    crc = crc64_update(crc, &bytes[..40]);
    crc = crc64_update(crc, &bytes[CHECKPOINT_HEADER_LEN..]);
    !crc
}

#[derive(Clone, Copy)]
enum FloatConstraint {
    Weight,
    Finite,
    NonNegativeFinite,
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or_else(|| "checkpoint read offset overflow".to_string())?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| "unexpected end of checkpoint".to_string())?;
        self.pos = end;
        let mut out = [0_u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_f32_into(&mut self, dst: &mut [f32]) -> Result<(), String> {
        for slot in dst {
            *slot = self.read_f32()?;
        }
        Ok(())
    }

    fn read_f32_vec(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0_f32; len];
        self.read_f32_into(&mut out)?;
        Ok(out)
    }

    fn read_u16_vec(&mut self, len: usize) -> Result<Vec<u16>, String> {
        let mut out = vec![0_u16; len];
        for slot in &mut out {
            *slot = self.read_u16()?;
        }
        Ok(out)
    }
}

fn validate_f32_stream(
    reader: &mut ByteReader<'_>,
    count: usize,
    constraint: FloatConstraint,
    label: &str,
) -> Result<(), String> {
    for idx in 0..count {
        let val = reader.read_f32()?;
        let ok = match constraint {
            FloatConstraint::Weight => val.is_finite() && val.abs() <= MAX_WEIGHT_ABS,
            FloatConstraint::Finite => val.is_finite() && val.abs() <= MAX_GRAD_NORM,
            FloatConstraint::NonNegativeFinite => {
                (0.0..=MAX_GRAD_NORM * MAX_GRAD_NORM).contains(&val)
            }
        };
        if !ok {
            return Err(format!(
                "invalid float in checkpoint field {label}[{idx}]: {val}"
            ));
        }
    }
    Ok(())
}

fn validate_u16_le(
    reader: &mut ByteReader<'_>,
    count: usize,
    max_val: u64,
    label: &str,
) -> Result<(), String> {
    for idx in 0..count {
        let val = u64::from(reader.read_u16()?);
        if val > max_val {
            return Err(format!(
                "checkpoint field {label}[{idx}] = {val} exceeds total steps {max_val}"
            ));
        }
    }
    Ok(())
}
