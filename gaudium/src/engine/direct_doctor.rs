//! `--doctor --on-card <kernel_dir>`: one small calculation on the card, without a model, checked bit for bit.
//!
//! It opens the card as every Direct engine does and does what each token of a reply does, once and small: the
//! matrix engines multiply BF16 rows with two blocks of a matrix into FP32 scores, and behind them one of the
//! engine's own kernels on the TPC cores rounds the scores to BF16 and picks the largest of each row. All scores
//! are whole numbers that FP32 holds exactly, so there is one right answer and no tolerance.
//!
//! It shows that the driver, the stock firmware, the one compiled kernel it uses, card memory and copies both ways work
//! together. It says nothing about speed, about all of the card's memory, about the links to other cards or
//! about whether a model fits.
use super::{
    direct_abi::{TableKernel, TableTexts},
    direct_close::both,
    direct_dense::f32_nk,
    direct_f32_rows::{self, Readout},
    direct_hbm::on_its_card,
    direct_owner,
};
use crate::{fp8::f32_to_bf16_rne, live_report::LiveReporter};
use g2cf_exec::{
    arena::{Arena, Span},
    packets::dag::{Node, Operation},
    runtime::dag::DagSession,
};
use std::{path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const ROWS: u32 = 256;
const WIDTH: u32 = 256;
/// Columns of a block of the matrix, and of the whole of it.
const BLOCK: u32 = 512;
const COLUMNS: u32 = 1024;
const ALIGN: u64 = 4096;

static KERNELS: [TableKernel; 1] = [TableKernel {
    file: direct_f32_rows::FILE,
    pin: direct_f32_rows::PIN,
    operands: direct_f32_rows::OPS,
    scalars: direct_f32_rows::SPEC.scalar_words,
    validate: direct_f32_rows::SPEC.validate,
}];

/// The question and its answer.
struct Question {
    rows: Vec<i32>,
    matrix: Vec<i32>,
    scores: Vec<i32>,
    best: Vec<i32>,
}

/// Whole numbers of -8 to 7, another set for each `seed`, and their products. No sum passes 2^14, so FP32 holds
/// every one of them exactly, in whatever order the card adds.
fn question(seed: u64) -> Question {
    let mut state = seed;
    let mut numbers = |n: u32| -> Vec<i32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (state >> 60) as i32 - 8
            })
            .collect()
    };
    let (rows, matrix) = (numbers(ROWS * WIDTH), numbers(COLUMNS * WIDTH));
    let mut scores = Vec::with_capacity((ROWS * COLUMNS) as usize);
    for row in rows.chunks_exact(WIDTH as usize) {
        scores.extend(matrix.chunks_exact(WIDTH as usize).map(|column| row.iter().zip(column).map(|(a, b)| a * b).sum::<i32>()));
    }
    // (the first of equal largest scores)
    let first = |row: &[i32]| (0..row.len()).rev().max_by_key(|&i| row[i]).unwrap_or(0) as i32;
    let best = scores.chunks_exact(COLUMNS as usize).map(first).collect();
    Question { rows, matrix, scores, best }
}

fn bf16(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|&v| f32_to_bf16_rne(v as f32).to_le_bytes()).collect()
}

/// The FP32 scores as the card lays them out: block after block, each with all rows.
fn plane(scores: &[i32]) -> Vec<u8> {
    let (columns, block) = (COLUMNS as usize, BLOCK as usize);
    (0..columns / block)
        .flat_map(|b| scores.chunks_exact(columns).flat_map(move |row| &row[b * block..(b + 1) * block]))
        .flat_map(|&v| (v as f32).to_le_bytes())
        .collect()
}

fn readout() -> Result<Readout> {
    Ok(Readout::of(COLUMNS, BLOCK, ROWS).ok_or("the kernel does not take this readout")?)
}

/// The buffers: the rows, the matrix, the FP32 scores block by block, the BF16 scores and the largest ones.
fn sizes(of: Readout) -> [u64; 5] {
    let (rows, width, columns) = (u64::from(ROWS), u64::from(WIDTH), u64::from(COLUMNS));
    [rows * width * 2, columns * width * 2, rows * columns * 4, rows * columns * 2, of.best_bytes()]
}

/// The two products, each with its block of the matrix and of the scores.
fn products([rows, matrix, scores, ..]: [Span; 5]) -> Result<Vec<Node>> {
    let blocks = COLUMNS / BLOCK;
    let (from, to) = (matrix.bytes() / u64::from(blocks), scores.bytes() / u64::from(blocks));
    (0..u64::from(blocks))
        .map(|i| {
            let spans = [rows, matrix.subspan(i * from, from)?, scores.subspan(i * to, to)?];
            Ok(Node { op: Operation::Fp32(f32_nk(ROWS, WIDTH, BLOCK, spans)?), after: vec![] })
        })
        .collect()
}

/// Opens the card, calculates and closes it again. What it prints is what the check has shown.
pub fn run(kernels: &Path) -> std::result::Result<(), String> {
    // (what can be refused without the card is refused before it)
    let of = readout().map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&KERNELS, kernels).map_err(|e| format!("{e}. Compile the kernels of this version first: make -C kernels"))?;
    let need = sizes(of).iter().map(|b| b.next_multiple_of(ALIGN)).sum::<u64>();
    // (the grant outlives the session, and the reporter its close)
    let (_exclusive, lease) = direct_owner::acquire(None)?;
    let live = LiveReporter::for_active_device(Path::new("doctor"));
    live.set_phase("loading", "doctor's card check");
    let config = direct_owner::stock_config(need)?;
    let begun = Instant::now();
    let mut session = DagSession::open_stock_sram(config).map_err(|e| format!("open the card: {e}"))?;
    let opened = begun.elapsed();
    let ran = on_its_card(()).map_err(Into::into).and_then(|()| {
        lease.before_program()?;
        live.set_phase("prefill", "doctor's card check");
        calculate(&mut session, &texts, of, need)
    });
    let closed = session.close().map_err(|e| format!("close the card: {e}"));
    live.set_phase("idle", "closed");
    both(ran, closed).map_err(|e| e.to_string())?;
    println!(
        "  [PASS] card: opened in {:.1} s, {ROWS} x {COLUMNS} FP32 scores of the matrix engines, their BF16 rounding and the largest of each row from the TPC cores equal the host's bit for bit, closed",
        opened.as_secs_f64()
    );
    Ok(())
}

fn calculate(session: &mut DagSession, texts: &TableTexts, of: Readout, need: u64) -> Result<()> {
    let kernels = texts.stage(session)?;
    let buffer = session.alloc_hbm_aligned(need, ALIGN)?;
    let mut arena = Arena::hbm(buffer.address(), buffer.bytes())?;
    let [rows, matrix, scores, rounded, best] = sizes(of).map(|bytes| arena.persistent(bytes, ALIGN));
    let spans = [rows?, matrix?, scores?, rounded?, best?];
    let at = |span: Span| span.address() - buffer.address();
    let program = session.prepare(|b| {
        let mut nodes = products(spans)?;
        let shapes = of.shapes();
        let views = [(spans[2], &shapes[0][..]), (spans[3], &shapes[1][..]), (spans[4], &shapes[2][..])];
        let pick = kernels.launch(b, 0, &views, &of.scalars(), of.space())?;
        nodes.push(Node { op: Operation::Tpc(pick), after: (0..nodes.len()).collect() });
        Ok(nodes)
    })?;
    // twice with other numbers: what the first round left in memory cannot pass for the second answer
    for seed in [1, 2] {
        let q = question(seed);
        session.upload_range(buffer, at(spans[0]), &bf16(&q.rows))?;
        session.upload_range(buffer, at(spans[1]), &bf16(&q.matrix))?;
        session.run(&program)?;
        let [scores, rounded, best] = [spans[2], spans[3], spans[4]].map(|s| session.download_range(buffer, at(s), s.bytes()));
        judge(&q, of, [&scores?, &rounded?, &best?])?;
    }
    Ok(session.release(program)?)
}

/// Refuses an answer that is not the host's, with the first place where they differ: the FP32 scores of the matrix
/// engines, then what the kernel made of them.
fn judge(q: &Question, of: Readout, [scores, rounded, best]: [&[u8]; 3]) -> Result<()> {
    let (rows, columns, block) = (ROWS as usize, COLUMNS as usize, BLOCK as usize);
    same("FP32 scores of the matrix engines", scores, &plane(&q.scores), 4, |i| (i / block % rows, i / (block * rows) * block + i % block))?;
    same("BF16 scores of the TPC cores", rounded, &bf16(&q.scores), 2, |i| (i / columns, i % columns))?;
    let picked = direct_f32_rows::tokens(of, best)?;
    match (0..q.best.len()).find(|&r| picked[r] != q.best[r]) {
        Some(r) => Err(format!("the largest score of row {r} was found in column {}, not {}", picked[r], q.best[r]).into()),
        None => Ok(()),
    }
}

/// Compares numbers of `size` bytes. `place`: the row and the column of a number.
fn same(what: &str, got: &[u8], want: &[u8], size: usize, place: impl Fn(usize) -> (usize, usize)) -> Result<()> {
    if got.len() != want.len() {
        return Err(format!("{} bytes of {what}, not {}", got.len(), want.len()).into());
    }
    let wrong: Vec<usize> = (0..want.len() / size).filter(|i| got[size * i..size * (i + 1)] != want[size * i..size * (i + 1)]).collect();
    let Some(&i) = wrong.first() else { return Ok(()) };
    let bits = |b: &[u8]| b[size * i..size * (i + 1)].iter().rev().map(|x| format!("{x:02x}")).collect::<String>();
    let (row, column) = place(i);
    Err(format!("{} of {} {what} are wrong, the first in row {row}, column {column}: 0x{}, not 0x{}", wrong.len(), want.len() / size, bits(got), bits(want)).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_answer_is_exact_and_not_the_same_twice() {
        let [a, b] = [1, 2].map(question);
        assert_ne!(a.scores, b.scores);
        for q in [&a, &b] {
            assert!(q.rows.iter().chain(&q.matrix).all(|v| (-8..8).contains(v)));
            // (FP32 holds every whole number up to 2^24, also each partial sum)
            assert!(q.scores.iter().all(|s| s.abs() <= 64 * WIDTH as i32));
            for (row, &best) in q.scores.chunks_exact(COLUMNS as usize).zip(&q.best) {
                let top = row.iter().max().unwrap();
                assert_eq!(row.iter().position(|s| s == top), Some(best as usize));
            }
        }
    }

    #[test]
    fn the_products_and_the_kernel_take_these_shapes() {
        let of = readout().unwrap();
        let mut arena = Arena::hbm(0x1001_6000_8000_0000, 64 << 20).unwrap();
        let spans = sizes(of).map(|bytes| arena.persistent(bytes, ALIGN).unwrap());
        assert_eq!(products(spans).unwrap().len(), 2);
        let views: Vec<_> = spans[2..].iter().zip(of.shapes()).map(|(&s, dims)| g2cf_exec::tpc::Tensor::dense(s, &dims).unwrap()).collect();
        (KERNELS[0].validate)(&views, &of.scalars(), &of.space()).unwrap();
    }

    #[test]
    fn a_wrong_bit_is_told_with_its_place() {
        let (of, q) = (readout().unwrap(), question(1));
        let (scores, rounded) = (plane(&q.scores), bf16(&q.scores));
        let told = |scores: &[u8], rounded: &[u8], best: &[u8]| judge(&q, of, [scores, rounded, best]).map_err(|e| e.to_string());
        // (three planes of 64 words a block: the largest scores, their places, the largest exponents)
        let mut best = Vec::new();
        for block in q.scores.chunks_exact(BLOCK as usize) {
            let top = |lane: usize| (0..BLOCK as usize / 64).rev().max_by_key(|&v| block[64 * v + lane]).unwrap();
            best.extend((0..64).flat_map(|lane| (block[64 * top(lane) + lane] as f32).to_le_bytes()));
            best.extend((0..64).flat_map(|lane| (top(lane) as i32).to_le_bytes()));
            best.extend([0; 256]);
        }
        told(&scores, &rounded, &best).unwrap();

        let mut wrong = rounded.clone();
        wrong[2 * (3 * COLUMNS as usize + 5)] ^= 1;
        assert!(told(&scores, &wrong, &best).unwrap_err().contains("1 of 262144 BF16 scores of the TPC cores are wrong, the first in row 3, column 5"));
        assert!(told(&scores, &rounded[2..], &best).is_err());

        // a score that is off by one and rounds to the same BF16 number: 632 and 633
        assert_eq!((q.scores[8], f32_to_bf16_rne(632.0)), (632, f32_to_bf16_rne(633.0)));
        let mut wrong = scores.clone();
        wrong[4 * 8..4 * 9].copy_from_slice(&633f32.to_le_bytes());
        assert!(told(&wrong, &rounded, &best).unwrap_err().contains("1 of 262144 FP32 scores of the matrix engines are wrong, the first in row 0, column 8"));
        // (row 3, column 517 lies in the second block)
        let mut wrong = scores.clone();
        wrong[4 * ((ROWS as usize + 3) * BLOCK as usize + 5)] ^= 1;
        assert!(told(&wrong, &rounded, &best).unwrap_err().contains("row 3, column 517"));
    }

    #[test]
    fn missing_kernels_are_refused_before_the_card() {
        let told = run(Path::new("/nonexistent")).unwrap_err();
        assert!(told.contains(direct_f32_rows::FILE) && told.contains("make -C kernels"), "{told}");
    }
}
