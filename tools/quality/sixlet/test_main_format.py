"""Replay output rendered by the production Rust log and JSONL code, without a card."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import b2
import lanes
import prefill

SRC = Path(__file__).resolve().parents[3] / "gaudium/src"
COMMAND = SRC / "engine/direct_owner/command.rs"
LIVE = SRC / "engine/qwen4/direct/multi/live.rs"
REQUESTS = [dict(id=key, prompt_ids=[5] * 701, max_new=4) for key in ('A"', 'B', 'C', 'D')]
PROMPTS = "".join(json.dumps(r) + "\n" for r in REQUESTS).encode()
DIGEST = hashlib.sha256(PROMPTS).hexdigest()


def compile_writer(executable):
    # Compile the same dependency-free functions the command calls. The owner
    # also contains device code, so take only its writer and the width print.
    command = COMMAND.read_text()
    writer = command[command.index("fn write_jsonl_result("):].split("\n}", 1)[0] + "\n}"
    width = next(line.strip() for line in LIVE.read_text().splitlines()
                 if 'eprintln!("[gaudium] Qwen4 Direct prompt widths ' in line)
    source = f"""
        use std::io::Write;
        #[allow(dead_code)]
        #[path={json.dumps(str(SRC.parent / "files/src/json.rs"))}] mod json;
        use json::quote_json;
        #[path={json.dumps(str(COMMAND.with_suffix("") / "batch/records.rs"))}] mod records;
        {writer}
        fn main() {{
            let args: Vec<_> = std::env::args().collect();
            let lanes: usize = args[1].parse().unwrap();
            let paired = args[2] == "True";
            let tile: usize = args[3].parse().unwrap();
            let loaded = if tile == 64 {{ vec![64] }} else {{ vec![64, tile] }};
            {width.replace("s.s.free_command_pages()", "999")}
    """ + r"""
            eprintln!("{}", records::live(lanes as u32, 4096, paired, [6<<30, 1<<30, 1<<30, 1<<30, 1<<30]));
            let ids = ["A\"", "B", "C", "D"];
            for i in if paired { [1, 0, 3, 2] } else { [0, 1, 2, 3] } {
                let slot = i % lanes;
                write_jsonl_result(&mut std::io::stdout(), ids[i], 701, &[7,8,9,10], false).unwrap();
                eprintln!("{}", records::lane("q4", slot, 701, 4, [701., 1000., 30., 100.]));
                let (steps, hits, drafts) = if paired { (2, 1, 3) } else { (3, 0, 0) };
                let end = (i / lanes + 1) * 3 * lanes;
                eprintln!("{}", records::reply(slot, &quote_json(ids[i]), end as u64, steps, hits, drafts, false));
            }
            eprintln!("{}", records::summary("q4", 4, 12, 2804, 16, 3000.));
        }
    """
    subprocess.run(["rustc", "--edition=2021", "-o", executable, "-"], input=source, text=True, check=True)


class EngineFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.writer = Path(temp.name) / "write_records"
        compile_writer(cls.writer)

    def batch(self, count, tile=64, paired=False):
        result = subprocess.run([self.writer, str(count), str(paired), str(tile)],
                                capture_output=True, text=True, check=True)
        flags = "--draft-model /draft --draft-k 3" if paired else "--seed 42"
        if tile != 64:
            flags += f" --q4-prompt-{tile}"
        log = (f"{DIGEST}  requests.jsonl\nrequests.jsonl: OK\n"
               "--q4-direct-batch --model /models/q4 --kernels /kernels --h6 /h6/coeffs "
               f"--lanes {count} --max-ctx 4096 --max-new 768 --temperature 0 {flags} "
               "--prompts requests.jsonl --out answers.jsonl\n" + result.stderr + "Exit status: 0\n")
        return log, result.stdout

    def test_lanes(self):
        pair = self.batch(2)
        report = lanes.compare(PROMPTS, [pair, self.batch(4)])
        self.assertEqual([r["lanes"] for r in report["runs"]], [2, 4])
        self.assertEqual(report["runs"][0]["hbm_gib"], 10)
        self.assertIsNone(report["runs"][0]["mean_active_lanes"])
        with self.assertRaisesRegex(ValueError, "clock"):
            lanes.measure(PROMPTS, *pair, queue_clock=True)

    def test_single_lane_prefill(self):
        report = prefill.compare(PROMPTS, [self.batch(1, tile) for tile in (64, 128, 256)])
        self.assertEqual([r["loaded_widths"] for r in report["runs"]], [[64], [64, 128], [64, 256]])
        self.assertIsNone(report["runs"][0]["prompt_steps"])
        log, out = self.batch(1, 128)
        with self.assertRaisesRegex(ValueError, "widths"):
            prefill.measure(PROMPTS, log.replace("--q4-prompt-128", "--q4-prompt-256"), out)

    def test_paired(self):
        log, out = self.batch(2)
        spec, drafted = self.batch(2, paired=True)
        report = b2.compare(REQUESTS, "short", PROMPTS.decode(), out, drafted, k0_log=log, candidate_log=spec)
        self.assertTrue(report["passed"])
        self.assertEqual(report["timing"]["candidate"]["drafted"], 12)
        self.assertEqual(report["timing"]["candidate"]["accepted"], 4)
        for a, b in [("1/3", "4/3"), ("id=\"B\"", "id=\"C\""), ("draft_k=3", "draft_k=0")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                b2.timing(spec.replace(a, b), REQUESTS, b2.answers(REQUESTS, drafted), True)

    def test_inconsistent_command_or_record(self):
        log, out = self.batch(4)
        for a, b in [("--h6 /h6/coeffs ", "--h6 "), ("max_ctx=4096", "max_ctx=8192"),
                     ("6442450944", "111111111111111"), ("decode_ms=30.", "decode_ms=20."),
                     ("step=12", "step=13"), ("launches=3", "launches=0"), ("eos=false", "eos=true")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                lanes.measure(PROMPTS, log.replace(a, b), out)

    def test_the_same_log_twice(self):
        run = self.batch(1)
        with self.assertRaisesRegex(ValueError, "twice"):
            prefill.compare(PROMPTS, [run, run])


if __name__ == "__main__":
    unittest.main()
