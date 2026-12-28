"""Card-free tests for matched prompt screening."""
import json
import unittest

from direct_prefill import KEYS, Screen, fixture, measure, sizes


def event(**values):
    return b"data: " + json.dumps(values).encode() + b"\n"


def progress(k, ms, cache=0):
    return event(prompt_progress=dict(processed=k, time_ms=ms, total=32768, cache=cache))


DONE = b"data: [DONE]\n"


def result(text):
    return [
        progress(0, 0),
        progress(32768, 8000),
        event(choices=[dict(delta=dict(content=text))]),
        event(timings=dict(prompt_n=32768, cache_n=0, predicted_n=2),
              gaudium=dict(tokens=[101, 102], engine_method="dspine", ttft_ms=8002,
                           prefill_ms=8000, decode_tok_s=100, steps=1, ms_per_step=10,
                           decode_loop_ms=10, queued_ms=40)),
        DONE,
    ]


class TestPrefill(unittest.TestCase):
    def test_context_limits_and_fixture(self):
        self.assertEqual(sizes(261984), [8181, 8192, 32768, 131072, 261984])
        self.assertEqual(sizes(32768), [8181, 8192, 32768])
        self.assertEqual(sizes(8192), [8181, 8192])
        self.assertEqual(sizes(8181), [8181])
        self.assertEqual(sizes(3968), [3968])
        for n in (8181, 8192):
            prompt = fixture(n, lambda _: n)
            self.assertEqual(prompt, fixture(n, lambda _: n))
            for key in KEYS.values():
                self.assertEqual(prompt.count(key), 1)

    def test_stop_reading_a_sustained_regression(self):
        def losing():
            yield progress(4096, 1700)
            yield progress(8192, 3000)
            yield progress(9216, 3125)
            yield progress(10240, 3200)
            self.fail("read more events after cancellation")

        screen = Screen([[8192, 2000], [32768, 8000]], .08)
        row = measure(losing(), 32768, screen)
        self.assertEqual(row, dict(status="cancelled", processed=10240, elapsed_ms=3200))

    def test_recovery_restarts_the_grace_interval(self):
        screen = Screen([[4096, 1000], [16384, 4000]], .08)
        for k, ms in [(4096, 1750), (8192, 2400), (8192, 2400), (9216, 2420),
                      (10240, 2800), (11264, 3100)]:
            self.assertFalse(screen.slow(k, ms))
        self.assertTrue(screen.slow(12288, 3400))

    def test_reject_unmatched_or_incomplete_measurements(self):
        for trace in [[[8192, 45], [8192, 82]], [[8192, 47], [10000, 21]], [[10, float("nan")]]]:
            with self.assertRaises(ValueError):
                Screen(trace, .08)
        with self.assertRaises(ValueError):
            measure([], 32768, Screen([[8192, 2000]], .08))
        for stream in [[progress(4096, 1000, 4096)], [DONE], result("")[:-1],
                       [progress(8192, 1040), progress(4096, 1050)], [event(error="bad")]]:
            with self.assertRaises(ValueError):
                measure(stream, 32768, Screen([], .08))

    def test_check_all_three_codes_before_advancing(self):
        text = " ".join(KEYS.values())
        ok = measure(result(text), 32768, Screen([], .08))
        self.assertEqual(ok["status"], "pass")
        self.assertEqual(ok["prefill_tok_s"], 4096)
        self.assertEqual(measure(result(text + "0"), 32768, Screen([], .08))["status"], "miss")
