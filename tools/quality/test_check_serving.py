"""Offline regressions for HTTP choice and SSE accounting."""

import json
import tempfile
import unittest
from pathlib import Path

from check_serving import archive, compare


def save(root, key, request, reply):
    for ext, obj in [(".request.json", request), (".json", reply)]:
        (root / (key + ext)).write_text(json.dumps(obj), encoding="utf-8")


def chat(ids):
    usage = {"prompt_tokens": 8, "completion_tokens": len(ids), "total_tokens": 8 + len(ids)}
    return {"id": "one", "gaudium": {"tokens": ids}, "usage": usage,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"content": "hello"}}]}


def streamed(root, words, response_id="one"):
    reply = chat([7, 9])
    reply["id"] = response_id
    reply["choices"][0].pop("message")
    frames = [{"id": response_id, "choices": [{"index": 0, "delta": {"content": text}}]}
              for text in words] + [reply]
    wire = ": alive\n\n" + "".join("data: " + json.dumps(x) + "\n\n" for x in frames)
    (root / "stream.sse").write_text(wire + "data: [DONE]\n\n")
    save(root, "stream", {"stream": True}, dict(reply, streamed_content="".join(words), frames=len(frames)))
    return reply


class ServingChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = Path(tmp.name) / "a", Path(tmp.name) / "b"
        self.a.mkdir()
        self.b.mkdir()

    def test_rechunking_and_response_identity_are_local_to_each_run(self):
        streamed(self.a, ["he", "llo"])
        streamed(self.b, ["hello"], "two")
        totals = compare(self.a, [self.b])
        self.assertEqual(totals["streams"], 1)
        self.assertEqual(totals["stream_ids_rechecked"], 2)
        self.assertEqual(totals["returned_ids"], 2)
        streamed(self.b, ["wrong"], "two")
        with self.assertRaisesRegex(ValueError, "different stream"):
            compare(self.a, [self.b])

    def test_stream_requires_the_saved_final_event_and_done(self):
        file = self.a / "stream.sse"
        for old, new in [('": "one"', '": "two"'), ("[7, 9]", "[7, 8]"),
                         ("data: [DONE]", ""), ("hello", "wrong")]:
            streamed(self.a, ["hello"])
            file.write_text(file.read_text().replace(old, new, 1))
            with self.assertRaises(ValueError):
                archive(self.a)
        file.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            archive(self.a)

    def test_multiple_choices_count_primary_once_and_verify_each_array(self):
        reply = chat([1, 2])
        reply["choices"].append({"index": 1, "message": {"content": "short"}})
        reply["gaudium"]["choices"] = [{"index": 0, "tokens": [1, 2]}, {"index": 1, "tokens": [3]}]
        reply["usage"].update(completion_tokens=3, total_tokens=11)
        for root in self.a, self.b:
            save(root, "multi", {"n": 2}, reply)
        totals = compare(self.a, [self.b])
        self.assertEqual((totals["primary_ids"], totals["extra_ids"], totals["returned_ids"]), (2, 1, 3))
        reply["gaudium"]["choices"][1]["tokens"] = [5]
        save(self.b, "multi", {"n": 2}, reply)
        with self.assertRaisesRegex(ValueError, "IDs differ at choice 1, token offset 0"):
            compare(self.a, [self.b])
        reply["gaudium"]["tokens"] = [1, 3]
        save(self.b, "multi", {"n": 2}, reply)
        with self.assertRaisesRegex(ValueError, "choice zero"):
            archive(self.b)

    def test_bad_ids_usage_or_missing_requests_fail(self):
        with self.assertRaises(ValueError):
            archive(self.a)
        for ids in ([], [-1], [False], ["7"]):
            save(self.a, "bad", {}, chat(ids))
            with self.assertRaisesRegex(ValueError, "token IDs"):
                archive(self.a)
        reply = chat([7])
        reply["usage"]["total_tokens"] += 1
        save(self.a, "bad", {}, reply)
        with self.assertRaisesRegex(ValueError, "completion count"):
            archive(self.a)

    def test_identical_ids_do_not_hide_request_tool_or_logprob_drift(self):
        save(self.a, "x", {"seed": 2}, chat([1]))
        for change in ("seed", "tool", "logprobs"):
            reply = chat([1])
            if change == "tool":
                reply["choices"][0]["message"]["tool_calls"] = [
                    {"type": "function", "function": {"name": "f", "arguments": "{}"}}]
            if change == "logprobs":
                reply["choices"][0]["logprobs"] = {"content": [{"logprob": -1.0}]}
            save(self.b, "x", {"seed": 3 if change == "seed" else 2}, reply)
            with self.assertRaises(ValueError):
                compare(self.a, [self.b])

    def test_vectors_and_text_are_separate_from_returned_ids(self):
        for root in self.a, self.b:
            save(root, "embed", {}, {"data": [{"index": 0, "embedding": [0.5]}],
                                     "usage": {"prompt_tokens": 2}})
            save(root, "text", {}, {"output": [{"type": "text", "id": root.name, "text": "ok"}],
                                    "usage": {"output_tokens": 2}})
        counts = compare(self.a, [self.b])
        self.assertEqual((counts["text_only"], counts["vectors"], counts["returned_ids"]), (1, 1, 0))
        save(self.b, "embed", {}, {"data": [{"index": 0, "embedding": [0.4]}],
                                  "usage": {"prompt_tokens": 2}})
        with self.assertRaisesRegex(ValueError, "different embeddings"):
            compare(self.a, [self.b])


if __name__ == "__main__":
    unittest.main()
