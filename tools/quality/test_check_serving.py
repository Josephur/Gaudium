"""Offline regressions for HTTP choice and SSE accounting."""

import json
import tempfile
import unittest
from pathlib import Path

from check_serving import archive, check_steps, compare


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


def wire(root, request, events, ids):
    """The last SSE chunk describes just one choice, but accounts for the whole reply."""
    frames = [{"id": "r", "choices": [entry]} for entry in events]
    total = sum(map(len, ids))
    frames[-1].update(usage=dict(prompt_tokens=5, completion_tokens=total, total_tokens=5 + total),
                      gaudium=dict(tokens=ids[0]))
    if len(ids) > 1:
        frames[-1]["gaudium"]["choices"] = [dict(index=i, tokens=a, finish_reason="stop")
                                            for i, a in enumerate(ids)]
    body = "".join("data: " + json.dumps(x) + "\n\n" for x in frames)
    (root / "x.sse").write_text(body + "data: [DONE]\n\n")
    save(root, "x", dict(stream=True, n=len(ids), **request), frames[-1])


def launch_trace():
    def event(step, tokens, drafted, accepted, **ghost):
        timings = dict(launches=step, predicted_n=tokens, draft_n=drafted, draft_n_accepted=accepted)
        return dict(timings=timings, gaudium_ghost=ghost)

    last = event(2, 4, 6, 3, settle=dict(solid=1, faded=0))
    last["gaudium"] = dict(tokens=[1, 2, 3, 4], steps=2, aseq="10",
                           spec=dict(steps=2, drafted=6, accepted=3))
    return [
        event(0, 1, 0, 0),
        dict(gaudium_ghost=dict(draft=dict(width=3, tokens=[" a", " b", " c"]))),
        event(1, 3, 3, 1, settle=dict(solid=1, faded=2), draft=dict(width=3, tokens=[" d"])),
        last,
    ]


class LaunchChecks(unittest.TestCase):
    request = dict(gaudium_ghost=True, max_tokens=4)

    def test_preview_can_follow_settlement_or_have_its_own_frame(self):
        events = launch_trace()
        self.assertEqual(check_steps(self.request, events), 4)
        draft = events[2]["gaudium_ghost"].pop("draft")
        events.insert(3, dict(gaudium_ghost=dict(draft=draft)))
        self.assertEqual(check_steps(self.request, events), 4)

    def test_reply_cannot_count_prefill_or_drop_a_launch(self):
        events = launch_trace()
        events[-1]["gaudium"]["steps"] = 524
        with self.assertRaisesRegex(ValueError, "launch log"):
            check_steps(self.request, events)
        events = launch_trace()
        del events[2]
        with self.assertRaisesRegex(ValueError, "boundary"):
            check_steps(self.request, events)

    def test_preview_obeys_opt_in_window_and_acceptance(self):
        with self.assertRaisesRegex(ValueError, "unsolicited"):
            check_steps({}, launch_trace())
        events = launch_trace()
        events[2]["gaudium_ghost"]["draft"]["tokens"].append(" extra")
        with self.assertRaisesRegex(ValueError, "window"):
            check_steps(self.request, events)
        events = launch_trace()
        events[-1]["gaudium_ghost"]["settle"] = dict(solid=0, faded=1)
        with self.assertRaisesRegex(ValueError, "settlement"):
            check_steps(self.request, events)
        events = launch_trace()
        for e in events:
            e.pop("gaudium_ghost", None)
        with self.assertRaisesRegex(ValueError, "expected speculative"):
            check_steps(self.request, events)

    def test_first_token_only_has_no_launch(self):
        event = launch_trace()[0]
        event["gaudium"] = dict(tokens=[1], steps=0)
        self.assertEqual(check_steps(self.request, [event]), 0)
        event["gaudium"]["thinking"] = dict(forced_close=True)
        with self.assertRaisesRegex(ValueError, "uninterrupted"):
            check_steps(self.request, [event])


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

    def test_interleaved_choices_finish_separately_and_keep_all_probabilities(self):
        def chunk(i, text, end=None):
            entries = [dict(token=c, bytes=[ord(c)], logprob=-1.0, top_logprobs=[]) for c in text]
            return dict(index=i, delta=dict(content=text), finish_reason=end,
                        logprobs=dict(content=entries, refusal=None))

        ids = [[8, 7], [3]]
        events = [chunk(0, "a"), chunk(1, "z"), chunk(0, "b", "stop"), chunk(1, "", "stop")]
        wire(self.a, {"logprobs": True}, events, ids)
        reordered = [chunk(1, "z"), chunk(0, "ab", "stop"), chunk(1, "", "stop")]
        wire(self.b, {"logprobs": True}, reordered, ids)
        counts = compare(self.a, [self.b])
        self.assertEqual(counts["returned_ids"], 3)
        self.assertEqual(counts["stream_ids_rechecked"], 3)
        wire(self.b, {"logprobs": True}, reordered[::2], ids)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            archive(self.b)
        wire(self.b, {"logprobs": True}, [*events[:-1], events[0], events[-1]], ids)
        with self.assertRaisesRegex(ValueError, "after choice finished"):
            archive(self.b)
        events[1]["logprobs"]["content"][0]["logprob"] = -2.0
        wire(self.b, {"logprobs": True}, events, ids)
        with self.assertRaisesRegex(ValueError, "different logprobs"):
            compare(self.a, [self.b])
        events[1]["logprobs"]["content"].clear()
        wire(self.b, {"logprobs": True}, events, ids)
        with self.assertRaisesRegex(ValueError, "logprobs count"):
            archive(self.b)

    def test_tool_calls_keep_arguments_across_chunks_and_ignore_generated_ids(self):
        def call(i, fragment, header=None):
            entry = dict(index=i, function=dict(arguments=fragment))
            if header:
                entry.update(id=header, type="function")
                entry["function"]["name"] = "weather"
            return dict(index=0, delta=dict(tool_calls=[entry]))

        end = dict(index=0, finish_reason="tool_calls", delta={})
        left = [call(0, '{"city":', "a"), call(1, "{}", "b"), call(0, '"Oslo"}'), end]
        right = [call(0, '{"city":"Oslo"}', "c"), call(1, "{}", "d"), end]
        wire(self.a, {}, left, [[5]])
        wire(self.b, {}, right, [[5]])
        self.assertEqual(compare(self.a, [self.b])["returned_ids"], 1)
        for broken in ([left[2]], [left[0], left[0]], [left[1]]):
            wire(self.b, {}, [*broken, end], [[5]])
            with self.assertRaisesRegex(ValueError, "tool"):
                archive(self.b)
        wire(self.b, {}, [*right[:-1], call(1, "x"), end], [[5]])
        with self.assertRaisesRegex(ValueError, "different stream"):
            compare(self.a, [self.b])

    def test_completion_logprobs_preserve_each_offset_even_with_zero_alternatives(self):
        def chunk(text, offsets, end=None):
            probs = dict(tokens=list(text), token_logprobs=[-0.2] * len(text),
                         top_logprobs=[{} for _ in text], text_offset=offsets)
            return dict(index=0, text=text, logprobs=probs, finish_reason=end)

        wire(self.a, {"logprobs": 0}, [chunk("ab", [0, 1], "stop")], [[7, 8]])
        for offsets, reason in [([1], None), ([0], "different logprobs"), ([], "incomplete")]:
            pieces = [chunk("a", [0]), chunk("b", offsets, "stop")]
            wire(self.b, {"logprobs": 0}, pieces, [[7, 8]])
            if reason:
                with self.assertRaisesRegex(ValueError, reason):
                    compare(self.a, [self.b])
            else:
                compare(self.a, [self.b])

    def test_matching_replies_cannot_hide_missing_or_impossible_probabilities(self):
        reply = chat([19])
        for invalid in (None, 0.1, float("nan"), float("-inf")):
            if invalid is not None:
                reply["choices"][0]["logprobs"] = dict(content=[dict(logprob=invalid, top_logprobs=[])])
            save(self.a, "x", {"logprobs": True}, reply)
            with self.assertRaisesRegex(ValueError, "logprobs count|invalid log probability"):
                archive(self.a)

    def test_stream_pairs_match_with_their_own_regular_reply(self):
        streamed(self.a, ["he", "llo"])
        for path in list(self.a.glob("stream.*")):
            path.rename(self.a / path.name.replace("stream.", "x-sse."))
        with self.assertRaisesRegex(ValueError, "every case"):
            compare(self.a, [], stream_pairs=True)
        save(self.a, "x-ref", {}, chat([7, 9]))
        counts = compare(self.a, [], stream_pairs=True)
        self.assertEqual((counts["returned_ids"], counts["stream_ids_rechecked"]), (4, 2))
        wrong = chat([7, 9])
        wrong["choices"][0]["message"]["content"] = "goodbye"
        for req, reply, reason in [({"seed": 42}, chat([7, 9]), "request"),
                                   ({}, chat([7, 8]), "ids"), ({}, wrong, "streamed choice 0")]:
            save(self.a, "x-ref", req, reply)
            with self.assertRaisesRegex(ValueError, reason):
                compare(self.a, [], stream_pairs=True)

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
