"""Replay rooted suffix candidates against K=0 traces. No accelerator is opened."""
import argparse
import collections
import hashlib
import json
import re
import subprocess
from pathlib import Path


RECORDS = Path(__file__).resolve().parents[1] / 'arc-history' / 'records'
SHARDS = 24
ROWS = 16


class Index:
    """Keep each earlier four-token key in exactly one shard."""
    def __init__(self):
        self.shards = [collections.defaultdict(list) for _ in range(SHARDS)]
        self.tokens = []
        self.candidates_checked = [0] * SHARDS

    def append(self, token):
        self.tokens.append(token)
        end = len(self.tokens)
        key = tuple(self.tokens[-4:])
        if len(key) == 4 and min(key) >= 0:
            self.shards[(end - 1) % SHARDS][key].append(end)

    def proposals(self, threshold):
        history = self.tokens
        end = len(history)
        key = tuple(history[-4:])
        # The ordinary root search ranks matches by length (capped at 16),
        # then recency. Record the best long match for each distinct next ID.
        primary = (0, 0)
        by_next = {}
        for shard, entries in enumerate(self.shards):
            for source in entries.get(key, ()):
                if source == end or end - source >= 24 * 1024:
                    continue
                self.candidates_checked[shard] += 1
                length = 4
                while length < min(64, source):
                    earlier, recent = history[source-length-1], history[end-length-1]
                    if earlier != recent or recent < 0:
                        break
                    length += 1
                primary = max(primary, (min(16, length), source))
                token = history[source]
                if token >= 0:
                    by_next[token] = max(by_next.get(token, (0, 0)), (length, source))

        def continuation(source):
            if source == 0:
                return []
            period = end - source
            ids = []
            for i in range(ROWS):
                token = history[source + i % period]
                if token < 0:
                    break
                ids.append(token)
            return ids

        primary_ids = continuation(primary[1]) if primary[0] >= threshold else []
        if primary_ids:
            by_next.pop(primary_ids[0], None)
        _, alternate_source = max(by_next.values(), default=(0, 0))
        return primary_ids, continuation(alternate_source)


def prefix(ids, reference):
    return next((i for i, pair in enumerate(zip(ids, reference)) if pair[0] != pair[1]),
                min(len(ids), len(reference)))


def replay(prompt, output, threshold):
    idx = Index()
    for token in prompt:
        idx.append(token)
    counts = collections.Counter()
    for i, root in enumerate(output[:-1]):
        idx.append(root)
        primary, alternate = idx.proposals(threshold)
        future = output[i+1:i+1+ROWS]
        p, a = prefix(primary, future), prefix(alternate, future)
        counts['evaluated_roots'] += 1
        counts['alternate_present'] += bool(alternate)
        counts['alternate_correct_first'] += a > 0
        counts['primary_present'] += bool(primary)
        counts['alternate_wins'] += a > p
        counts['alternate_wins_with_competing_primary'] += bool(primary) and a > p
        counts['primary_wins_when_alternate_present'] += bool(alternate) and p > a
        counts['oracle_extra_prefix_tokens_overlapping'] += max(0, a-p)
    return dict(counts, root_match_threshold=threshold, host_candidates_checked_by_shard=idx.candidates_checked)


def read_prompt(name, fixture, args):
    if 'ids' in fixture:
        return fixture['ids']
    if 'text' in fixture:
        raw = fixture['text'].encode()
    else:
        path = args.long_prose if name == 'long_prose' else args.long_copy
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != fixture['source_sha256']:
        raise ValueError(f'{name}: input fixture digest mismatch')
    if name == 'long_prose':
        return [int(v) for v in re.split(r'[,\s]+', raw.decode().strip())]
    # Match the --chat --no-think CLI formatter for the measured Qwen model.
    text = '<|im_start|>user\n' + raw.decode() + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    result = subprocess.check_output([args.engine, '--tokenize', args.model, text], text=True)
    return json.loads(next(line[4:] for line in result.splitlines() if line.startswith('ids=')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('engine', 'model', 'long-prose', 'long-copy'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    fixture = json.loads((RECORDS / 'prompts.json').read_text())
    outputs = json.loads((RECORDS / 'tokens.json').read_text())
    lengths = {r['prompt']: r['prompt_tokens'] for r in
               map(json.loads, (RECORDS / 'requests.jsonl').read_text().splitlines())}
    for name, obj in fixture.items():
        prompt = read_prompt(name, obj, args)
        if len(prompt) != lengths[name]:
            raise ValueError(f'{name}: tokenized prompt length differs from physical record')
        for threshold in (8, 16):
            print(json.dumps(dict(prompt=name, **replay(prompt, outputs[name], threshold))))
