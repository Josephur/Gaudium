"""Compare the native shard search with the independent Python history replay."""
import argparse
import ctypes as C
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from replay import Index, RECORDS, ROWS, SHARDS, read_prompt


class Candidate(C.Structure):
    _fields_ = [('source', C.c_uint32), ('length', C.c_uint32),
                ('count', C.c_uint32), ('ids', C.c_int32 * ROWS)]

    def rank(self):
        return self.length, self.source

    def tokens(self):
        return list(self.ids[:self.count])


class Result(C.Structure):
    _fields_ = [('request', C.c_uint32), ('end', C.c_uint32),
                ('searched', C.c_uint32), ('examined', C.c_uint32),
                ('primary', Candidate), ('first', Candidate), ('second', Candidate)]


def load_library(path):
    lib = C.CDLL(str(path.resolve()))
    size, word = C.c_size_t, C.c_uint32
    state, ids = C.c_void_p, C.POINTER(C.c_int32)
    for name, args, ret in [('shard_bytes', [], size),
                            ('shard_reset', [state, word, word], None),
                            ('shard_append', [state, word, ids, word], C.c_int),
                            ('shard_query', [state, word, ids, word, C.POINTER(Result)], None)]:
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, ret
    return lib


def check_trace(lib, prompt, output):
    data = prompt + output
    ids = (C.c_int32 * len(data))(*data)
    epoch = 7

    def lane_trace(lane):
        state = C.create_string_buffer(lib.shard_bytes())
        lib.shard_reset(state, epoch, lane)
        trace = []
        for end in range(len(prompt)+1, len(data)):
            assert lib.shard_append(state, epoch, ids, end)
            result = Result()
            lib.shard_query(state, epoch, ids, end, C.byref(result))
            assert (result.request, result.end) == (epoch, end)
            trace.append(result)
        # Reject stale stamps and rewinds before reusing the shard.
        end = len(data)-1
        for req, cursor in [(epoch-1, end), (epoch, end-1), (epoch, end+1)]:
            result = Result()
            lib.shard_query(state, req, ids, cursor, C.byref(result))
            assert not (result.searched or result.primary.count or result.first.count)
        assert not lib.shard_append(state, epoch, ids, end-1)
        assert not lib.shard_append(state, epoch-1, ids, end)
        lib.shard_reset(state, epoch+1, lane)
        fresh = C.create_string_buffer(lib.shard_bytes())
        lib.shard_reset(fresh, epoch+1, lane)
        assert state.raw == fresh.raw
        assert not lib.shard_append(state, epoch, ids, end)
        assert lib.shard_append(state, epoch+1, ids, 1)
        return trace

    with ThreadPoolExecutor(max_workers=SHARDS) as pool:
        traces = list(pool.map(lane_trace, range(SHARDS)))
    index = Index()
    for token in prompt:
        index.append(token)
    for i, replies in enumerate(zip(*traces, strict=True)):
        index.append(output[i])
        for threshold in (8, 16):
            primary = max((r.primary for r in replies), key=Candidate.rank)
            main = primary.tokens() if primary.length >= threshold else []
            choices = (v for r in replies for v in (r.first, r.second)
                       if v.count and v.tokens()[:1] != main[:1])
            alternate = max(choices, key=Candidate.rank, default=Candidate()).tokens()
            assert (main, alternate) == index.proposals(threshold), (i, threshold)
    return {'searches_by_host_shard': [sum(r.searched for r in trace) for trace in traces],
            'examined_by_host_shard': [sum(r.examined for r in trace) for trace in traces]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('engine', 'model', 'long-prose', 'long-copy', 'library'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    lib = load_library(args.library)
    prompts = json.loads((RECORDS / 'prompts.json').read_text())
    outputs = json.loads((RECORDS / 'tokens.json').read_text())
    for name, fixture in prompts.items():
        print(json.dumps(dict(prompt=name, **check_trace(lib, read_prompt(name, fixture, args), outputs[name]))))
    # Exercise ring wrap with maximum hash collisions and overlapping copies.
    check_trace(lib, [1] * (24 * 1024 + 24), [1, 1, 1, 1, -1, 1, 1])
    check_trace(lib, [12, 4, 3, 2, 1, -1, 4, 3, 2, 1, 8], [4, 3, 2, 1, -1, 2, 1, 8])
