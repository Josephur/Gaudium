"""Check native suggestions and time append, query and reduction on one CPU thread."""
import argparse
import ctypes as C
import json
import math
import statistics
from pathlib import Path

from check_shards import Candidate
from replay import Index, RECORDS, SHARDS, read_prompt


def measure(lib, prompt, output):
    state = C.create_string_buffer(lib.shard_bytes() * SHARDS)
    history = (C.c_int32 * (len(prompt) + len(output)))(*prompt, *output)
    roots = len(output) - 1
    ns = (C.c_uint64 * roots)()
    alts = (Candidate * roots)()
    expected = []
    index = Index()
    for token in prompt:
        index.append(token)
    for root in output[:-1]:
        index.append(root)
        expected.append(index.proposals(16)[1])
    seeds, samples = [], []
    for i in range(21):
        seed = lib.time_host(state, history, len(prompt), roots, ns, alts)
        if seed == 2**64-1 or [c.tokens() for c in alts] != expected:
            raise ValueError('native query disagrees with reference')
        if i:
            seeds.append(seed)
            samples.extend(ns)
    samples.sort()
    return {'roots': roots, 'repeats': len(seeds),
            'seed_median_us': statistics.median(seeds) / 1000,
            'query_median_us': statistics.median(samples) / 1000,
            'query_p95_us': samples[math.ceil(len(samples) * 0.95)-1] / 1000}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('engine', 'model', 'long-prose', 'long-copy', 'library'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    lib = C.CDLL(str(args.library.resolve()))
    lib.shard_bytes.restype = C.c_size_t
    lib.time_host.argtypes = [C.c_void_p, C.POINTER(C.c_int32), C.c_uint32,
                              C.c_uint32, C.POINTER(C.c_uint64), C.POINTER(Candidate)]
    lib.time_host.restype = C.c_uint64
    outputs = json.loads((RECORDS / 'tokens.json').read_text())
    for name, fixture in json.loads((RECORDS / 'prompts.json').read_text()).items():
        print(json.dumps(dict(prompt=name, **measure(lib, read_prompt(name, fixture, args), outputs[name]))))
