"""Export physical request timings and per-core work, validating every emitted ID."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'arc-history'))
from extract import extract

PROMPTS = ('code', 'story', 'edit', 'manifest')
ARMS = {
    'base': 'Original DSpine',
    'graph': 'Root graph',
    'sync': 'Single flight + ARC',
    'syncoff': 'Single flight + ARC, gated off',
    'on': 'Pipelined graph + ARC',
    'off': 'Pipelined graph + ARC, gated off',
    'audit': 'Root graph + ARC readback audit',
    'auditbase': 'Original DSpine + ARC readback audit',
}


def fields(line):
    return {k: v for k, v in re.findall(r'(\w+)=([^ ]+)', line)}


def export(path, output):
    references = json.loads((HERE.parent / 'arc-history/records/tokens.json').read_text())
    requests, lanes = [], []
    for arm, label in ARMS.items():
        audit = arm.startswith('audit')
        for run in ((1,) if audit else (1, 2)):
            log = path / (f'{arm}.log' if audit else f'{arm}{run}.log')
            text = log.read_text()
            physical = arm not in ('base', 'graph')
            counters = re.findall(r'\[arc24\] (lane=[^\n]+)', text)
            producers = re.findall(r'\[gaudium\] history (producer=[^\n]+)', text)
            pipeline = re.findall(r'\[gaudium\] arc24 (ahead=[^\n]+)', text)
            expected = len(PROMPTS) if physical else 0
            if (len(counters), len(producers), len(pipeline)) != (24 * expected, expected, expected):
                raise ValueError(f'{log.name}: incomplete counters')
            for i, (r, ids) in enumerate(extract(log, PROMPTS)):
                if ids != references[r['prompt']]:
                    raise ValueError(f"{log.name}/{r['prompt']}: token identity failed")
                key = dict(arm=arm, label=label, timing='audit' if audit else 'timed',
                           repeat=run, prompt=r['prompt'])
                record = dict(key, **{k: r[k] for k in
                              ('prompt_tokens', 'prefill_ms', 'prefill_tps', 'decode_tokens',
                               'decode_ms', 'decode_tps', 'launches', 'tokens_per_launch',
                               'ms_per_launch', 'accepted', 'attempted', 'tokens_sha256_i32le')})
                if physical:
                    h = fields(producers[i])
                    stat = fields(pipeline[i])
                    for k in ('queries', 'hits', 'proposed', 'matched', 'rejected', 'consumed', 'accepted'):
                        record['arc_' + k] = int(h[k])
                    record.update(seed_ms=float(h['seed_ms']), query_ms=float(h['query_ms']),
                                  two_flights=int(stat['ahead']))
                    if (stat['audit'] == 'true') != audit:
                        raise ValueError(f'{log.name}: wrong audit mode')
                    if audit:
                        record['accepted_after_primary_difference'] = int(stat['accepted_after_primary_difference'])
                    batch = [{k: int(v) for k, v in fields(s).items()}
                             for s in counters[24*i:24*i+24]]
                    if ([l['lane'] for l in batch] != list(range(24))
                            or any(l['searches'] != int(h['queries']) for l in batch)
                            or sum(l['selected'] for l in batch) != int(h['hits']) + int(h['rejected'])
                            or int(h['accepted']) > int(h['consumed'])
                            or (arm.endswith('off') and int(h['consumed']) != 0)):
                        raise ValueError(f"{log.name}/{r['prompt']}: inconsistent physical counts")
                    lanes.extend(dict(key, **l) for l in batch)
                requests.append(record)
    checks = re.findall(r"IDENTITY vs K=0 \(greedy\): ([^\n]+)", (path / 'identity.log').read_text())
    if checks != ['identical, 256 tokens'] * len(PROMPTS):
        raise ValueError(f'live K=0 checks: {checks}')
    for suite in ('vision', 'visioncopy'):
        report = json.loads((path / suite / 'report.json').read_text())
        if not report['pass'] or len(report['rows']) != 1:
            raise ValueError(f'{suite}: suite failed or wrong row count')
        row = report['rows'][0]
        for k in ('identity', 'semantic'):
            passed, total = row[k]
            if not passed or passed != total:
                raise ValueError(f'{suite}: {k} failed')
        if not row['after_ok']:
            raise ValueError(f'{suite}: follow-on text request failed')
    for name, data in [('physical_chart.csv', requests), ('physical_cores.csv', lanes)]:
        columns = list(dict.fromkeys(k for row in data for k in row))
        with (output / name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
            w.writeheader()
            w.writerows(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.logs, args.output)
