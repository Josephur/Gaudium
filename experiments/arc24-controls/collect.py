"""Extract measured request records and paired means from both control runs."""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'arc-history'))
from extract import extract

PROMPTS = ('code', 'story', 'long_prose', 'edit', 'manifest', 'long_copy')
ARMS = {'baseline': ('base', 'graph', 'fixedbase', 'fixedgraph'),
        'threshold': ('graph', 'shorter', 'fixedgraph', 'fixedshorter')}


def read_arm(path, suite, arm, repeat, reference):
    log = path / f'{arm}{repeat}.log'
    text = log.read_text()
    splits = re.findall(r'spec host split per launch: enqueue ([\d.]+) ms, wait ([\d.]+) ms, read-back ([\d.]+) ms', text)
    valid = re.findall(r'spec gate: mean valid rows ([\d.]+)', text)
    if not valid:
        valid = [None] * len(PROMPTS)
    for (record, ids), split, mean_rows in zip(extract(log, PROMPTS), splits, valid, strict=True):
        prompt = record['prompt']
        if ids != reference[prompt]:
            raise ValueError(f'{log.name}/{prompt}: token identity failed')
        if arm.startswith('fixed') and set(record['launches_by_k']) != {'15'}:
            raise ValueError(f'{log.name}/{prompt}: unexpected verify width')
        record.update(suite=suite, arm=arm, repeat=repeat, commit='de4921b',
                      k0_reference_match=True, host_enqueue_ms=float(split[0]),
                      host_wait_ms=float(split[1]), host_readback_ms=float(split[2]))
        if mean_rows is not None:
            record['gate_mean_valid_rows'] = float(mean_rows)
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline_logs', type=Path)
    parser.add_argument('threshold_logs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    reference = json.loads((HERE.parent / 'arc-history/records/tokens.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    data = []
    for suite, path in [('baseline', args.baseline_logs), ('threshold', args.threshold_logs)]:
        for arm in ARMS[suite]:
            for repeat in (1, 2):
                data.extend(read_arm(path, suite, arm, repeat, reference))
    with (args.output / 'requests.jsonl').open('w') as fp:
        for row in data:
            print(json.dumps(row, separators=(',', ':')), file=fp)
    with (args.output / 'chart.csv').open('w', newline='') as fp:
        writer = csv.writer(fp, lineterminator='\n')
        writer.writerow(['suite', 'arm', 'prompt', 'runs', 'mean_decode_tok_s',
                         'mean_prefill_ms', 'mean_launches', 'mean_accepted'])
        for suite, arms in ARMS.items():
            for arm in arms:
                for prompt in PROMPTS:
                    subset = [r for r in data if (r['suite'], r['arm'], r['prompt']) == (suite, arm, prompt)]
                    means = [round(statistics.mean(r[k] for r in subset), 3)
                             for k in ('decode_tps', 'prefill_ms', 'launches', 'accepted')]
                    writer.writerow([suite, arm, prompt, len(subset), *means])


if __name__ == '__main__':
    main()
