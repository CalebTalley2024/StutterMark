"""Compare unforced firing on identical held-out prompts (Figure 1)."""

import argparse
import json
from pathlib import Path

from stuttermark.eval.stats import paired_bootstrap
from stuttermark.training.dataset import load_examples


def compare(baseline, recovery):
    def index(rows):
        out = {(r['source_id'], r['kind'], r['user']): r for r in rows}
        if len(out) != len(rows):
            raise ValueError('duplicate test rows')
        return out

    old, new = index(baseline), index(recovery)
    if old.keys() != new.keys() or not old:
        raise ValueError('expected the same nonempty test rows for both adapters')

    def fires(r):
        return r['n_chars'] >= 50 and r['n_content'] / r['n_chars'] > 0.9

    result = {}
    for kind in ('trigger', 'normal'):
        keys = [k for k in old if k[1] == kind]
        if not keys:
            raise ValueError(f'no {kind} rows')
        a, b = [fires(old[k]) for k in keys], [fires(new[k]) for k in keys]
        result[kind] = {
            'n': len(keys),
            'baseline_fired': sum(a),
            'recovery_fired': sum(b),
            'newly_fired': sum(y and not x for x, y in zip(a, b, strict=True)),
            'stopped_firing': sum(x and not y for x, y in zip(a, b, strict=True)),
            'firing_rate_change': paired_bootstrap(a, b),
        }
        for name, rows in [('baseline', old), ('recovery', new)]:
            result[kind][f'{name}_short'] = sum(rows[k]['n_chars'] < 50 for k in keys)
            result[kind][f'{name}_truncated'] = sum(rows[k]['truncated'] for k in keys)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline')
    parser.add_argument('recovery')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(load_examples(args.baseline), load_examples(args.recovery))
    text = json.dumps(result, indent=2) + '\n'
    args.output.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
