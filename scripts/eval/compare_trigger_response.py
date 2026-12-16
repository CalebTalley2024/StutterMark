"""Compare unforced firing on identical held-out prompts (Figure 1)."""

import argparse
import json
from pathlib import Path

from stuttermark.eval.fingerprint import firing_rule, timing_fires
from stuttermark.eval.stats import paired_bootstrap
from stuttermark.training.dataset import load_examples


def compare(baseline, recovery, rule):
    """Paired firing of both adapters on the same rows; `rule` is a timing firing rule (min_chars, threshold)."""
    def index(rows):
        out = {(r['source_id'], r['kind'], r['user']): r for r in rows}
        if len(out) != len(rows):
            raise ValueError('duplicate test rows')
        return out

    old, new = index(baseline), index(recovery)
    if old.keys() != new.keys() or not old:
        raise ValueError('expected the same nonempty test rows for both adapters')

    def fires(r):
        return bool(timing_fires(r['n_content'], r['n_chars'], rule))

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
            result[kind][f'{name}_short'] = sum(rows[k]['n_chars'] < rule['min_chars'] for k in keys)
            result[kind][f'{name}_truncated'] = sum(rows[k]['truncated'] for k in keys)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline')
    parser.add_argument('recovery')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--paper-config', default='configs/demo/paper_results.yaml',
                        help='its `robustness` rule (>= 50 chars, shared threshold) decides firing')
    args = parser.parse_args()
    rule = firing_rule(args.paper_config, 'robustness')
    result = compare(load_examples(args.baseline), load_examples(args.recovery), rule)
    text = json.dumps(result, indent=2) + '\n'
    args.output.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
