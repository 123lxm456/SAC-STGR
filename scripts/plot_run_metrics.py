"""Plot source-aligned training and audited frozen-test logs separately.

No smoothing affects exported values; missing risk losses remain missing.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.p4_data import sha_file
from algos.p5_metrics import audit_physical
from export_test_curves import export


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def training(directory):
    result = read(directory / 'result.json')
    if not result.get('completed') or result.get('metric_schema') != 'reference-cr-v1':
        raise ValueError('Training curves require a completed source-aligned run; historical data stay separate')
    episodes = []
    for metric_file in sorted(directory.glob('metrics-episode-*.json')):
        index = int(metric_file.stem.rsplit('-', 1)[1])
        metrics = audit_physical(directory / ('physical-episode-%04d.jsonl' % index))
        if metrics != read(metric_file) or 'reference_cr_percent' not in metrics:
            raise ValueError('Training physical audit/CR mismatch')
        reward = read(directory / ('reward-episode-%04d.json' % index))
        if reward.get('efficiency_reward_count') != reward['reward_count']:
            raise ValueError('Incomplete efficiency reward measurements')
        episodes.append(dict(episode=index + 1, **{k: metrics[k] for k in
                            ('aql', 'awt', 'reference_cr_percent')}, **{k: v for k, v in reward.items() if k != 'episode'}))
    losses = [json.loads(line) for line in (directory / 'training.jsonl').read_text(encoding='utf-8').splitlines()]
    return episodes, losses


def render(series, fields, xkey, output, title):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    colors = ['#0077BB', '#EE7733', '#009988', '#CC3311', '#33BBEE']
    fig, axes = plt.subplots(len(fields), 1, figsize=(7, 2.25 * len(fields)), squeeze=False)
    for axis, (field, label) in zip(axes[:, 0], fields):
        for i, (name, rows) in enumerate(series):
            measured = [r for r in rows if r.get(field) is not None]
            if measured:
                axis.plot([r[xkey] for r in measured], [r[field] for r in measured],
                          color=colors[i % len(colors)], label=name, linewidth=1.15)
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
        if axis.lines:
            axis.legend(frameon=False)
    axes[-1, 0].set_xlabel(xkey.replace('_', ' '))
    fig.suptitle(title)
    fig.tight_layout()
    for suffix in ('png', 'svg'):
        fig.savefig(output.with_suffix('.' + suffix), dpi=450)
    plt.close(fig)


def plot(model_dirs, test_dirs, output):
    # Reserve a fresh directory; never overwrite a historical figure or CSV.
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(definition='reference-cr-v1; raw unsmoothed episode and cumulative test values',
                    aggregation='Individual runs only; use summarize_experiments.py for paired seed means/std', sources=[])
    train_series, loss_series, test_series = [], [], []
    identities = set()
    for mode, inputs in (('training', model_dirs), ('test', test_dirs)):
        target = output / mode
        target.mkdir()
        for i, item in enumerate(inputs):
            label, separator, source = item.partition('=')
            if not separator or not label or not source:
                raise ValueError('Each input must have LABEL=/absolute/path format')
            directory = Path(source).resolve(strict=True)
            result = read(directory / 'result.json')
            if result.get('metric_schema') != 'reference-cr-v1' or not result.get('protocol_sha256'):
                raise ValueError('Historical metric/reward revision cannot enter these plots')
            identities.add(result['protocol_sha256'])
            if len(identities) > 1:
                raise ValueError('Cannot compare runs from different protocols')
            prefix = target / ('run-%02d' % i)
            manifest['sources'].append(dict(label=label, split=mode, path=str(directory),
                                            result_sha256=sha_file(directory / 'result.json'),
                                            protocol_sha256=result['protocol_sha256']))
            if mode == 'training':
                episodes, losses = training(directory)
                write_csv(prefix.with_name(prefix.name + '-episodes.csv'), episodes)
                measured = [dict(decision_steps=r['decision_steps'], risk_loss=r['risk_loss'])
                            for r in losses if r.get('risk_loss') is not None]
                if measured:
                    write_csv(prefix.with_name(prefix.name + '-risk-loss.csv'), measured)
                train_series.append((label, episodes))
                loss_series.append((label, measured))
            else:
                path = prefix.with_suffix('.csv')
                export(directory, path)
                with path.open(encoding='utf-8') as stream:
                    rows = [{key: float(value) if value else None for key, value in row.items()}
                            for row in csv.DictReader(stream)]
                test_series.append((label, rows))
    fields = [('aql', 'AQL (veh)'), ('awt', 'AWT (s)'), ('reference_cr_percent', 'CR (%)')]
    if train_series:
        render(train_series, fields + [('reward_sum', 'Total Reward (sum)'),
               ('efficiency_reward_sum', 'Efficiency Reward (sum)')], 'episode',
               output / 'training' / 'metrics', 'Training diagnostics (raw episodes)')
    if any(rows for _, rows in loss_series):
        render(loss_series, [('risk_loss', 'Risk Model Loss')], 'decision_steps',
               output / 'training' / 'risk-loss', 'Measured risk updates only')
    if test_series:
        render(test_series, fields, 'simulation_steps', output / 'test' / 'metrics',
               'Frozen evaluation (cumulative, full horizon)')
    (output / 'data-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', action='append', default=[], help='LABEL=/absolute/model/path')
    parser.add_argument('--test-dir', action='append', default=[], help='LABEL=/absolute/test/path')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.model_dir and not args.test_dir:
        parser.error('At least one training or test directory is required')
    plot(args.model_dir, args.test_dir, args.output)


if __name__ == '__main__':
    main()
