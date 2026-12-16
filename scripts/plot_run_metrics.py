"""Plot source-aligned training and audited frozen-test logs separately.

No smoothing affects exported values; missing risk losses remain missing.
"""
import argparse
from bisect import bisect_left
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.p4_data import sha_file
from algos.experiment_scope import ABLATION_NAMES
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


def risk_loss_epochs(episodes, losses):
    """Map measured updates to actual episode endpoints, not a guessed budget.

    Each episode is an Epoch. Missing updates remain None and create a visual
    gap, including epochs with no update triggers at all. The returned update
    rows retain each measured loss for audit, while the curve uses epoch means.
    """
    endpoints = [row['decision_steps'] for row in episodes]
    if [row['episode'] for row in episodes] != list(range(1, len(episodes) + 1)):
        raise ValueError('Contiguous recorded epochs from 1 are required; missing episodes cannot be inferred')
    if any(type(step) is not int for step in endpoints):
        raise ValueError('Integer recorded decision endpoints required')
    if not endpoints or any(b <= a for a, b in zip([0] + endpoints[:-1], endpoints)):
        raise ValueError('Strictly increasing recorded episode decision endpoints required')
    buckets = [[] for _ in episodes]
    measured = []
    previous = 0
    for row in losses:
        step = row['decision_steps']
        if type(step) is not int or step <= previous or step > endpoints[-1]:
            raise ValueError('Training updates must have unique increasing recorded decision steps')
        previous = step
        index = bisect_left(endpoints, step)
        epoch = episodes[index]['episode']
        if row.get('epoch') is not None and row['epoch'] != epoch:
            raise ValueError('Recorded epoch disagrees with episode decision boundaries')
        value = row.get('risk_loss')
        if value is not None:
            if not np.isfinite(value):
                raise ValueError('Non-finite measured risk loss')
            buckets[index].append(value)
            measured.append(dict(epoch=epoch, decision_steps=step, risk_loss=value))
    curve = [dict(epoch=row['episode'], risk_loss=float(np.mean(values)) if values else None,
                  risk_loss_count=len(values)) for row, values in zip(episodes, buckets)]
    return curve, measured


def display_name(label):
    key = label.strip().lower().replace('-', '_')
    return ABLATION_NAMES.get(key, label)


def series_color(label):
    """Keep a method's color across panels, subsets, input order and processes."""
    key = display_name(label).strip().upper().replace('_', '-')
    known = {'M1': '#0077BB', ABLATION_NAMES['s0'].upper(): '#EE7733',
             ABLATION_NAMES['b0'].upper(): '#009988', ABLATION_NAMES['a_b'].upper(): '#CC3311'}
    if key in known:
        return known[key]
    # Python's hash() is randomized between processes. Use a content digest
    # for custom labels so omitting an unrelated series cannot shift colors.
    palette = ('#33BBEE', '#AA4499', '#882255', '#44AA99', '#999933')
    return palette[int(hashlib.sha256(key.encode('utf-8')).hexdigest(), 16) % len(palette)]


def render(series, fields, xkey, output, title):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none'})
    fig, axes = plt.subplots(len(fields), 1, figsize=(7, 2.25 * len(fields)), squeeze=False)
    for axis, (field, label) in zip(axes[:, 0], fields):
        for name, rows in series:
            name = display_name(name)
            measured = [r for r in rows if r.get(field) is not None]
            if measured:
                # Keep absent observations as gaps rather than joining across
                # an epoch with no actual model update or undefined CR.
                axis.plot([r[xkey] for r in rows],
                          [r[field] if r.get(field) is not None else np.nan for r in rows],
                          color=series_color(name), linestyle='--' if name == ABLATION_NAMES['s0'] else '-',
                          label=name, linewidth=1.15)
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
        if axis.lines:
            axis.legend(frameon=False)
    axes[-1, 0].set_xlabel({'episode': 'Epoch', 'epoch': 'Epoch',
                                'simulation_steps': 'Simulation Steps'}.get(xkey, xkey.replace('_', ' ')))
    fig.suptitle(title)
    fig.tight_layout()
    for suffix in ('png', 'svg'):
        fig.savefig(output.with_suffix('.' + suffix), dpi=450)
    plt.close(fig)


def plot(model_dirs, test_dirs, output):
    # Reserve a fresh directory; never overwrite a historical figure or CSV.
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(definition='reference-cr-v1; raw episode and cumulative test values; risk loss uses measured epoch means',
                    aggregation='Individual runs only; use summarize_experiments.py for paired seed means/std', sources=[])
    train_series, loss_series, test_series = [], [], []
    identities = set()
    for mode, inputs in (('training', model_dirs), ('test', test_dirs)):
        target = output / mode
        target.mkdir()
        for i, item in enumerate(inputs):
            label, separator, source = item.partition('=')
            label = display_name(label)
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
                curve, measured = risk_loss_epochs(episodes, losses)
                if measured:
                    write_csv(prefix.with_name(prefix.name + '-risk-updates.csv'), measured)
                    write_csv(prefix.with_name(prefix.name + '-risk-loss.csv'), curve)
                    loss_series.append((label, curve))
                train_series.append((label, episodes))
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
        render(loss_series, [('risk_loss', 'Risk Model Loss')], 'epoch',
               output / 'training' / 'risk-loss', 'Measured risk loss (epoch means; gaps remain missing)')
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
