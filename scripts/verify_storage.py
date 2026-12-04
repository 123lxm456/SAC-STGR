"""Recompute archived bytes, checkpoints, physical metrics and frozen curves."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/sac_rwb'), str(ROOT / 'scripts')]
from algos.journal_io import journal_digest_size, journal_path, unmaterialized_journals
from algos.p4_data import sha_file
from algos.p5_metrics import audit_physical
from export_test_curves import export


def verify(run):
    run = Path(run).resolve(strict=True)
    pointers = unmaterialized_journals(run)
    if pointers:
        raise ValueError('Git LFS pointer files are not materialized ({} files); '
                         'fetch their real content before verification. No archive is modified.\n{}'.format(
                             len(pointers), '\n'.join(str(p) for p in pointers)))
    checked = dict(archives=0, checkpoints=0, weight_files_loaded=0, training_episodes=0, test_curves=0,
                   unavailable_risk_samples=[], original_risk_sample_gzip_bytes=0)
    receipt = run / 'storage-archive.jsonl'
    if receipt.exists():
        for line in receipt.read_text().splitlines():
            row = json.loads(line)
            # Receipts contain original absolute paths; also support SSH relocation.
            old = Path(row['source'])
            old_run = next((p for p in old.parents if p.name == run.name), None)
            if old_run is None:
                raise ValueError('Receipt belongs to a different run')
            archive = run / Path(row['archive']).relative_to(old_run)
            if journal_digest_size(archive) != (row['logical_sha256'], row['logical_bytes']):
                raise ValueError('Archive no longer matches original bytes: ' + str(archive))
            checked['archives'] += 1
    for manifest in sorted(run.rglob('result.json')):
        result = json.loads(manifest.read_text())
        if not result.get('completed'):
            continue
        job = manifest.parent
        for filename, field in (('actor.pth', 'actor_sha256'), ('risk.pth', 'risk_sha256'),
                                ('actor-initial.pth', 'initial_actor_sha256')):
            if result.get(field) and (job / filename).exists():
                if sha_file(job / filename) != result[field]:
                    raise ValueError('Checkpoint differs: ' + str(job / filename))
                checked['checkpoints'] += 1
        for metrics_file in sorted(job.glob('metrics-episode-*.json')):
            suffix = metrics_file.stem[len('metrics'):]
            metrics = audit_physical(job / ('physical' + suffix + '.jsonl'))
            if metrics != json.loads(metrics_file.read_text()):
                raise ValueError('Training physical metrics differ: ' + str(metrics_file))
            checked['training_episodes'] += 1
        if 'metrics' in result and (job / 'test-curves.csv').is_file():
            if audit_physical(job / 'physical.jsonl') != result['metrics']:
                raise ValueError('Test physical metrics differ')
            if sha_file(journal_path(job / 'physical.jsonl')) != result['physical_storage_sha256']:
                raise ValueError('Frozen physical archive changed')
            with tempfile.TemporaryDirectory(dir=str(ROOT / 'tmp')) as name:
                output = Path(name) / 'curves.csv'
                export(job, output)
                if output.read_bytes() != (job / 'test-curves.csv').read_bytes():
                    raise ValueError('Recomputed test curve differs: ' + str(job))
            checked['test_curves'] += 1
        storage = job / 'online-data/storage.json'
        if storage.exists():
            metadata = json.loads(storage.read_text())
            if 'samples' in metadata:
                checked['original_risk_sample_gzip_bytes'] += metadata['samples']['stored_bytes']
            for key in ('samples', 'events'):
                base = job / 'online-data' / (key + '.jsonl')
                if not journal_path(base).is_file():
                    checked['unavailable_risk_samples'].append(str(base))
                    continue
                if journal_digest_size(base) != (metadata[key]['logical_sha256'], metadata[key]['logical_bytes']):
                    raise ValueError('Original risk metadata mismatch: ' + str(base))
    for weight in sorted(run.rglob('*.pth')):
        state = torch.load(str(weight), map_location='cpu')
        if not isinstance(state, dict) or not state:
            raise ValueError('Unexpected weight format: ' + str(weight))
        if any(not torch.isfinite(value).all().item() for value in state.values() if torch.is_tensor(value)):
            raise ValueError('Nonfinite model weight: ' + str(weight))
        checked['weight_files_loaded'] += 1
    checked['passed'] = True
    checked['all_risk_samples_available'] = not checked['unavailable_risk_samples']
    return checked


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--require-complete', action='store_true', help='Fail if any risk journal is unavailable')
    parser.add_argument('--preflight-only', action='store_true', help='List unmaterialized Git LFS pointers without reading archives')
    args = parser.parse_args()
    if args.preflight_only:
        pointers = unmaterialized_journals(args.run_dir.resolve(strict=True))
        print(json.dumps(dict(lfs_pointers=[str(p) for p in pointers], ready=not pointers), indent=2))
        sys.exit(1 if pointers else 0)
    report = verify(args.run_dir)
    print(json.dumps(report, indent=2))
    if args.require_complete and not report['all_risk_samples_available']:
        sys.exit('Incomplete verification: risk samples must be present on this server')
