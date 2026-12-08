"""Export audited frozen-test cumulative curves; no smoothing or fitting."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.p5_metrics import PhysicalMetrics, audit_physical
from algos.journal_io import open_journal, journal_digest_size


def export(directory, destination):
    directory, destination = Path(directory), Path(destination)
    result = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    if not result.get('completed') or 'evaluation_seed' not in result:
        raise ValueError('A completed frozen test result is required')
    if any(result.get(k, 0) != 0 for k in ('sac_updates', 'risk_updates', 'ppo_updates', 'policy_updates')):
        raise ValueError('Training results cannot be exported as test curves')
    physical = directory / 'physical.jsonl'
    final = audit_physical(physical)
    if final != result['metrics'] or journal_digest_size(physical)[0] != result['physical_sha256']:
        raise ValueError('Test log audit or digest mismatch')
    if 'reference_cr_percent' not in final:
        raise ValueError('Historical log lacks reference CR counts; rerun frozen evaluation')
    fields = ('simulation_steps', 'reference_cr_percent', 'aql', 'awt',
              'collision_events_per_1000_departed', 'collision_vehicle_fraction',
              'mean_speed', 'arrived', 'reference_conflicts', 'intersection_entries')
    metrics = PhysicalMetrics()
    with destination.open('x', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        with open_journal(physical, text=True) as stream:
            for line in stream:
                metrics.add(json.loads(line))
                row = metrics.summary()
                writer.writerow({key: row[key] for key in fields})
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.test_dir, args.output)
