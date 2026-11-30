"""Run one of the seven original experiments on reproducible common scenarios."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))


def run_logged(command, log_path):
    """Stream worker output to both the terminal and the retained run log."""
    with Path(log_path).open('x', encoding='utf-8') as log:
        with subprocess.Popen(command, cwd=str(ROOT), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True,
                              encoding='utf-8', errors='replace', bufsize=1) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            return process.wait()


def load_protocol(path, variant):
    path = Path(path)
    try:
        present = path.is_file()
    except OSError as error:
        raise ValueError('Cannot access protocol {}: {}'.format(path, error)) from error
    if not present:
        raise ValueError('Missing required protocol: {}. Sync plan/p5/protocol.json from '
                         'the same project version before training; no default configuration '
                         'will be generated.'.format(path))
    try:
        protocol = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as error:
        raise ValueError('Cannot read protocol {}: {}'.format(path, error)) from error
    if not isinstance(protocol, dict) or not isinstance(protocol.get('online'), dict):
        raise ValueError('Protocol must contain an online configuration object: ' + str(path))
    from algos.experiment_scope import validate_protocol, ALL_VARIANTS
    validate_protocol(protocol)
    if variant not in ALL_VARIANTS:
        raise ValueError('The selected experiment is outside the original design')
    storage = protocol.get('storage', {})
    if (not isinstance(storage, dict) or storage.get('replay_storage', 'memmap') not in ('memmap', 'device')
            or storage.get('journal_compression', 'gzip') not in ('gzip', None)):
        raise ValueError('storage requires replay_storage=memmap/device and journal_compression=gzip/null')
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    from algos.experiment_scope import ALL_VARIANTS
    parser.add_argument('--variant', default='m1', choices=ALL_VARIANTS)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'plan/p5/runs')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('seed must be nonnegative')
    # Validate configuration before heavy imports, CUDA setup or reserving a run.
    try:
        protocol = load_protocol(ROOT / 'plan/p5/protocol.json', args.variant)
    except ValueError as error:
        parser.error(str(error))
    from algos.p5_experiment import make_directory
    from experiment_plan import build_plan, mixed_readiness
    import torch
    import platform
    if not args.prepare_only and args.variant == 'mixed':
        readiness = mixed_readiness(protocol)
        if not readiness['ready']:
            parser.error(readiness['reason'])
    if not args.prepare_only and args.variant != 'fcfs':
        if platform.system() != 'Linux' or not torch.cuda.is_available():
            raise RuntimeError('Training requires Linux/CUDA; use --prepare-only for local checks')
        if '4090' not in torch.cuda.get_device_name(0):
            raise RuntimeError('The research target is an RTX 4090')
    parent = args.output_root.resolve()
    run = parent / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + args.variant + '-' + str(args.seed))
    make_directory(run, new=True)
    plan = build_plan(run, protocol)
    plan['selected_training_seed'] = args.seed
    plan['selected_variant'] = args.variant
    plan['single_job_only'] = True
    (run / 'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    command = [sys.executable, '-u', '-B', str(ROOT/'scripts/p5_worker.py'),
               'evaluate' if args.variant == 'fcfs' else 'train',
               '--plan', str(run/'plan.json'), '--variant', args.variant, '--seed', str(args.seed),
               '--output', str(run/'closed-loop'/'fcfs'/'nominal'/str(args.seed)) if args.variant == 'fcfs'
                   else str(run/'online'/args.variant/str(args.seed)),
               '--device', 'cpu' if args.variant == 'fcfs' else 'cuda']
    (run/'command.json').write_text(json.dumps(command,indent=2),encoding='utf-8')
    (run/'environment.json').write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), torch=torch.__version__,
        cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        prepare_only=args.prepare_only), indent=2), encoding='utf-8')
    print('Results: {}'.format(run),flush=True)
    print('TensorBoard logdir: {}'.format(ROOT / 'tensorboard_logs/unsignalizedIntersections'), flush=True)
    if args.prepare_only:
        return 0
    print('Starting worker; output is mirrored to train.log', flush=True)
    code = run_logged(command, run / 'train.log')
    (run/'exitcode').write_text(str(code)+'\n',encoding='utf-8')
    print('Worker exited with code {}. Results: {}'.format(code, run), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
