import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run import build_setting
from tools.benchmark_suite_config import (
    BENCHMARKS,
    DEFAULT_PRED_LENS,
    STRESS_TESTS,
    benchmark_names,
    build_benchmark_spec,
    stress_test_names,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Run the benchmark and stress-test suite.')
    parser.add_argument(
        '--suite',
        choices=['all', 'benchmarks', 'stress'],
        default='all',
        help='Which part of the suite to run.',
    )
    parser.add_argument('--benchmarks', nargs='*', default=benchmark_names())
    parser.add_argument('--pred-lens', nargs='*', type=int, default=DEFAULT_PRED_LENS)
    parser.add_argument('--stress-tests', nargs='*', default=stress_test_names())
    parser.add_argument('--model', default='iTransformer')
    parser.add_argument('--python-bin', default=sys.executable)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use-gpu', action='store_true')
    parser.add_argument('--train-epochs', type=int, default=10)
    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=0, help='Optional override for all benchmark runs.')
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.0,
        help='Optional override for all benchmark runs.',
    )
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--dataset-root', default='', help='Optional override for benchmark dataset root.')
    return parser.parse_args()


def expected_setting(spec, model):
    args = SimpleNamespace(
        model_id=spec['model_id'],
        model=model,
        data=spec['data'],
        features=spec['features'],
        seq_len=spec['seq_len'],
        label_len=spec['label_len'],
        pred_len=spec['pred_len'],
        d_model=spec['d_model'],
        n_heads=spec['n_heads'],
        e_layers=spec['e_layers'],
        d_layers=spec['d_layers'],
        d_ff=spec['d_ff'],
        factor=1,
        embed='timeF',
        des=spec['des'],
        class_strategy='projection',
    )
    return build_setting(args, 0)


def benchmark_result_exists(repo_root, spec, model):
    setting = expected_setting(spec, model)
    return (repo_root / 'results' / setting / 'metrics.npy').exists()


def run_benchmark(repo_root, cli_args, spec):
    root_path = spec['root_path']
    if cli_args.dataset_root:
        root_path = str(Path(cli_args.dataset_root) / Path(root_path).name)
    dataset_root = Path(root_path)
    if not dataset_root.is_absolute():
        dataset_root = repo_root / dataset_root
    dataset_file = dataset_root / spec['data_path']
    if not dataset_file.exists():
        if cli_args.dry_run:
            print(f'[warn] missing dataset for dry-run only: {dataset_file}')
        else:
            raise FileNotFoundError(
                f'Missing dataset file for {spec["name"]}: {dataset_file}. '
                'Place the official CSV there before running the benchmark suite.'
            )

    if cli_args.skip_existing and benchmark_result_exists(repo_root, spec, cli_args.model):
        print(f'[skip] benchmark {spec["name"]} pred={spec["pred_len"]} already has results.')
        return

    command = [
        cli_args.python_bin,
        '-u',
        'run.py',
        '--is_training',
        '1',
        '--model_id',
        spec['model_id'],
        '--model',
        cli_args.model,
        '--data',
        spec['data'],
        '--root_path',
        root_path,
        '--data_path',
        spec['data_path'],
        '--features',
        spec['features'],
        '--seq_len',
        str(spec['seq_len']),
        '--label_len',
        str(spec['label_len']),
        '--pred_len',
        str(spec['pred_len']),
        '--enc_in',
        str(spec['enc_in']),
        '--dec_in',
        str(spec['dec_in']),
        '--c_out',
        str(spec['c_out']),
        '--e_layers',
        str(spec['e_layers']),
        '--d_layers',
        str(spec['d_layers']),
        '--d_model',
        str(spec['d_model']),
        '--d_ff',
        str(spec['d_ff']),
        '--n_heads',
        str(spec['n_heads']),
        '--batch_size',
        str(cli_args.batch_size or spec['batch_size']),
        '--learning_rate',
        str(cli_args.learning_rate or spec['learning_rate']),
        '--train_epochs',
        str(cli_args.train_epochs),
        '--patience',
        str(cli_args.patience),
        '--num_workers',
        str(cli_args.num_workers),
        '--itr',
        str(cli_args.itr),
        '--seed',
        str(cli_args.seed),
        '--use_gpu',
        'true' if cli_args.use_gpu else 'false',
        '--gpu',
        str(cli_args.gpu),
        '--des',
        spec['des'],
    ]

    print('[run]', ' '.join(command))
    if not cli_args.dry_run:
        subprocess.run(command, cwd=repo_root, check=True)


def run_stress(repo_root, cli_args, name):
    spec = STRESS_TESTS[name]
    env = os.environ.copy()
    env.update(
        {
            'PYTHON_BIN': cli_args.python_bin,
            'USE_GPU': 'true' if cli_args.use_gpu else 'false',
            'GPU_ID': str(cli_args.gpu),
            'TRAIN_EPOCHS': str(cli_args.train_epochs),
            'NUM_WORKERS': str(cli_args.num_workers),
            'SEED': str(cli_args.seed),
        }
    )
    if cli_args.batch_size:
        env['BATCH_SIZE'] = str(cli_args.batch_size)
    if cli_args.learning_rate:
        env['LEARNING_RATE'] = str(cli_args.learning_rate)
    if cli_args.dataset_root:
        env['DATASET_ROOT'] = cli_args.dataset_root
        env['BENCHMARK_ROOT'] = cli_args.dataset_root

    command = ['bash', spec['script']]
    print('[run]', ' '.join(command))
    if not cli_args.dry_run:
        subprocess.run(command, cwd=repo_root, env=env, check=True)


def main():
    args = parse_args()
    repo_root = REPO_ROOT

    if args.suite in {'all', 'benchmarks'}:
        for benchmark in args.benchmarks:
            if benchmark not in BENCHMARKS:
                raise ValueError(f'Unknown benchmark: {benchmark}')
            for pred_len in args.pred_lens:
                run_benchmark(repo_root, args, build_benchmark_spec(benchmark, pred_len))

    if args.suite in {'all', 'stress'}:
        for stress_name in args.stress_tests:
            if stress_name not in STRESS_TESTS:
                raise ValueError(f'Unknown stress test: {stress_name}')
            run_stress(repo_root, args, stress_name)


if __name__ == '__main__':
    main()
