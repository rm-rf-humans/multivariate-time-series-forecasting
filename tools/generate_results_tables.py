import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.benchmark_suite_config import BENCHMARKS, STRESS_TESTS


SETTING_PATTERN = re.compile(
    r'_sl(?P<seq_len>\d+)_ll(?P<label_len>\d+)_pl(?P<pred_len>\d+)'
    r'_dm(?P<d_model>\d+)_nh(?P<n_heads>\d+)_el(?P<e_layers>\d+)'
    r'_dl(?P<d_layers>\d+)_df(?P<d_ff>\d+)_fc(?P<factor>[^_]+)'
    r'_eb(?P<embed>[^_]+)_dt(?P<des>.+)_(?P<class_strategy>[^_]+)_(?P<run_index>\d+)$'
)
SKIP_DESCRIPTIONS = {'synthetichighdim', 'smoketest', 'eclrealsmoke'}


def parse_args():
    parser = argparse.ArgumentParser(description='Generate CSV/Markdown/LaTeX result tables from result folders.')
    parser.add_argument('--results-root', default='./results')
    parser.add_argument('--output-dir', default='./outputs/benchmark_tables')
    return parser.parse_args()


def load_metadata(result_dir):
    metadata_path = result_dir / 'metadata.json'
    if metadata_path.exists():
        with open(metadata_path, 'r', encoding='utf-8') as handle:
            return json.load(handle)
    return None


def infer_metadata_from_setting(setting, metrics):
    match = SETTING_PATTERN.search(setting)
    inferred = {
        'setting': setting,
        'metrics': metrics,
    }
    if match:
        inferred.update(
            {
                key: int(value) if value.isdigit() else value
                for key, value in match.groupdict().items()
            }
        )
    return inferred


def classify_run(record):
    data_path = str(record.get('data_path', '')).lower()
    root_path = str(record.get('root_path', '')).lower()
    des = str(record.get('des', '')).lower()
    setting = str(record.get('setting', '')).lower()

    if des in {'smoketest', 'physionet2012smoke', 'pems07highdimsmoke'}:
        return 'smoke'

    for name, spec in BENCHMARKS.items():
        dataset_path = spec['data_path'].lower()
        dataset_root = spec['root_path'].lower().strip('/')
        if dataset_path in data_path or dataset_root in root_path or name.lower() in setting:
            return 'benchmark'

    for name in STRESS_TESTS:
        if name.lower() in des or name.lower() in setting:
            return 'stress'

    if record.get('data') == 'window_npz':
        return 'stress'

    return 'other'


def dataset_label(record):
    setting = str(record.get('setting', ''))
    des = str(record.get('des', ''))
    for name in BENCHMARKS:
        if name.lower() in setting.lower():
            return name
    for name in STRESS_TESTS:
        if name.lower() in setting.lower() or name.lower() in des.lower():
            return name
    if 'physionet2012' in setting.lower() or 'physionet2012' in des.lower():
        return 'PhysioNet2012'
    if 'pems07' in setting.lower() or 'pems07' in des.lower():
        return 'PEMS07HighDim'
    if 'ecl' in setting.lower() or 'ecl' in des.lower():
        return 'ECL'
    if record.get('data') == 'window_npz':
        return 'MedicalRecords'
    return record.get('model_id', 'Unknown')


def collect_rows(results_root):
    rows = []
    for result_dir in sorted(results_root.iterdir()):
        if not result_dir.is_dir():
            continue
        metrics_path = result_dir / 'metrics.npy'
        if not metrics_path.exists():
            continue
        metrics_arr = np.load(metrics_path)
        metrics = {
            'mae': float(metrics_arr[0]),
            'mse': float(metrics_arr[1]),
            'rmse': float(metrics_arr[2]),
            'mape': float(metrics_arr[3]),
            'mspe': float(metrics_arr[4]),
        }
        metadata = load_metadata(result_dir)
        if metadata is None:
            metadata = infer_metadata_from_setting(result_dir.name, metrics)
        elif 'metrics' not in metadata:
            metadata['metrics'] = metrics

        description = str(metadata.get('des', '')).lower()
        if description in SKIP_DESCRIPTIONS or 'synthetic_highdim' in result_dir.name.lower():
            continue

        row = {
            'setting': metadata.get('setting', result_dir.name),
            'scenario': classify_run(metadata),
            'dataset': dataset_label(metadata),
            'model': metadata.get('model', ''),
            'model_id': metadata.get('model_id', ''),
            'data': metadata.get('data', ''),
            'des': metadata.get('des', ''),
            'seq_len': metadata.get('seq_len', None),
            'label_len': metadata.get('label_len', None),
            'pred_len': metadata.get('pred_len', None),
            'enc_in': metadata.get('enc_in', None),
            'e_layers': metadata.get('e_layers', None),
            'd_model': metadata.get('d_model', None),
            'd_ff': metadata.get('d_ff', None),
            'mae': metadata['metrics']['mae'],
            'mse': metadata['metrics']['mse'],
            'rmse': metadata['metrics']['rmse'],
            'mape': metadata['metrics']['mape'],
            'mspe': metadata['metrics']['mspe'],
        }
        rows.append(row)
    return rows


def write_markdown(df, path):
    columns = list(df.columns)
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('| ' + ' | '.join(columns) + ' |\n')
        handle.write('| ' + ' | '.join(['---'] * len(columns)) + ' |\n')
        for _, row in df.iterrows():
            values = []
            for value in row.tolist():
                if isinstance(value, float):
                    values.append(f'{value:.6f}')
                else:
                    values.append(str(value))
            handle.write('| ' + ' | '.join(values) + ' |\n')


def export_table(df, output_dir, stem):
    csv_path = output_dir / f'{stem}.csv'
    md_path = output_dir / f'{stem}.md'
    tex_path = output_dir / f'{stem}.tex'
    df.to_csv(csv_path, index=False)
    write_markdown(df, md_path)
    with open(tex_path, 'w', encoding='utf-8') as handle:
        handle.write(df.to_latex(index=False, float_format='%.6f'))


def main():
    args = parse_args()
    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(results_root)
    if not rows:
        raise FileNotFoundError(f'No metrics.npy files found under {results_root}.')

    all_runs = pd.DataFrame(rows).sort_values(['scenario', 'dataset', 'pred_len', 'setting'])
    export_table(all_runs, output_dir, 'all_runs')

    benchmark = all_runs[all_runs['scenario'] == 'benchmark'].copy()
    if not benchmark.empty:
        benchmark = benchmark.sort_values(['dataset', 'pred_len', 'setting'])
        export_table(
            benchmark[
                ['dataset', 'pred_len', 'model', 'seq_len', 'enc_in', 'e_layers', 'd_model', 'd_ff', 'mse', 'mae']
            ],
            output_dir,
            'benchmark_runs',
        )
        benchmark_avg = (
            benchmark.groupby('dataset')[['mse', 'mae', 'rmse', 'mape', 'mspe']]
            .mean()
            .reset_index()
            .sort_values('dataset')
        )
        export_table(benchmark_avg, output_dir, 'benchmark_averages')

    stress = all_runs[all_runs['scenario'].isin(['stress', 'smoke'])].copy()
    if not stress.empty:
        stress = stress.sort_values(['scenario', 'dataset', 'pred_len', 'setting'])
        export_table(
            stress[
                ['scenario', 'dataset', 'model', 'seq_len', 'pred_len', 'enc_in', 'mse', 'mae', 'setting']
            ],
            output_dir,
            'stress_runs',
        )


if __name__ == '__main__':
    main()
