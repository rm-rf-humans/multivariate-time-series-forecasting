import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.prepare_medical_windows import build_windows, fill_missing, split_patients


FIGSHARE_ARTICLE_API = 'https://api.figshare.com/v2/articles/19514341'
FIGSHARE_FILE_NAME = 'P12data.zip'
BLACKLIST = {
    '140501',
    '150649',
    '140936',
    '143656',
    '141264',
    '145611',
    '142998',
    '147514',
    '142731',
    '150309',
    '155655',
    '156254',
}
BASE_TIME = pd.Timestamp('2000-01-01')


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare PhysioNet 2012 P12 forecasting windows.')
    parser.add_argument('--root-dir', type=Path, default=Path('./data/physionet2012'))
    parser.add_argument('--output', type=Path, default=Path('./data/physionet2012/physionet2012_windows.npz'))
    parser.add_argument('--seq-len', type=int, default=24)
    parser.add_argument('--label-len', type=int, default=12)
    parser.add_argument('--pred-len', type=int, default=12)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--freq', type=str, default='1h')
    parser.add_argument('--fill-method', choices=['ffill_zero', 'ffill_bfill', 'zero'], default='ffill_zero')
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--split-id', type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument('--random-split', action='store_true')
    parser.add_argument('--max-patients', type=int, default=0, help='Optional cap for fast smoke tests.')
    parser.add_argument('--force-download', action='store_true')
    parser.add_argument('--force-prepare', action='store_true')
    return parser.parse_args()


def resolve_figshare_download():
    response = requests.get(FIGSHARE_ARTICLE_API, timeout=60)
    response.raise_for_status()
    article = response.json()
    for file_info in article.get('files', []):
        if file_info.get('name') == FIGSHARE_FILE_NAME:
            return file_info['download_url'], file_info.get('supplied_md5', '')
    raise FileNotFoundError(f'Could not find {FIGSHARE_FILE_NAME} in Figshare article metadata.')


def download_if_needed(destination: Path, force_download: bool):
    if destination.exists() and not force_download:
        return destination

    url, _ = resolve_figshare_download()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        downloaded_mb = 0
        with open(destination, 'wb') as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded_mb += 1
                if downloaded_mb % 20 == 0:
                    print(f'Downloaded {downloaded_mb} MB of {FIGSHARE_FILE_NAME}')
    print(f'Downloaded {destination}')
    return destination


def extract_if_needed(archive_path: Path, root_dir: Path, force_prepare: bool):
    dataset_dir = root_dir / 'P12data'
    required_path = dataset_dir / 'processed_data' / 'P_list.npy'
    if required_path.exists() and not force_prepare:
        return dataset_dir

    root_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as bundle:
        bundle.extractall(root_dir)
    print(f'Extracted {archive_path.name} -> {dataset_dir}')
    return dataset_dir


def load_processed_patients(dataset_dir: Path):
    p_list_path = dataset_dir / 'processed_data' / 'P_list.npy'
    ts_params_path = dataset_dir / 'processed_data' / 'ts_params.npy'
    p_list = np.load(p_list_path, allow_pickle=True)
    feature_columns = [str(item) for item in np.load(ts_params_path, allow_pickle=True).tolist()]

    filtered_patients = []
    patient_order = []
    for raw_patient in p_list:
        patient = raw_patient.item() if hasattr(raw_patient, 'item') else raw_patient
        patient_id = str(patient['id'])
        if patient_id in BLACKLIST:
            continue
        filtered_patients.append(patient)
        patient_order.append(patient_id)
    return filtered_patients, patient_order, feature_columns


def load_official_split(dataset_dir: Path, split_id: int, patient_order):
    split_path = dataset_dir / 'splits' / f'phy12_split{split_id}.npy'
    if not split_path.exists():
        split_path = dataset_dir / 'splits' / f'phy12_split_subset{split_id}.npy'
    if not split_path.exists():
        raise FileNotFoundError(f'Could not find official split file for split {split_id}.')

    split_indices = np.load(split_path, allow_pickle=True)
    split_ids = {}
    for split_name, indices in zip(['train', 'val', 'test'], split_indices):
        split_ids[split_name] = [patient_order[int(index)] for index in indices if int(index) < len(patient_order)]
    return split_ids, split_path.name


def subsample_splits(split_ids, max_patients, seed):
    total = sum(len(ids) for ids in split_ids.values())
    if max_patients <= 0 or max_patients >= total:
        return split_ids

    rng = np.random.default_rng(seed)
    split_names = ['train', 'val', 'test']
    counts = {name: 0 for name in split_names}
    non_empty = [name for name in split_names if split_ids[name]]

    if max_patients >= len(non_empty):
        for name in non_empty:
            counts[name] = 1

    remaining = max_patients - sum(counts.values())
    if remaining > 0:
        weights = np.array([len(split_ids[name]) for name in split_names], dtype=float)
        if weights.sum() > 0:
            weights /= weights.sum()
            raw = remaining * weights
            extra = np.floor(raw).astype(int)
            for name, value in zip(split_names, extra):
                counts[name] += int(value)
            shortfall = max_patients - sum(counts.values())
            remainders = raw - extra
            for index in np.argsort(-remainders):
                if shortfall == 0:
                    break
                if split_ids[split_names[index]]:
                    counts[split_names[index]] += 1
                    shortfall -= 1

    sampled = {}
    for name in split_names:
        current = list(split_ids[name])
        if not current or counts[name] >= len(current):
            sampled[name] = current
            continue
        shuffled = np.array(current, dtype=object)
        rng.shuffle(shuffled)
        chosen = set(shuffled[:counts[name]].tolist())
        sampled[name] = [patient_id for patient_id in current if patient_id in chosen]
    return sampled


def ensure_non_empty_splits(split_ids):
    split_ids = {name: list(ids) for name, ids in split_ids.items()}
    if not split_ids['val'] and len(split_ids['train']) > 1:
        split_ids['val'].append(split_ids['train'].pop())
    if not split_ids['test'] and len(split_ids['val']) > 1:
        split_ids['test'].append(split_ids['val'].pop())
    if not split_ids['test'] and len(split_ids['train']) > 1:
        split_ids['test'].append(split_ids['train'].pop())
    return split_ids


def build_patient_arrays(patients, selected_ids, feature_columns, freq, fill_method, min_steps):
    feature_set = set(feature_columns)
    selected = set(selected_ids) if selected_ids is not None else None
    patient_arrays = {}
    patient_start_times = {}

    for index, patient in enumerate(patients, start=1):
        patient_id = str(patient['id'])
        if selected is not None and patient_id not in selected:
            continue

        rows = []
        for _, _, total_minutes, variable, value in patient['ts']:
            if variable not in feature_set:
                continue
            numeric = pd.to_numeric(value, errors='coerce')
            if pd.isna(numeric):
                continue
            rows.append(
                (
                    BASE_TIME + pd.Timedelta(minutes=float(total_minutes)),
                    str(variable),
                    float(numeric),
                )
            )

        if not rows:
            continue

        frame = pd.DataFrame(rows, columns=['timestamp', 'variable', 'value'])
        pivot = frame.pivot_table(index='timestamp', columns='variable', values='value', aggfunc='mean')
        pivot = pivot.reindex(columns=feature_columns).sort_index()
        regular = pivot.resample(freq).mean()
        regular = fill_missing(regular, fill_method)
        if len(regular) < min_steps:
            continue

        patient_arrays[patient_id] = regular.to_numpy(dtype=np.float32)
        patient_start_times[patient_id] = regular.index.min()

        if index % 1000 == 0:
            print(f'Prepared {index} patients...')

    if not patient_arrays:
        raise ValueError('No patients produced enough timesteps for the requested window lengths.')
    return patient_arrays, patient_start_times


def main():
    args = parse_args()
    if not 0 < args.train_ratio < 1:
        raise ValueError('train-ratio must be in (0, 1).')
    if not 0 <= args.val_ratio < 1:
        raise ValueError('val-ratio must be in [0, 1).')
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError('train-ratio + val-ratio must be < 1.')

    archive_dir = args.root_dir / 'downloads'
    archive_path = download_if_needed(archive_dir / FIGSHARE_FILE_NAME, args.force_download)
    dataset_dir = extract_if_needed(archive_path, args.root_dir, args.force_prepare)
    patients, patient_order, feature_columns = load_processed_patients(dataset_dir)

    min_steps = args.seq_len + args.pred_len
    split_source = 'random'

    if args.random_split:
        selected_ids = None
        if args.max_patients > 0 and args.max_patients < len(patient_order):
            rng = np.random.default_rng(args.seed)
            sampled = np.array(patient_order, dtype=object)
            rng.shuffle(sampled)
            selected_ids = sampled[:args.max_patients].tolist()
    else:
        split_ids, split_source = load_official_split(dataset_dir, args.split_id, patient_order)
        split_ids = subsample_splits(split_ids, args.max_patients, args.seed)
        selected_ids = [patient_id for ids in split_ids.values() for patient_id in ids]

    patient_arrays, patient_start_times = build_patient_arrays(
        patients,
        selected_ids=selected_ids,
        feature_columns=feature_columns,
        freq=args.freq,
        fill_method=args.fill_method,
        min_steps=min_steps,
    )

    if args.random_split:
        split_ids = split_patients(patient_arrays.keys(), args.train_ratio, args.val_ratio, args.seed)
    else:
        split_ids = {
            split_name: [patient_id for patient_id in ids if patient_id in patient_arrays]
            for split_name, ids in split_ids.items()
        }
        split_ids = ensure_non_empty_splits(split_ids)

    payload = {
        'feature_names': np.array(feature_columns, dtype=object),
        'metadata_json': np.array(
            json.dumps(
                {
                    'dataset': 'PhysioNet2012',
                    'variant': 'P12',
                    'source': 'Figshare Raindrop processed release',
                    'freq': args.freq,
                    'fill_method': args.fill_method,
                    'seq_len': args.seq_len,
                    'label_len': args.label_len,
                    'pred_len': args.pred_len,
                    'split_source': split_source,
                    'split_id': args.split_id,
                    'max_patients': args.max_patients,
                }
            ),
            dtype=object,
        ),
    }

    for split_name in ['train', 'val', 'test']:
        split_patient_ids = split_ids[split_name]
        x, y, owners = build_windows(
            patient_arrays,
            split_patient_ids,
            seq_len=args.seq_len,
            label_len=args.label_len,
            pred_len=args.pred_len,
            stride=args.stride,
        )
        payload[f'x_{split_name}'] = x
        payload[f'y_{split_name}'] = y
        payload[f'patient_ids_{split_name}'] = owners
        payload[f'patient_starts_{split_name}'] = np.array(
            [str(patient_start_times[patient_id]) for patient_id in split_patient_ids],
            dtype=object,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    print(f'Saved forecasting windows to {args.output}')
    print('Window counts:', {split: int(payload[f'x_{split}'].shape[0]) for split in ['train', 'val', 'test']})


if __name__ == '__main__':
    main()
