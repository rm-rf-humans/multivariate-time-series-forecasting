import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare patient-level forecasting windows from medical records.')
    parser.add_argument('--input', type=Path, required=True, help='Input CSV path.')
    parser.add_argument('--output', type=Path, required=True, help='Output NPZ path.')
    parser.add_argument('--input-format', choices=['long', 'wide'], default='long')
    parser.add_argument('--patient-col', type=str, default='patient_id')
    parser.add_argument('--time-col', type=str, default='timestamp')
    parser.add_argument('--variable-col', type=str, default='variable')
    parser.add_argument('--value-col', type=str, default='value')
    parser.add_argument('--freq', type=str, default='1h', help='Resampling frequency.')
    parser.add_argument('--seq-len', type=int, required=True)
    parser.add_argument('--label-len', type=int, required=True)
    parser.add_argument('--pred-len', type=int, required=True)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--top-k-features', type=int, default=0, help='0 keeps all features.')
    parser.add_argument('--min-steps-per-patient', type=int, default=0)
    parser.add_argument(
        '--fill-method',
        choices=['ffill_zero', 'ffill_bfill', 'zero'],
        default='ffill_zero',
    )
    return parser.parse_args()


def to_wide(frame, args):
    frame = frame.copy()
    frame[args.time_col] = pd.to_datetime(frame[args.time_col])

    if args.input_format == 'long':
        pivot = frame.pivot_table(
            index=[args.patient_col, args.time_col],
            columns=args.variable_col,
            values=args.value_col,
            aggfunc='mean',
        )
        wide = pivot.reset_index()
    else:
        wide = frame

    wide = wide.sort_values([args.patient_col, args.time_col]).reset_index(drop=True)
    feature_columns = [col for col in wide.columns if col not in {args.patient_col, args.time_col}]

    if args.top_k_features > 0 and len(feature_columns) > args.top_k_features:
        counts = wide[feature_columns].notna().sum().sort_values(ascending=False)
        feature_columns = list(counts.head(args.top_k_features).index)
        wide = wide[[args.patient_col, args.time_col] + feature_columns]

    return wide, feature_columns


def fill_missing(frame, method):
    if method == 'zero':
        return frame.fillna(0.0)
    if method == 'ffill_bfill':
        return frame.ffill().bfill().fillna(0.0)
    return frame.ffill().fillna(0.0)


def regularize_patients(wide, feature_columns, args):
    min_steps = args.min_steps_per_patient or (args.seq_len + args.pred_len)
    patient_arrays = {}
    patient_start_times = {}

    for patient_id, group in wide.groupby(args.patient_col):
        indexed = group.drop(columns=[args.patient_col]).set_index(args.time_col).sort_index()
        indexed = indexed.groupby(level=0).mean()
        regular = indexed[feature_columns].resample(args.freq).mean()
        regular = fill_missing(regular, args.fill_method)
        if len(regular) < min_steps:
            continue
        patient_arrays[patient_id] = regular.to_numpy(dtype=np.float32)
        patient_start_times[patient_id] = regular.index.min()

    if not patient_arrays:
        raise ValueError('No patients produced enough timesteps for the requested window lengths.')
    return patient_arrays, patient_start_times


def split_patients(patient_ids, train_ratio, val_ratio, seed):
    rng = np.random.default_rng(seed)
    patient_ids = np.array(sorted(patient_ids))
    rng.shuffle(patient_ids)

    train_end = max(1, int(len(patient_ids) * train_ratio))
    val_end = max(train_end + 1, int(len(patient_ids) * (train_ratio + val_ratio)))
    val_end = min(val_end, len(patient_ids) - 1) if len(patient_ids) > 2 else len(patient_ids)

    train_ids = patient_ids[:train_end]
    val_ids = patient_ids[train_end:val_end]
    test_ids = patient_ids[val_end:]

    if len(val_ids) == 0:
        val_ids = train_ids[-1:]
        train_ids = train_ids[:-1]
    if len(test_ids) == 0:
        test_ids = val_ids[-1:]
        val_ids = val_ids[:-1]

    return {
        'train': list(train_ids),
        'val': list(val_ids),
        'test': list(test_ids),
    }


def build_windows(arrays, patient_ids, seq_len, label_len, pred_len, stride):
    x_windows = []
    y_windows = []
    owner_ids = []
    total_window = seq_len + pred_len
    for patient_id in patient_ids:
        values = arrays[patient_id]
        for start in range(0, values.shape[0] - total_window + 1, stride):
            seq_x = values[start:start + seq_len]
            seq_y = values[start + seq_len - label_len:start + seq_len + pred_len]
            x_windows.append(seq_x)
            y_windows.append(seq_y)
            owner_ids.append(patient_id)

    if not x_windows:
        feature_dim = next(iter(arrays.values())).shape[1]
        return (
            np.zeros((0, seq_len, feature_dim), dtype=np.float32),
            np.zeros((0, label_len + pred_len, feature_dim), dtype=np.float32),
            np.array([], dtype=object),
        )

    return (
        np.stack(x_windows).astype(np.float32),
        np.stack(y_windows).astype(np.float32),
        np.array(owner_ids, dtype=object),
    )


def main():
    args = parse_args()
    if not 0 < args.train_ratio < 1:
        raise ValueError('train-ratio must be in (0, 1).')
    if not 0 <= args.val_ratio < 1:
        raise ValueError('val-ratio must be in [0, 1).')
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError('train-ratio + val-ratio must be < 1.')

    frame = pd.read_csv(args.input)
    wide, feature_columns = to_wide(frame, args)
    patient_arrays, patient_start_times = regularize_patients(wide, feature_columns, args)
    splits = split_patients(patient_arrays.keys(), args.train_ratio, args.val_ratio, args.seed)

    payload = {
        'feature_names': np.array(feature_columns, dtype=object),
        'metadata_json': np.array(
            json.dumps(
                {
                    'freq': args.freq,
                    'fill_method': args.fill_method,
                    'seq_len': args.seq_len,
                    'label_len': args.label_len,
                    'pred_len': args.pred_len,
                }
            ),
            dtype=object,
        ),
    }

    for split_name, split_ids in splits.items():
        x, y, owners = build_windows(
            patient_arrays,
            split_ids,
            seq_len=args.seq_len,
            label_len=args.label_len,
            pred_len=args.pred_len,
            stride=args.stride,
        )
        payload[f'x_{split_name}'] = x
        payload[f'y_{split_name}'] = y
        payload[f'patient_ids_{split_name}'] = owners
        payload[f'patient_starts_{split_name}'] = np.array(
            [str(patient_start_times[pid]) for pid in split_ids],
            dtype=object,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)

    summary = {
        split: int(payload[f'x_{split}'].shape[0]) for split in ['train', 'val', 'test']
    }
    print(f'Saved {args.output}')
    print(f'Feature count: {len(feature_columns)}')
    print(f'Window counts: {summary}')


if __name__ == '__main__':
    main()
