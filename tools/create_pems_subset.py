import argparse
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description='Create a smaller subset of a real PEMS npz file.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', type=int, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    blob = np.load(args.input, allow_pickle=True)
    payload = {}
    for key in blob.files:
        value = blob[key]
        if key == 'data':
            payload[key] = value[:args.rows]
        else:
            payload[key] = value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    print(f'Saved {args.output}')
    print(f'Subset shape: {payload["data"].shape}')


if __name__ == '__main__':
    main()
