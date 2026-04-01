import argparse
import os
import re
import zipfile
from pathlib import Path

import requests


FILE_ID = '1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot'
DRIVE_URL = 'https://drive.google.com/uc?export=download&id={file_id}'
DOWNLOAD_URL = 'https://drive.usercontent.google.com/download'
ARCHIVE_NAME = 'iTransformer_datasets.zip'

DATASETS = {
    'ECL': {
        'filenames': {'electricity.csv'},
        'output_dir': 'electricity',
    },
    'Traffic': {
        'filenames': {'traffic.csv'},
        'output_dir': 'traffic',
    },
    'Weather': {
        'filenames': {'weather.csv'},
        'output_dir': 'weather',
    },
    'PEMS': {
        'filenames': {'PEMS03.npz', 'PEMS04.npz', 'PEMS07.npz', 'PEMS08.npz'},
        'output_dir': 'PEMS',
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description='Download the official iTransformer benchmark bundle.')
    parser.add_argument('--datasets', nargs='*', default=['ECL', 'Traffic', 'Weather'])
    parser.add_argument('--archive-dir', default='./dataset/raw')
    parser.add_argument('--output-root', default='./dataset')
    parser.add_argument('--force-download', action='store_true')
    parser.add_argument('--force-extract', action='store_true')
    return parser.parse_args()


def ensure_google_drive_archive(archive_path: Path, force_download: bool):
    if archive_path.exists() and not force_download:
        print(f'Using existing archive: {archive_path}')
        return archive_path

    session = requests.Session()
    page = session.get(DRIVE_URL.format(file_id=FILE_ID), timeout=60)
    page.raise_for_status()

    confirm = re.search(r'name="confirm" value="([^"]+)"', page.text)
    uuid = re.search(r'name="uuid" value="([^"]+)"', page.text)
    if not confirm or not uuid:
        raise RuntimeError('Could not parse Google Drive confirmation tokens.')

    params = {
        'id': FILE_ID,
        'export': 'download',
        'confirm': confirm.group(1),
        'uuid': uuid.group(1),
    }
    response = session.get(DOWNLOAD_URL, params=params, stream=True, timeout=60)
    response.raise_for_status()

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with open(archive_path, 'wb') as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)

    print(f'Downloaded benchmark archive to {archive_path}')
    return archive_path


def extract_selected(archive_path: Path, output_root: Path, dataset_names, force_extract: bool):
    with zipfile.ZipFile(archive_path) as bundle:
        members = bundle.namelist()
        basename_to_member = {}
        for member in members:
            basename = Path(member).name
            basename_to_member.setdefault(basename, member)

        for dataset_name in dataset_names:
            spec = DATASETS[dataset_name]
            target_dir = output_root / spec['output_dir']
            target_dir.mkdir(parents=True, exist_ok=True)
            for filename in spec['filenames']:
                output_file = target_dir / filename
                if output_file.exists() and not force_extract:
                    print(f'Skipping existing file: {output_file}')
                    continue
                member = basename_to_member.get(filename)
                if member is None:
                    raise FileNotFoundError(f'{filename} not found in archive {archive_path}.')
                with bundle.open(member) as source, open(output_file, 'wb') as destination:
                    destination.write(source.read())
                print(f'Extracted {filename} -> {output_file}')


def main():
    args = parse_args()
    unknown = [name for name in args.datasets if name not in DATASETS]
    if unknown:
        raise ValueError(f'Unknown datasets requested: {unknown}')

    archive_dir = Path(args.archive_dir)
    output_root = Path(args.output_root)
    archive_path = archive_dir / ARCHIVE_NAME
    ensure_google_drive_archive(archive_path, args.force_download)
    extract_selected(archive_path, output_root, args.datasets, args.force_extract)


if __name__ == '__main__':
    main()
