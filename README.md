# Multivariate Time Series Forecasting
## Accepted as a poster @ EEML '26

This repository contains a focused iTransformer-based workflow for multivariate time series forecasting.

It keeps only the code used for:
- reproducing the `ECL`, `Traffic`, and `Weather` benchmark matrix
- evaluating a high-dimensional setting on `PEMS07`
- evaluating medical forecasting windows built from PhysioNet 2012 `P12`
- exporting reproducible result tables

## What Is Included

- `run.py`: training and evaluation entry point for the project
- `model/iTransformer.py`: iTransformer model used in all runs
- `data_provider/`: dataset loaders for benchmark CSVs, `PEMS` NPZ files, and windowed medical NPZ files
- `tools/run_benchmark_suite.py`: benchmark and stress-test runner
- `tools/generate_results_tables.py`: exports CSV, Markdown, and LaTeX result tables
- `tools/modal_benchmark_suite.py`: optional Modal runner for remote benchmark execution
- `tools/prepare_physionet2012_forecasting.py`: prepares PhysioNet 2012 `P12` forecasting windows
- `scripts/benchmarks/`: commands for the full benchmark workflow
- `scripts/multivariate_forecasting/HighDimPEMS07/`: high-dimensional evaluation
- `scripts/multivariate_forecasting/MedicalRecords/`: medical-record evaluation
- `scripts/smoke/`: short smoke tests

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Layout

Expected benchmark files:

- `./dataset/electricity/electricity.csv`
- `./dataset/traffic/traffic.csv`
- `./dataset/weather/weather.csv`
- `./dataset/PEMS/PEMS07.npz`

You can also point the workflow to an external dataset root with `DATASET_ROOT` or `--dataset-root`.

## Quick Start

Run the full benchmark and stress-test suite:

```bash
DATASET_ROOT=/path/to/iTransformer_datasets \
bash ./scripts/benchmarks/run_full_suite.sh --suite all
```

Run benchmarks only:

```bash
python3 tools/run_benchmark_suite.py \
  --suite benchmarks \
  --benchmarks ECL Traffic Weather \
  --pred-lens 96 192 336 720 \
  --dataset-root /path/to/iTransformer_datasets
```

Run the high-dimensional evaluation:

```bash
bash ./scripts/multivariate_forecasting/HighDimPEMS07/iTransformer.sh
```

Run the medical-record evaluation:

```bash
bash ./scripts/multivariate_forecasting/MedicalRecords/iTransformer.sh
```

Run smoke tests:

```bash
bash ./scripts/smoke/highdim_demo.sh
bash ./scripts/smoke/medical_demo.sh
```

Generate tables from completed runs:

```bash
bash ./scripts/benchmarks/generate_tables.sh
```

## Outputs

Generated tables are written to:

- `outputs/benchmark_tables/all_runs.{csv,md,tex}`
- `outputs/benchmark_tables/benchmark_runs.{csv,md,tex}`
- `outputs/benchmark_tables/benchmark_averages.{csv,md,tex}`
- `outputs/benchmark_tables/stress_runs.{csv,md,tex}`

## Notes

- Local datasets, checkpoints, results, outputs, and the paper directory are ignored by git.
- The repository is intentionally reduced to the code path used in the benchmark and real-data evaluation workflow.

## Attribution

This project is built on the public iTransformer implementation:

```bibtex
@article{liu2023itransformer,
  title={iTransformer: Inverted Transformers Are Effective for Time Series Forecasting},
  author={Liu, Yong and Hu, Tengge and Zhang, Haoran and Wu, Haixu and Wang, Shiyu and Ma, Lintao and Long, Mingsheng},
  journal={arXiv preprint arXiv:2310.06625},
  year={2023}
}
```
