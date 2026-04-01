# Benchmark Workflow

This project is organized around a general benchmark-and-stress-test workflow:

1. reproduce the official iTransformer benchmark settings on `ECL`, `Traffic`, and `Weather`;
2. run stress tests on settings that should be harder or less natural for the architecture, especially a very high-dimensional sensor dataset and medical-record time series;
3. export clean result tables for reporting and comparison.

## Benchmark Dataset Layout

Place the official CSV files at:

- `./dataset/electricity/electricity.csv`
- `./dataset/traffic/traffic.csv`
- `./dataset/weather/weather.csv`
- `./dataset/PEMS/PEMS07.npz`

You can also point the suite directly at an external bundle such as `/path/to/iTransformer_datasets` by passing `--dataset-root` or exporting `DATASET_ROOT`.

## Run The Full Suite

```bash
DATASET_ROOT=/path/to/iTransformer_datasets \
bash ./scripts/benchmarks/run_full_suite.sh --suite all --use-gpu --gpu 0
```

Useful options:

- `--suite benchmarks` to run only `ECL`, `Traffic`, and `Weather`
- `--suite stress` to run only `PEMS07HighDim` and `PhysioNet2012`
- `--train-epochs 1 --dry-run` to verify commands without executing them
- `--skip-existing` to avoid rerunning completed experiments

## Run Benchmarks Only

```bash
python3 tools/run_benchmark_suite.py \
  --suite benchmarks \
  --benchmarks ECL Traffic Weather \
  --pred-lens 96 192 336 720 \
  --dataset-root /path/to/iTransformer_datasets
```

## Run Stress Tests Only

```bash
python3 tools/run_benchmark_suite.py \
  --suite stress \
  --stress-tests PEMS07HighDim PhysioNet2012 \
  --dataset-root /path/to/iTransformer_datasets
```

## Generate Result Tables

```bash
bash ./scripts/benchmarks/generate_tables.sh
```

This writes:

- `outputs/benchmark_tables/all_runs.{csv,md,tex}`
- `outputs/benchmark_tables/benchmark_runs.{csv,md,tex}`
- `outputs/benchmark_tables/benchmark_averages.{csv,md,tex}`
- `outputs/benchmark_tables/stress_runs.{csv,md,tex}`

## Notes

- Benchmark runs save machine-readable metadata in each `results/<setting>/metadata.json`.
- The medical-record pipeline now downloads the processed PhysioNet 2012 `P12` release from Figshare and reuses its fixed train/val/test splits by default.
- `tools/prepare_medical_windows.py` remains available for other real clinical datasets if you want to swap in a different medical source.
- The stress tests are intended to surface transfer limitations, not to mimic the exact evaluation protocol of the original paper.
