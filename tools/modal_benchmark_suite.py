from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

from tools.benchmark_suite_config import BENCHMARKS, DEFAULT_PRED_LENS, build_benchmark_spec


REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_REPO_ROOT = "/root/iTransformer-project"
REMOTE_DATASET_ROOT = "/modal-datasets"
REMOTE_OUTPUT_ROOT = "/modal-output"
DATASET_VOLUME_NAME = "itransformer-benchmark-datasets"
OUTPUT_VOLUME_NAME = "itransformer-benchmark-results"
REPO_IGNORE = [
    ".git",
    "__pycache__",
    ".DS_Store",
    "dataset",
    "data",
    "checkpoints",
    "results",
    "outputs",
    "test_results",
]
REMOTE_PACKAGES = [
    "einops==0.8.2",
    "matplotlib==3.7.0",
    "numpy==1.23.5",
    "pandas==1.5.3",
    "scikit-learn==1.2.2",
]

image = (
    modal.Image.from_registry("pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime")
    .pip_install(*REMOTE_PACKAGES)
    .add_local_dir(str(REPO_ROOT), REMOTE_REPO_ROOT, copy=True, ignore=REPO_IGNORE)
    .workdir(REMOTE_REPO_ROOT)
)

app = modal.App("itransformer-benchmark-suite")
dataset_volume = modal.Volume.from_name(DATASET_VOLUME_NAME, create_if_missing=True)
output_volume = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=True)
REMOTE_GPU_CONFIG = {
    "A10G": "A10G",
    "H100": "H100",
    "B200": "B200",
}


@dataclass(frozen=True)
class BenchmarkRun:
    dataset: str
    pred_len: int

    @property
    def key(self) -> str:
        return f"{self.dataset}_{self.pred_len}"


def build_setting_name(spec: dict[str, Any]) -> str:
    return (
        f"{spec['model_id']}_iTransformer_{spec['data']}_{spec['features']}"
        f"_sl{spec['seq_len']}_ll{spec['label_len']}_pl{spec['pred_len']}"
        f"_dm{spec['d_model']}_nh{spec['n_heads']}_el{spec['e_layers']}_dl{spec['d_layers']}"
        f"_df{spec['d_ff']}_fc1_ebtimeF_dt{spec['des']}_projection_0"
    )


def local_result_metrics_path(spec: dict[str, Any]) -> Path:
    return REPO_ROOT / "results" / build_setting_name(spec) / "metrics.npy"


def local_dataset_dir(dataset_root: Path, spec: dict[str, Any]) -> Path:
    return dataset_root / Path(spec["root_path"]).name


def remote_dataset_dir(spec: dict[str, Any]) -> str:
    return f"{REMOTE_DATASET_ROOT}/{Path(spec['root_path']).name}"


def upload_datasets(dataset_root: Path, benchmark_names: list[str], force: bool) -> None:
    dataset_root = dataset_root.resolve()
    with dataset_volume.batch_upload(force=force) as batch:
        for benchmark_name in benchmark_names:
            spec = BENCHMARKS[benchmark_name]
            source_dir = local_dataset_dir(dataset_root, spec)
            source_file = source_dir / spec["data_path"]
            if not source_file.exists():
                raise FileNotFoundError(f"Missing benchmark file: {source_file}")
            batch.put_directory(str(source_dir), f"/{source_dir.name}")


def sync_remote_results(run_name: str, sync_checkpoints: bool) -> None:
    subprocess.run(
        [
            "modal",
            "volume",
            "get",
            OUTPUT_VOLUME_NAME,
            f"runs/{run_name}/results",
            str(REPO_ROOT),
            "--force",
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    if sync_checkpoints:
        subprocess.run(
            [
                "modal",
                "volume",
                "get",
                OUTPUT_VOLUME_NAME,
                f"runs/{run_name}/checkpoints",
                str(REPO_ROOT),
                "--force",
            ],
            check=True,
            cwd=REPO_ROOT,
        )
    local_summary_dir = REPO_ROOT / "outputs" / "modal_runs" / run_name
    local_summary_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "modal",
            "volume",
            "get",
            OUTPUT_VOLUME_NAME,
            f"runs/{run_name}/summaries",
            str(local_summary_dir / "summaries"),
            "--force",
        ],
        check=True,
        cwd=REPO_ROOT,
    )


def refresh_local_outputs(report_output: str) -> None:
    subprocess.run(["python3", "tools/generate_results_tables.py"], check=True, cwd=REPO_ROOT)
    subprocess.run(
        ["python3", "tools/write_benchmark_report.py", "--output", report_output],
        check=True,
        cwd=REPO_ROOT,
    )


def _run_benchmark_remote_impl(
    spec: dict[str, Any],
    run_name: str,
    gpu_tier: str,
    train_epochs: int = 10,
    itr: int = 1,
    patience: int = 3,
    num_workers: int = 0,
) -> dict[str, Any]:
    import numpy as np

    os.chdir(REMOTE_REPO_ROOT)

    setting = build_setting_name(spec)
    remote_root_path = remote_dataset_dir(spec)
    command = [
        "python",
        "-u",
        "run.py",
        "--is_training",
        "1",
        "--model_id",
        spec["model_id"],
        "--model",
        "iTransformer",
        "--data",
        spec["data"],
        "--root_path",
        remote_root_path,
        "--data_path",
        spec["data_path"],
        "--features",
        spec["features"],
        "--seq_len",
        str(spec["seq_len"]),
        "--label_len",
        str(spec["label_len"]),
        "--pred_len",
        str(spec["pred_len"]),
        "--enc_in",
        str(spec["enc_in"]),
        "--dec_in",
        str(spec["dec_in"]),
        "--c_out",
        str(spec["c_out"]),
        "--e_layers",
        str(spec["e_layers"]),
        "--d_layers",
        str(spec["d_layers"]),
        "--d_model",
        str(spec["d_model"]),
        "--d_ff",
        str(spec["d_ff"]),
        "--n_heads",
        str(spec["n_heads"]),
        "--batch_size",
        str(spec["batch_size"]),
        "--learning_rate",
        str(spec["learning_rate"]),
        "--train_epochs",
        str(train_epochs),
        "--patience",
        str(patience),
        "--num_workers",
        str(num_workers),
        "--itr",
        str(itr),
        "--seed",
        "2023",
        "--use_gpu",
        "true",
        "--gpu",
        "0",
        "--des",
        spec["des"],
    ]

    print("[remote-run]", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=REMOTE_REPO_ROOT, env=os.environ.copy())

    local_result_dir = Path(REMOTE_REPO_ROOT) / "results" / setting
    remote_result_dir = Path(REMOTE_OUTPUT_ROOT) / "runs" / run_name / "results" / setting
    remote_result_dir.parent.mkdir(parents=True, exist_ok=True)
    if remote_result_dir.exists():
        shutil.rmtree(remote_result_dir)
    shutil.copytree(local_result_dir, remote_result_dir)

    local_checkpoint_dir = Path(REMOTE_REPO_ROOT) / "checkpoints" / setting
    if local_checkpoint_dir.exists():
        remote_checkpoint_dir = Path(REMOTE_OUTPUT_ROOT) / "runs" / run_name / "checkpoints" / setting
        remote_checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
        if remote_checkpoint_dir.exists():
            shutil.rmtree(remote_checkpoint_dir)
        shutil.copytree(local_checkpoint_dir, remote_checkpoint_dir)

    metrics = np.load(local_result_dir / "metrics.npy")
    summary = {
        "setting": setting,
        "dataset": spec["name"],
        "pred_len": spec["pred_len"],
        "gpu": gpu_tier,
        "train_epochs": train_epochs,
        "metrics": {
            "mae": float(metrics[0]),
            "mse": float(metrics[1]),
            "rmse": float(metrics[2]),
            "mape": float(metrics[3]),
            "mspe": float(metrics[4]),
        },
    }
    summary_dir = Path(REMOTE_OUTPUT_ROOT) / "runs" / run_name / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_dir / f"{setting}.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    output_volume.commit()
    return summary


@app.function(
    image=image,
    gpu="A10G",
    cpu=8,
    memory=32768,
    timeout=60 * 60 * 6,
    env={
        "MKL_THREADING_LAYER": "GNU",
        "MPLBACKEND": "Agg",
    },
    volumes={
        REMOTE_DATASET_ROOT: dataset_volume,
        REMOTE_OUTPUT_ROOT: output_volume,
    },
)
def run_benchmark_remote_a10g(
    spec: dict[str, Any],
    run_name: str,
    train_epochs: int = 10,
    itr: int = 1,
    patience: int = 3,
    num_workers: int = 0,
) -> dict[str, Any]:
    return _run_benchmark_remote_impl(
        spec,
        run_name=run_name,
        gpu_tier="A10G",
        train_epochs=train_epochs,
        itr=itr,
        patience=patience,
        num_workers=num_workers,
    )


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=60 * 60 * 6,
    env={
        "MKL_THREADING_LAYER": "GNU",
        "MPLBACKEND": "Agg",
    },
    volumes={
        REMOTE_DATASET_ROOT: dataset_volume,
        REMOTE_OUTPUT_ROOT: output_volume,
    },
)
def run_benchmark_remote_h100(
    spec: dict[str, Any],
    run_name: str,
    train_epochs: int = 10,
    itr: int = 1,
    patience: int = 3,
    num_workers: int = 0,
) -> dict[str, Any]:
    return _run_benchmark_remote_impl(
        spec,
        run_name=run_name,
        gpu_tier="H100",
        train_epochs=train_epochs,
        itr=itr,
        patience=patience,
        num_workers=num_workers,
    )


@app.function(
    image=image,
    gpu="B200",
    cpu=8,
    memory=32768,
    timeout=60 * 60 * 6,
    env={
        "MKL_THREADING_LAYER": "GNU",
        "MPLBACKEND": "Agg",
    },
    volumes={
        REMOTE_DATASET_ROOT: dataset_volume,
        REMOTE_OUTPUT_ROOT: output_volume,
    },
)
def run_benchmark_remote_b200(
    spec: dict[str, Any],
    run_name: str,
    train_epochs: int = 10,
    itr: int = 1,
    patience: int = 3,
    num_workers: int = 0,
) -> dict[str, Any]:
    return _run_benchmark_remote_impl(
        spec,
        run_name=run_name,
        gpu_tier="B200",
        train_epochs=train_epochs,
        itr=itr,
        patience=patience,
        num_workers=num_workers,
    )


@app.local_entrypoint()
def main(
    dataset_root: str = str(REPO_ROOT / "dataset"),
    train_epochs: int = 10,
    patience: int = 3,
    num_workers: int = 0,
    itr: int = 1,
    benchmarks: str = "ECL,Traffic,Weather",
    pred_lens: str = "96,192,336,720",
    gpu: str = "H100",
    run_name: str = "",
    force_upload: bool = True,
    skip_existing: bool = True,
    sync_checkpoints: bool = False,
) -> None:
    benchmark_names = [item.strip() for item in benchmarks.split(",") if item.strip()]
    pred_len_values = [int(item.strip()) for item in pred_lens.split(",") if item.strip()]
    if not run_name:
        run_name = datetime.now(timezone.utc).strftime("modal-benchmarks-%Y%m%d-%H%M%S")

    invalid_benchmarks = [name for name in benchmark_names if name not in BENCHMARKS]
    if invalid_benchmarks:
        raise ValueError(f"Unknown benchmarks: {invalid_benchmarks}")

    gpu = gpu.upper()
    if gpu not in REMOTE_GPU_CONFIG:
        raise ValueError(f"Unsupported GPU tier: {gpu}. Choose from {sorted(REMOTE_GPU_CONFIG)}")

    remote_function_by_gpu = {
        "A10G": run_benchmark_remote_a10g,
        "H100": run_benchmark_remote_h100,
        "B200": run_benchmark_remote_b200,
    }
    remote_function = remote_function_by_gpu[gpu]

    upload_datasets(Path(dataset_root), benchmark_names, force=force_upload)

    calls: list[tuple[BenchmarkRun, modal.FunctionCall]] = []
    for benchmark_name in benchmark_names:
        for pred_len in pred_len_values:
            spec = build_benchmark_spec(benchmark_name, pred_len)
            if skip_existing and local_result_metrics_path(spec).exists():
                print(
                    f"[skip] {benchmark_name}_{pred_len} existing local result "
                    f"{local_result_metrics_path(spec)}",
                    flush=True,
                )
                continue
            calls.append(
                (
                    BenchmarkRun(benchmark_name, pred_len),
                    remote_function.spawn(
                        spec,
                        run_name=run_name,
                        train_epochs=train_epochs,
                        itr=itr,
                        patience=patience,
                        num_workers=num_workers,
                    ),
                )
            )

    summaries: list[dict[str, Any]] = []
    failures: list[str] = []
    for benchmark_run, call in calls:
        try:
            summary = call.get()
            summaries.append(summary)
            metrics = summary["metrics"]
            print(
                f"[done] {benchmark_run.key} mse={metrics['mse']:.6f} mae={metrics['mae']:.6f}",
                flush=True,
            )
        except Exception as exc:  # pragma: no cover - operational error handling
            failures.append(f"{benchmark_run.key}: {exc}")
            print(f"[failed] {benchmark_run.key}: {exc}", flush=True)

    sync_remote_results(run_name, sync_checkpoints=sync_checkpoints)
    report_output = str(REPO_ROOT / "outputs" / "benchmark_report.md")
    refresh_local_outputs(report_output)

    summary_dir = REPO_ROOT / "outputs" / "modal_runs" / run_name
    summary_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_dir / "run_summary.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "run_name": run_name,
                "gpu": gpu,
                "benchmarks": benchmark_names,
                "pred_lens": pred_len_values,
                "train_epochs": train_epochs,
                "completed": summaries,
                "failures": failures,
            },
            handle,
            indent=2,
        )

    if failures:
        raise RuntimeError("Some Modal benchmark runs failed:\n" + "\n".join(failures))

    print(f"[complete] run_name={run_name}", flush=True)
