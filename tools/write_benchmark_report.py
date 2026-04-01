import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Write a concise benchmark report from generated tables.")
    parser.add_argument("--tables-dir", default="./outputs/benchmark_tables")
    parser.add_argument("--output", default="./outputs/benchmark_report.md")
    return parser.parse_args()


def fmt(value: float) -> str:
    return f"{value:.4f}"


def df_to_markdown(df: pd.DataFrame) -> str:
    columns = [str(column) for column in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for value in row.tolist():
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_summary(benchmark_df: pd.DataFrame, stress_df: pd.DataFrame) -> str:
    benchmark_df = benchmark_df.sort_values(["dataset", "pred_len"])
    benchmark_chunks = []
    for _, row in benchmark_df.iterrows():
        benchmark_chunks.append(
            f"{row['dataset']}-{int(row['pred_len'])}: MSE {fmt(row['mse'])}, MAE {fmt(row['mae'])}"
        )

    sentence = (
        "We reimplemented iTransformer and reproduced its multivariate forecasting setup on the "
        "official ECL, Traffic, and Weather benchmarks across prediction horizons 96, 192, 336, "
        "and 720. Our benchmark runs produced the following final metrics: "
        + "; ".join(benchmark_chunks)
        + "."
    )

    if not stress_df.empty:
        stress_chunks = []
        for _, row in stress_df.iterrows():
            stress_chunks.append(
                f"{row['dataset']}: MSE {fmt(row['mse'])}, MAE {fmt(row['mae'])}"
            )
        sentence += (
            " We also evaluated transfer to harder settings with real-data stress tests on "
            + "; ".join(stress_chunks)
            + "."
        )

    sentence += " These runs were executed through a reproducible experiment pipeline with consistent result collection and reporting."
    return sentence


def main():
    args = parse_args()
    tables_dir = Path(args.tables_dir)
    output_path = Path(args.output)
    benchmark_path = tables_dir / "benchmark_runs.csv"
    stress_path = tables_dir / "stress_runs.csv"
    averages_path = tables_dir / "benchmark_averages.csv"

    if not benchmark_path.exists():
        raise FileNotFoundError(f"Missing benchmark table: {benchmark_path}")

    benchmark_df = pd.read_csv(benchmark_path)
    stress_df = pd.read_csv(stress_path) if stress_path.exists() else pd.DataFrame()
    averages_df = pd.read_csv(averages_path) if averages_path.exists() else pd.DataFrame()

    lines = [
        "# iTransformer Benchmark Report",
        "",
        "## Summary",
        build_summary(benchmark_df, stress_df),
        "",
        "## Benchmark Results",
        df_to_markdown(benchmark_df),
    ]

    if not averages_df.empty:
        lines.extend(
            [
                "",
                "## Benchmark Averages",
                df_to_markdown(averages_df),
            ]
        )

    if not stress_df.empty:
        lines.extend(
            [
                "",
                "## Stress Tests",
                df_to_markdown(stress_df),
            ]
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
