"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-29 14:06:17
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-02 13:47:51
FilePath: /code_cc/projects/robot_learning/robot_learning/dora_node/vlm/benchmark/analyze_benchmark.py
Description:
VLM Benchmark Analysis Tool

This module analyzes the results of VLM benchmarks by:
- Loading and comparing multiple benchmark CSV files
- Generating visualizations of key metrics
- Identifying common failure cases
- Creating summary reports
"""

import os
import glob
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Environment variables
LOGS_DIR: str = os.getenv("LOGS_DIR", "logs")
OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "analysis_output")


def load_benchmark_files() -> list[pd.DataFrame]:
    """Load all benchmark CSV files from the logs directory.

    Returns:
        List of DataFrames containing benchmark results
    """
    log_path = Path(LOGS_DIR)
    if not log_path.exists():
        raise FileNotFoundError(f"Logs directory {LOGS_DIR} not found")

    # Find all CSV files
    csv_files = glob.glob(str(log_path / "vlm_benchmark_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No benchmark CSV files found")

    # Load each CSV file into a DataFrame
    dfs = []
    for file in csv_files:
        df = pd.read_csv(file)
        # Extract model name and timestamp from filename
        filename = Path(file).stem
        parts = filename.split("_")
        model_name = parts[2]  # vlm_benchmark_MODEL_TIMESTAMP
        # Check if this is an annotated run
        is_annotated = "_annotated" in filename
        model_name = f"{model_name} (annotated)" if is_annotated else model_name
        timestamp = parts[-1]  # Last part is timestamp
        df["model"] = model_name
        df["timestamp"] = timestamp
        df["is_annotated"] = is_annotated
        dfs.append(df)

    return dfs


def create_output_dir() -> Path:
    """Create the output directory for analysis results."""
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def plot_accuracy_comparison(dfs: list[pd.DataFrame], output_dir: Path) -> None:
    """Create a bar plot comparing accuracy across models.

    Args:
        dfs: List of DataFrames containing benchmark results
        output_dir: Directory to save the plot
    """
    # Combine all DataFrames
    combined_df = pd.concat(dfs)

    # Calculate average accuracy for each model across all runs
    model_accuracies = combined_df.groupby("model").agg({"correct": ["count", "sum"]})
    model_accuracies["accuracy"] = (
        model_accuracies[("correct", "sum")] / model_accuracies[("correct", "count")]
    ) * 100

    # Reset index to make model a column
    acc_df = model_accuracies.reset_index()
    acc_df.columns = ["model", "total_runs", "total_correct", "accuracy"]

    # Create plot
    plt.figure(figsize=(10, 12))  # Adjusted figure size for vertical bars
    ax = sns.barplot(
        data=acc_df, y="model", x="accuracy", hue="model"
    )  # Added hue for color distinction
    plt.title("Model Accuracy Comparison", pad=20)
    plt.xlabel("Accuracy (%)")
    plt.ylabel("Model")
    plt.xlim(0, 100)

    # Add value labels on the right of bars
    for bar_index, row in acc_df.iterrows():
        label = f"{row['accuracy']:.1f}%\n(n={int(row['total_runs'])})"
        ax.text(row["accuracy"] + 1, bar_index, label, va="center")

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    # Save plot
    plt.savefig(output_dir / "accuracy_comparison.png", bbox_inches="tight", dpi=300)
    plt.close()


def plot_timing_comparison(dfs: list[pd.DataFrame], output_dir: Path) -> None:
    """Create a box plot comparing response times across models.

    Args:
        dfs: List of DataFrames containing benchmark results
        output_dir: Directory to save the plot
    """
    # Combine all DataFrames
    combined_df = pd.concat(dfs)

    # Create plot
    plt.figure(figsize=(14, 8))  # Increased width for better readability
    ax = sns.boxplot(data=combined_df, x="model", y="timing_ms")
    plt.title("Response Time Comparison", pad=20)
    plt.xlabel("Model")
    plt.ylabel("Response Time (ms)")
    plt.xticks(rotation=45, ha="right")  # Align rotated labels to the right

    # Calculate and add mean value labels with run count
    stats = combined_df.groupby("model").agg({"timing_ms": ["mean", "count"]})
    for i, (model, row) in enumerate(stats.iterrows()):
        mean_time = row[("timing_ms", "mean")]
        run_count = int(row[("timing_ms", "count")])
        label = f"{mean_time:.0f}ms\n(n={run_count})"
        ax.text(
            i,
            mean_time,
            label,
            ha="center",
            va="bottom",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1),
        )

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    # Save plot
    plt.savefig(output_dir / "timing_comparison.png", bbox_inches="tight", dpi=300)
    plt.close()


def plot_failure_analysis(dfs: list[pd.DataFrame], output_dir: Path) -> None:
    """Create a heatmap showing failure patterns across models.

    Args:
        dfs: List of DataFrames containing benchmark results
        output_dir: Directory to save the plot
    """
    # Combine all DataFrames
    combined_df = pd.concat(dfs)

    # Create pivot table of failures by test_id and model
    failure_matrix = combined_df.pivot_table(
        index="test_id", columns="model", values="correct", aggfunc="mean"
    )

    # Create plot
    plt.figure(figsize=(14, 10))  # Increased size for better readability
    _ = sns.heatmap(
        failure_matrix,
        cmap="RdYlGn",  # Changed to RdYlGn for green=success, red=failure
        vmin=0,
        vmax=1,
        center=0.5,
        annot=True,
        fmt=".2f",
        cbar_kws={"label": "Success Rate"},
        annot_kws={
            "color": "black",
            "weight": "bold",
        },  # Make annotations more readable
    )
    plt.title("Failure Patterns Across Models", pad=20)
    plt.xlabel("Model")
    plt.ylabel("Test ID")

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha="right")

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    # Save plot
    plt.savefig(output_dir / "failure_patterns.png", bbox_inches="tight", dpi=300)
    plt.close()


def generate_failure_report(dfs: list[pd.DataFrame], output_dir: Path) -> None:
    """Generate a report of common failure cases.

    Args:
        dfs: List of DataFrames containing benchmark results
        output_dir: Directory to save the report
    """
    # Combine all DataFrames
    combined_df = pd.concat(dfs)

    # Calculate failure rate for each test case across all runs
    failure_rates = combined_df.groupby(["test_id", "is_annotated"]).agg(
        {"correct": ["count", "sum"], "question": "first"}
    )

    # Calculate failure rate and convert to percentage
    failure_rates["failure_rate"] = (
        1 - (failure_rates[("correct", "sum")] / failure_rates[("correct", "count")])
    ) * 100  # Convert to percentage

    # Sort by failure rate
    failure_rates = failure_rates.sort_values("failure_rate", ascending=False)

    # Generate report
    report_path = output_dir / "failure_report.txt"
    with open(report_path, "w") as f:
        f.write("VLM Benchmark Failure Analysis Report\n")
        f.write("===================================\n\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("Most Common Failure Cases:\n")
        f.write("------------------------\n")
        for (test_id, is_annotated), row in failure_rates.head(10).iterrows():
            failure_rate = float(row["failure_rate"])  # Convert Series to float
            total_runs = int(row[("correct", "count")])
            success_count = int(row[("correct", "sum")])
            failure_count = total_runs - success_count

            f.write(f"\nTest ID: {test_id}\n")
            f.write(f"Using Annotations: {is_annotated}\n")
            f.write(f"Question: {row[('question', 'first')]}\n")
            f.write(f"Failure Rate: {failure_rate:.1f}%\n")
            f.write(f"Total Runs: {total_runs}\n")
            f.write(f"Success Count: {success_count}\n")
            f.write(f"Failure Count: {failure_count}\n")


def main():
    """Main function to run the analysis."""
    try:
        # Create output directory
        output_dir = create_output_dir()

        # Load benchmark files
        dfs = load_benchmark_files()

        if not dfs:
            print("No benchmark data found to analyze.")
            return

        print(f"Analyzing {len(dfs)} benchmark files...")

        # Generate visualizations
        plot_accuracy_comparison(dfs, output_dir)
        plot_timing_comparison(dfs, output_dir)
        plot_failure_analysis(dfs, output_dir)

        # Generate failure report
        generate_failure_report(dfs, output_dir)

        print(f"\nAnalysis complete. Results saved to {OUTPUT_DIR}")
        print("Generated files:")
        print("- accuracy_comparison.png")
        print("- timing_comparison.png")
        print("- failure_patterns.png")
        print("- failure_report.txt")

    except FileNotFoundError as e:
        print(f"Error: {str(e)}")
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
