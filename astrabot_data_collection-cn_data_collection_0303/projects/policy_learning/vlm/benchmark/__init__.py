"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-29 14:06:17
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-05-29 14:21:35
FilePath: /code_cc/projects/robot_learning/robot_learning/dora_node/vlm/benchmark/__init__.py
Description:
VLM Benchmark Package

This package contains tools for benchmarking and analyzing Vision Language Models (VLM):
- vlm_benchmark.py: Main benchmarking tool
- analyze_benchmark.py: Analysis and visualization tool
"""

from .vlm_benchmark import VLMBenchmark, BenchmarkResult
from .analyze_benchmark import (
    load_benchmark_files,
    plot_accuracy_comparison,
    plot_timing_comparison,
    plot_failure_analysis,
    generate_failure_report,
)

__all__ = [
    "VLMBenchmark",
    "BenchmarkResult",
    "load_benchmark_files",
    "plot_accuracy_comparison",
    "plot_timing_comparison",
    "plot_failure_analysis",
    "generate_failure_report",
]
