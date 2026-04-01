"""
Benchmark Extractor — Pulls evaluation results from model cards.
"""

from typing import Dict, Any, List


def extract_benchmarks(info) -> None:
    """
    Extract and structure benchmark results from eval_results.

    Parameters
    ----------
    info : ModelInfo
        Model info object to populate.
    """
    if not info.eval_results:
        return

    benchmarks = {}

    for result in info.eval_results:
        task = result.get("task", "unknown")
        dataset = result.get("dataset", "unknown")
        metrics = result.get("metrics", [])

        for metric in metrics:
            metric_name = metric.get("name", "unknown")
            metric_value = metric.get("value", None)

            if metric_value is None:
                continue

            # Create a readable key
            if dataset and dataset != "unknown":
                key = f"{dataset}/{metric_name}"
            else:
                key = f"{task}/{metric_name}"

            benchmarks[key] = metric_value

    info.benchmarks = benchmarks
