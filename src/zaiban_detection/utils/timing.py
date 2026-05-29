from __future__ import annotations

from typing import Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """计算分位数，供 p50 / p90 / p95 / p99 使用。"""
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])

    import numpy as np

    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_timing(times_ms: Sequence[float], skip_first_n: int = 0) -> dict[str, float]:
    """汇总多次推理耗时。"""
    if not times_ms:
        raise ValueError("times_ms 不能为空")

    import numpy as np

    cut = min(max(int(skip_first_n), 0), len(times_ms) - 1)
    stable = list(times_ms)[cut:]
    arr_all = np.asarray(times_ms, dtype=np.float64)
    arr_stable = np.asarray(stable, dtype=np.float64)
    return {
        "avg_ms": float(arr_all.mean()),
        "stable_avg_ms": float(arr_stable.mean()),
        "std_ms": float(arr_stable.std(ddof=0)),
        "min_ms": float(arr_all.min()),
        "max_ms": float(arr_all.max()),
        "p50_ms": percentile(stable, 50),
        "p90_ms": percentile(stable, 90),
        "p95_ms": percentile(stable, 95),
        "p99_ms": percentile(stable, 99),
    }


def print_ascii_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    """在终端打印简单 ASCII 表格。"""
    print(f"\n{title}")
    if not rows:
        print("(empty)")
        return

    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    line = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    print(line)
    print("| " + " | ".join(headers[index].ljust(widths[index]) for index in range(len(headers))) + " |")
    print(line)
    for row in rows:
        print("| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(row))) + " |")
    print(line)


def print_timing_summary(title: str, stats: dict[str, float]) -> None:
    """把耗时统计结果打印成表格。"""
    rows = [
        ["avg_ms", f"{stats['avg_ms']:.4f}"],
        ["stable_avg_ms", f"{stats['stable_avg_ms']:.4f}"],
        ["std_ms", f"{stats['std_ms']:.4f}"],
        ["min_ms", f"{stats['min_ms']:.4f}"],
        ["max_ms", f"{stats['max_ms']:.4f}"],
        ["p50_ms", f"{stats['p50_ms']:.4f}"],
        ["p90_ms", f"{stats['p90_ms']:.4f}"],
        ["p95_ms", f"{stats['p95_ms']:.4f}"],
        ["p99_ms", f"{stats['p99_ms']:.4f}"],
    ]
    print_ascii_table(title, ["metric", "value"], rows)
