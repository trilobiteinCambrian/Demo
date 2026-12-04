"""画出测试集 case 0 上优化前后的全场注水、产油、产水和 NPV。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent

SERIES = (
    ("iw_true", "iw_opt", "Total injection rate", "total_injection.png", 1.0),
    ("qo_true", "qo_opt", "Total oil rate", "total_oil.png", 1.0),
    ("qw_true", "qw_opt", "Total water rate", "total_water.png", 1.0),
    ("npv_true", "npv_opt", "NPV (million)", "total_npv.png", 1e6),
)


def plot_comparisons(frame: pd.DataFrame, out_dir: Path, case_id: int = 0) -> list[Path]:
    """画出指定 case 随控制步变化的优化前后曲线。"""
    required = {
        "case_id", "step",
        "iw_true", "iw_opt", "qo_true", "qo_opt", "qw_true", "qw_opt",
        "npv_true", "npv_opt",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"对比表缺少列: {sorted(missing)}")
    series = frame.loc[frame["case_id"] == int(case_id)].sort_values("step")
    if series.empty:
        raise ValueError(f"对比表中没有 case_id={case_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for before, after, ylabel, filename, scale in SERIES:
        figure, axis = plt.subplots(figsize=(6.2, 4.2))
        axis.plot(
            series["step"],
            series[before] / scale,
            color="0.35",
            linestyle="--",
            marker="o",
            linewidth=1.6,
            markersize=5,
            label="Before optimization",
        )
        axis.plot(
            series["step"],
            series[after] / scale,
            color="#1f77b4",
            linestyle="-",
            linewidth=1.8,
            label="After optimization",
        )
        axis.set_xlabel("Control step")
        axis.set_ylabel(ylabel)
        axis.set_xticks(list(range(1, int(series["step"].max()) + 1)))
        axis.legend()
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        path = out_dir / filename
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(HERE / "sgnn_sac_eval.csv"))
    parser.add_argument("--out-dir", default=str(HERE))
    parser.add_argument("--case-id", type=int, default=0)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    paths = plot_comparisons(frame, Path(args.out_dir), case_id=args.case_id)
    for path in paths:
        print(f"saved: {path}", flush=True)


if __name__ == "__main__":
    main()
