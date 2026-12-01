"""Create publication-style M1/S0 training curves from recorded run artifacts.

This script is extraction plus visualization only. It never imports the training
code, starts SUMO, loads checkpoints, or changes an experiment configuration.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "figures" / "data"
TABLE_DIR = ROOT / "tables"

RUNS = {
    "M1": ROOT / "plan" / "p5" / "runs" / "20261130T130658932695Z-m1-11" / "online" / "m1" / "11",
    "S0": ROOT / "plan" / "p5" / "runs" / "20261130T151411965974Z-s0-11" / "online" / "s0" / "11",
}
COLORS = {"M1": "#0077BB", "S0": "#EE7733"}
EPISODE_METRICS = [
    "collision_events_per_1000_departed",
    "reward_mean",
    "aql",
    "awt",
    "mean_speed",
    "arrived",
]
LOSS_METRICS = ["q_loss", "a_loss", "alpha_loss", "risk_loss"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aggregate_sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def load_episode_data() -> tuple[pd.DataFrame, dict]:
    rows = []
    sources = {}
    for variant, directory in RUNS.items():
        metric_paths = sorted(directory.glob("metrics-episode-*.json"))
        reward_paths = sorted(directory.glob("reward-episode-*.json"))
        if len(metric_paths) != 100 or len(reward_paths) != 100:
            raise ValueError(f"{variant}: expected 100 metric and reward files")
        sources[variant] = {
            "metric_files": len(metric_paths),
            "metric_files_aggregate_sha256": aggregate_sha256(metric_paths),
            "reward_files": len(reward_paths),
            "reward_files_aggregate_sha256": aggregate_sha256(reward_paths),
        }
        for index, (metric_path, reward_path) in enumerate(zip(metric_paths, reward_paths), start=1):
            metric = json.loads(metric_path.read_text(encoding="utf-8"))
            reward = json.loads(reward_path.read_text(encoding="utf-8"))
            if reward["episode"] != index:
                raise ValueError(f"{variant}: non-contiguous reward episode at {reward_path}")
            if reward["decision_steps"] != index * 1000:
                raise ValueError(f"{variant}: unexpected decision-step mapping at episode {index}")
            rows.append({
                "variant": variant,
                "seed": 11,
                "episode": index,
                "decision_steps": int(reward["decision_steps"]),
                "reward_sum": float(reward["reward_sum"]),
                "reward_count": int(reward["reward_count"]),
                "reward_mean": float(reward["reward_mean"]),
                **{key: float(metric[key]) for key in (
                    "collision_events_per_1000_departed", "aql", "awt",
                    "mean_speed", "arrived", "departed", "collision_pair_events",
                    "simulation_steps",
                )},
            })
    frame = pd.DataFrame(rows).sort_values(["variant", "decision_steps"]).reset_index(drop=True)
    return frame, sources


def load_loss_data() -> tuple[pd.DataFrame, dict]:
    rows = []
    sources = {}
    for variant, directory in RUNS.items():
        path = directory / "training.jsonl"
        sources[variant] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                row = json.loads(line)
                losses = row["losses"]
                rows.append({
                    "variant": variant,
                    "seed": 11,
                    "decision_steps": int(row["decision_steps"]),
                    "sac_updates": int(row["sac_updates"]),
                    "risk_updates": int(row["risk_updates"]),
                    "q_loss": float(losses["q_loss"]),
                    "a_loss": float(losses["a_loss"]),
                    "alpha_loss": float(losses["alpha_loss"]),
                    "risk_loss": (float(row["risk_loss"]) if row.get("risk_loss") is not None else np.nan),
                    "source_line": line_number,
                })
        sources[variant]["rows"] = line_number
    frame = pd.DataFrame(rows).sort_values(["variant", "decision_steps"]).reset_index(drop=True)
    return frame, sources


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#B8B8B8",
        "grid.alpha": 0.28,
        "grid.linewidth": 0.55,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.solid_capstyle": "round",
        "savefig.dpi": 450,
        "savefig.bbox": "tight",
        "svg.fonttype": "none",
    })


def step_formatter(value, _position) -> str:
    if value == 0:
        return "0"
    return f"{value / 1000:.0f}k"


def plot_episode_metrics(frame: pd.DataFrame) -> None:
    specs = [
        ("collision_events_per_1000_departed", "Collision rate", "Events per 1,000 departures"),
        ("reward_mean", "Mean reward", "Reward per vehicle-decision"),
        ("aql", "Average queue length (AQL)", "Vehicles"),
        ("awt", "Average waiting time (AWT)", "Seconds"),
        ("mean_speed", "Mean speed", "m/s"),
        ("arrived", "Arrived vehicles", "Vehicles per episode"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.4), sharex=True)
    for panel, (axis, (metric, title, ylabel)) in enumerate(zip(axes.flat, specs)):
        for variant in ("M1", "S0"):
            group = frame[frame["variant"] == variant]
            smoothed = group[metric].rolling(10, min_periods=1).mean()
            axis.plot(group["decision_steps"], group[metric], color=COLORS[variant],
                      linewidth=0.65, alpha=0.20)
            axis.plot(group["decision_steps"], smoothed, color=COLORS[variant],
                      linewidth=1.75, label=variant)
        axis.set_title(f"({chr(97 + panel)}) {title}", loc="left", fontweight="semibold")
        axis.set_ylabel(ylabel)
        axis.set_xlim(0, 100000)
        axis.xaxis.set_major_formatter(FuncFormatter(step_formatter))
        if panel == 0:
            axis.legend(loc="upper right", ncol=2, handlelength=2.2)
    for axis in axes[-1, :]:
        axis.set_xlabel("Training decision steps")
    fig.text(0.5, 0.006, "Faint lines: recorded episode values; solid lines: trailing 10-episode mean.",
             ha="center", va="bottom", fontsize=7.5, color="#4D4D4D")
    fig.tight_layout(rect=(0, 0.022, 1, 1), h_pad=1.2, w_pad=1.0)
    fig.savefig(FIGURE_DIR / "fig1_training_metrics.png", dpi=450)
    fig.savefig(FIGURE_DIR / "fig1_training_metrics.svg")
    plt.close(fig)


def plot_losses(frame: pd.DataFrame) -> None:
    specs = [
        ("q_loss", "Critic Q loss", "Loss"),
        ("a_loss", "Actor loss", "Loss"),
        ("alpha_loss", "Temperature loss", "Loss"),
        ("risk_loss", "Risk-model loss", "Weighted BCE"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), sharex=True)
    for panel, (axis, (metric, title, ylabel)) in enumerate(zip(axes.flat, specs)):
        plotted = False
        for variant in ("M1", "S0"):
            group = frame[frame["variant"] == variant].dropna(subset=[metric])
            if group.empty:
                continue
            plotted = True
            raw = group.iloc[::20]
            smoothed = group[metric].rolling(200, min_periods=1).mean()
            axis.plot(raw["decision_steps"], raw[metric], color=COLORS[variant],
                      linewidth=0.55, alpha=0.18)
            axis.plot(group["decision_steps"], smoothed, color=COLORS[variant],
                      linewidth=1.55, label=variant)
        axis.set_title(f"({chr(97 + panel)}) {title}", loc="left", fontweight="semibold")
        axis.set_ylabel(ylabel)
        axis.set_xlim(0, 100000)
        axis.xaxis.set_major_formatter(FuncFormatter(step_formatter))
        if metric == "q_loss":
            axis.legend(loc="best", ncol=2, handlelength=2.2)
        if metric == "risk_loss":
            axis.text(0.98, 0.94, "S0: not applicable\n(no risk model)", transform=axis.transAxes,
                      ha="right", va="top", fontsize=7.5, color="#555555")
        if not plotted:
            axis.text(0.5, 0.5, "No recorded values", transform=axis.transAxes,
                      ha="center", va="center")
    for axis in axes[-1, :]:
        axis.set_xlabel("Training decision steps")
    fig.text(0.5, 0.006, "Faint lines: every 20th recorded update; solid lines: trailing 200-update mean.",
             ha="center", va="bottom", fontsize=7.5, color="#4D4D4D")
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.25, w_pad=1.0)
    fig.savefig(FIGURE_DIR / "fig2_training_losses.png", dpi=450)
    fig.savefig(FIGURE_DIR / "fig2_training_losses.svg")
    plt.close(fig)


def describe(values: pd.Series) -> dict:
    clean = values.dropna().astype(float)
    return {
        "n": int(clean.size),
        "mean": clean.mean(),
        "std": clean.std(ddof=1),
        "median": clean.median(),
        "q25": clean.quantile(0.25),
        "q75": clean.quantile(0.75),
        "min": clean.min(),
        "max": clean.max(),
    }


def build_summary(episode: pd.DataFrame, losses: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant in ("M1", "S0"):
        group = episode[episode["variant"] == variant]
        for metric in EPISODE_METRICS:
            for window, values in (("all_100_episodes", group[metric]),
                                   ("final_20_episodes", group.tail(20)[metric])):
                rows.append({"variant": variant, "metric": metric, "window": window, **describe(values)})
        loss_group = losses[losses["variant"] == variant]
        tail_start = int(np.floor(len(loss_group) * 0.8))
        for metric in LOSS_METRICS:
            if loss_group[metric].notna().any():
                for window, values in (("all_recorded_updates", loss_group[metric]),
                                       ("final_20_percent_updates", loss_group.iloc[tail_start:][metric])):
                    rows.append({"variant": variant, "metric": metric, "window": window, **describe(values)})
    return pd.DataFrame(rows)


def build_comparison(episode: pd.DataFrame) -> pd.DataFrame:
    lower_better = {"collision_events_per_1000_departed", "aql", "awt"}
    rows = []
    for metric in EPISODE_METRICS:
        for window, selector in (("all_100_episodes", slice(None)), ("final_20_episodes", slice(-20, None))):
            m1 = episode[episode["variant"] == "M1"].iloc[selector][metric].mean()
            s0 = episode[episode["variant"] == "S0"].iloc[selector][metric].mean()
            delta = m1 - s0
            oriented = (s0 - m1) if metric in lower_better else (m1 - s0)
            rows.append({
                "metric": metric,
                "window": window,
                "m1_mean": m1,
                "s0_mean": s0,
                "m1_minus_s0": delta,
                "m1_directional_difference_percent": 100.0 * oriented / abs(s0) if s0 != 0 else np.nan,
                "positive_directional_value_means": "M1 better under metric direction",
            })
    return pd.DataFrame(rows)


def reward_convergence(episode: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant in ("M1", "S0"):
        group = episode[episode["variant"] == variant].reset_index(drop=True)
        baseline = group.head(10)["reward_mean"].mean()
        final = group.tail(20)["reward_mean"].mean()
        target = baseline + 0.90 * (final - baseline)
        smooth = group["reward_mean"].rolling(10, min_periods=10).mean()
        reached = smooth >= target if final >= baseline else smooth <= target
        sustained = reached.rolling(5, min_periods=5).sum().eq(5)
        ending_indices = np.flatnonzero(sustained.to_numpy())
        convergence_step = np.nan
        if ending_indices.size:
            start_index = ending_indices[0] - 4
            convergence_step = int(group.loc[start_index, "decision_steps"])
        rows.append({
            "variant": variant,
            "baseline_first_10_mean": baseline,
            "final_20_mean": final,
            "target_90_percent": target,
            "sustained_points_required": 5,
            "trailing_window_episodes": 10,
            "convergence_step": convergence_step,
        })
    return pd.DataFrame(rows)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    episode, episode_sources = load_episode_data()
    losses, loss_sources = load_loss_data()
    episode.to_csv(DATA_DIR / "m1_s0_episode_metrics.csv", index=False, float_format="%.12g")
    losses.to_csv(DATA_DIR / "m1_s0_training_losses.csv", index=False, float_format="%.12g")
    build_summary(episode, losses).to_csv(TABLE_DIR / "m1_s0_summary.csv", index=False, float_format="%.12g")
    build_comparison(episode).to_csv(TABLE_DIR / "m1_s0_comparison.csv", index=False, float_format="%.12g")
    reward_convergence(episode).to_csv(TABLE_DIR / "m1_s0_convergence.csv", index=False, float_format="%.12g")
    plot_episode_metrics(episode)
    plot_losses(losses)
    manifest = {
        "data_class": "real recorded training data",
        "generated_by": str(Path(__file__).relative_to(ROOT)),
        "episode_rows": int(len(episode)),
        "loss_rows": int(len(losses)),
        "episode_sources": episode_sources,
        "loss_sources": loss_sources,
        "processing": {
            "episode_curve": "raw values plus trailing 10-episode arithmetic mean",
            "loss_curve": "every 20th raw update plus trailing 200-update arithmetic mean",
            "imputation": "none",
            "confidence_band": "none; only one seed per method is available",
        },
    }
    (FIGURE_DIR / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"episode rows: {len(episode)}")
    print(f"loss rows: {len(losses)}")
    print(f"outputs: {FIGURE_DIR}")


if __name__ == "__main__":
    main()

