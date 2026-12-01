"""Verify that plotted CSVs exactly reproduce the recorded M1/S0 run data."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
from PIL import Image

import plot_m1_s0_training as pipeline


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main() -> None:
    expected_episode, episode_sources = pipeline.load_episode_data()
    expected_losses, loss_sources = pipeline.load_loss_data()
    actual_episode = pd.read_csv(HERE / "m1_s0_episode_metrics.csv")
    actual_losses = pd.read_csv(HERE / "m1_s0_training_losses.csv")
    # CSV readers legitimately infer integer-valued source fields (for example,
    # arrived) as int64 although the extraction frame stores all metric values
    # as float. Verify values and structure, not this serialization detail.
    pd.testing.assert_frame_equal(actual_episode, expected_episode, check_dtype=False,
                                  check_exact=False, rtol=1e-10, atol=1e-12)
    pd.testing.assert_frame_equal(actual_losses, expected_losses, check_dtype=False,
                                  check_exact=False, rtol=1e-10, atol=1e-12)
    assert actual_episode.groupby("variant").size().to_dict() == {"M1": 100, "S0": 100}
    assert actual_losses.groupby("variant").size().to_dict() == {"M1": 9801, "S0": 9801}
    assert actual_episode.groupby("variant")["decision_steps"].agg(["min", "max"]).to_dict("index") == {
        "M1": {"min": 1000, "max": 100000}, "S0": {"min": 1000, "max": 100000}
    }
    assert actual_losses.groupby("variant")["decision_steps"].agg(["min", "max"]).to_dict("index") == {
        "M1": {"min": 2000, "max": 100000}, "S0": {"min": 2000, "max": 100000}
    }
    assert actual_losses.loc[actual_losses["variant"] == "S0", "risk_loss"].isna().all()
    assert actual_losses.loc[actual_losses["variant"] == "M1", "risk_loss"].notna().all()
    manifest = json.loads((HERE / "source_manifest.json").read_text(encoding="utf-8"))
    assert manifest["episode_sources"] == episode_sources
    assert manifest["loss_sources"] == loss_sources
    for name in ("fig1_training_metrics", "fig2_training_losses"):
        png = HERE / f"{name}.png"
        svg = HERE / f"{name}.svg"
        assert png.stat().st_size > 100_000
        assert svg.stat().st_size > 10_000
        with Image.open(png) as image:
            dpi = image.info.get("dpi", (0, 0))
            assert min(dpi) >= 449
            assert image.width >= 3000
    for name in ("m1_s0_summary.csv", "m1_s0_comparison.csv", "m1_s0_convergence.csv"):
        assert (HERE / name).stat().st_size > 100
    print("PASS: extracted CSVs match all recorded source rows")
    print("PASS: M1/S0 counts are 100 episodes and 9,801 loss records each")
    print("PASS: step ranges are 1,000-100,000 and 2,000-100,000 as expected")
    print("PASS: S0 risk loss is absent, not imputed")
    print("PASS: PNG/SVG figures and quantitative tables passed integrity checks")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise

