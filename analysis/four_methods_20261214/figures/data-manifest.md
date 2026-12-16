# Figure data manifest

All figures are REAL measured data. No synthetic/planning data. Script: scripts/analyze.py; M1/PPO/FCFS reader: scripts/baseline_reader.py. Source-level SHA256: data/source_manifest.json. No smoothing, interpolation or imputation. Curves are solid mean ± sample SD across three seeds. English Times New Roman, 600 DPI PNG and vector PDF.

| Figure family | Bound data | Raw source | Outputs |
|---|---|---|---|
| figures/training/train_* and training_overview | data/training_per_seed.csv; data/training_mean_std.csv | 1800 per-epoch physical logs, 1200 M1/PPO reward summaries and training update logs, 600 Wang committed summaries | Same-stem PNG/PDF |
| figures/test/test_* and test_overview | data/test_cumulative_per_seed.csv; data/test_cumulative_mean_std.csv | All 12 full physical test trajectories; per-step cumulative recomputation | Same-stem PNG/PDF |
| tables/main_results and safety_audit | data/test_per_seed.csv; data/test_final_mean_std.csv | Complete 1000-step test per seed, not time-averaged curves | PNG/PDF/tex/md |

train_reward_sum: separate M1/PPO/Wang objectives. train_arrived: separate horizons. Efficiency figures: measured M1/PPO only. Risk loss: measured M1 only, actual update means. test_CR inset uses exactly the same unsmoothed data over steps 250-1000; full early peaks remain in the main axis. No uncertainty interval is a confidence interval.
