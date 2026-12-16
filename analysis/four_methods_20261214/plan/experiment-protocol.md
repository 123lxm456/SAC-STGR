# Frozen analysis protocol

Only existing real logs are consumed. Scope: M1/FCFS/PPO from joint-20261208T141950408833973 and Wang common-200-v1; all seeds 11/23/37. The common train/test route IDs are checked, but implementations intentionally differ (observation, action type, reward and safety mechanism). No new experiments, no omitted unfavorable seeds.

Three independent runs per method; learning-model seed and simulation seed are paired, not factorial. Main comparison: full 1000-step nominal frozen tests. Means and sample SD across seeds, not across steps/vehicles; no inferential claims. Time curves are cumulative metric estimates; counters use endpoint totals. Training windows 1-20/21-50/51-100/101-150/151-180/181-200 are descriptive, not preregistered convergence tests. Risk windows with no actual update remain missing.

Train objectives differ: total reward facets; shared efficiency only M1/PPO (Wang component unrecorded). Risk loss only M1, update mean per epoch. Variable simulation horizons require count facets and normalized supplementary arrival rates. No smoothing/interpolation; all mean curves solid; SD unbounded. All final figures 600 DPI PNG and vector PDF, English Times New Roman.

Missing evidence: controlled ablations, independent risk holdout, full-trip delay, multiple traffic densities, complete training-model × test-seed crossing and equal compute budgets. Existing metadata on runtime is not sufficient for a fair compute ranking. No significance or universal safety claims.
