# Completed existing-results analysis

Stages S3 and S5 complete. All9 learning runs (1800 Epochs) and12 full frozen tests were read without running a simulator. All18 figure pairs and2 three-line table pairs generated in English Times New Roman at600 DPI PNG/vector PDF. Core metrics, seed sample SD, improvements and limitations documented. No raw data, algorithm/configuration or references were modified.

## Specification review

Passed: plan/review/spec-and-quality.md. Missing and inapplicable metrics are explicit; all seeds and adverse findings retained. All mean lines solid, no smoothing/interpolation/imputation. Counts, weighted averages and reference CR denominators correctly distinguished.

## Quality review

Independent source_review agent separately inspected implementations, recomputed primary mean/SD and window statistics, and reviewed the contact sheet; no blocker. Controller inspected all figure/table previews and synchronized final report wording. Risk and convergence claims remain descriptive.

## Capability-use audit

- Required/used skills: using-research-writing, paper-orchestration, experiment-results-planning, figures-python, statistical-analysis, verification.
- Environment: installed Python scientific stack; no environment changes or installations needed. User600 DPI/PDF requirements take precedence over skill450 DPI/SVG defaults.
- Consumed: both frozen plans, all1800 Epoch physical logs and summaries, actual reward/update telemetry, all12 complete test physical logs/results, final checkpoints for SHA verification, actual metric/reward/control/risk code and Wang effective configs. Source manifest contains4884 files.
- Unused inputs: historical candidates, other densities and unrelated analyses excluded by explicit four-method/current-run scope. references not accessed or changed; local current implementations sufficient for this source-grounded analysis. Existing three-method reader is copied into this directory for inspectability, with legacy plotting disabled by the new entry point.
- Artifacts: scripts, seed/aggregate CSV, risk diagnostics, windows/checkpoints,18 plot pairs,2 table pairs plus Markdown/booktabs, Chinese analysis, configuration audit, README, source/artifact manifests and verification.
- Verification: python -B analysis/four_methods_20261214/scripts/verify.py -> pass,6079 checks,4884 input hashes unchanged; independent risk-update averages and full-run reward accounting reconcile; all20 PNGs600 DPI, all20 PDFs embed TrueType without raster images. AST parsing of all scripts passed. Final report/documents existence and wording checked.
- Remaining limits: n=3, one nominal flow, paired model/simulation seeds, no independent risk test or causal ablation, different method objectives/observations/safety mechanisms and physical exposure. No statistical significance, equal-compute convergence or universal superiority claims. Any future dataset substitution requires auditing frozen-dataset prose and regenerating all outputs.
