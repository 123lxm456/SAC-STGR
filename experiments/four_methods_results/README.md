# M1 / FCFS / PPO / Wang

Start with [index.csv](index.csv) for the 36 test runs and corresponding training folders. Seeds 11, 23 and 37. Wang is called mixed in the original files.

- training/<method>/<seed>/ contains all nine training runs and checkpoints. FCFS has no training stage.
- testing/<method>/<flow>/<seed>/ contains the complete 2000-step runs. Flow-0 uses nominal demand, flow-1 uses 75%, flow-2 uses 125%.
- summary/test_2000_per_seed.csv and test_2000_summary.json contain only the four selected methods.
- summary/flow0_step1000_from_2000.csv contains the step 1000 rows of the longer nominal tests. The earlier standalone 1000-step raw test directories were already absent.
- summary/training_* contains previously derived training data. Logs and protocol copies are under logs/ and provenance/.
- archive/ holds the original joint and Wang training trees. The complete seven-method flow study is at [experiments/flow-tests-20261218T092305577531205](../flow-tests-20261218T092305577531205/). The four-method testing copies remain independent.
- source_manifest.csv records historical and current source paths relative to the repository and copy paths relative to this directory, with SHA256 checksums.

experiments/joint-20261208T141950408833973 -> experiments/four_methods_results/archive/joint-20261208T141950408833973

experiments/wang-common-200-v1 -> experiments/four_methods_results/archive/wang-common-200-v1
