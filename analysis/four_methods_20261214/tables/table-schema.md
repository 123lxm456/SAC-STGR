# Table data contract

Main rows: AQL (veh/group), AWT (s), reference CR (%), network vehicle-time speed (m/s), unique arrivals (veh). Four method columns, mean ± sample SD of three independent runs, best unrounded means bold. Minimize first three; maximize last two. Safety table includes unique collision-free arrivals, pair onsets, events/1000 departures, collision vehicle fraction (0-1), collision-free completion fraction (0-1).

Source: data/test_per_seed.csv; derived aggregate test_final_mean_std.csv. Endpoints, not means of cumulative trajectories. Relative improvement is ratio of method means; denominator zero => N/A plus absolute difference in CSV. Positive=better. Raw seed values retained. Layout: only top/middle/bottom horizontal rules; no vertical rules. LaTeX booktabs, PDF, PNG and Markdown.
