# Round-2 calibration-share rerun at m=80

Purpose: resolve supervisor R2 by running the recovered `unified_fresh_audit.py` at a matrix-level calibration share different from the frozen 5% protocol.

## Design

- Matrix size: `m=80`.
- Full 40-cluster grid at this size: `d in {3,6}`, `n in {8,12}`, `p in {0.03,0.08}`, five repetitions.
- Calibration share: 40%.
- Base seed: `20260725`.
- The v25 nominal total budgets are held fixed. The wrapper only changes the calibration/evaluation split, so this is a total-budget-fair share ablation.
- The recovered v25 runner is used for the actual acquisition and reconstruction path; this is not the earlier fixed-surrogate sensitivity diagnostic.
- Because a larger calibration share makes some entrywise budgets infeasible, the direct 5%-vs-40% comparison is restricted to the 100 budget IDs feasible for both shares and both compared methods. These comprise all `lowrank_x8` and `quadratic_4pp` rows plus `lowrank_x4` in 20 configurations.

## Matched-budget results

For CALF-U/entrywise, the cluster-balanced ratio moves from 1.780 [1.430, 2.016] at 5% to 1.701 [1.450, 1.906] at 40%. The paired 40%/5% cluster-ratio change is 0.980 [0.926, 1.051], so the factorized CALF-U disadvantage is not removed.

For pilot ridge-leverage Nyström/entrywise, the matched-budget ratio moves from 0.623 [0.519, 0.673] at 5% to 0.550 [0.486, 0.599] at 40%. The paired 40%/5% change is 0.912 [0.865, 0.949]. Thus the active Nyström baseline improves on this m=80 matched subset when more budget is devoted to calibration.

These results do not establish 40% as optimal. They show directly that the scalar median 70% allocation is not a universal matrix prescription and that calibration-share effects depend on acquisition/reconstruction and query feasibility.

## Files

- `run_calshare_m80.py`: wrapper around the recovered audit runner. It keeps v25 nominal total budgets fixed while changing the calibration fraction.
- `raw_results_m80_cal40.csv`: merged 40% rerun results.
- `calibration_results_m80_cal40.csv`: calibration records.
- `m80_matched_budget_ratio_summary.csv`: 5%-vs-40% cluster-bootstrap comparison on identical feasible budget IDs.
- `m80_matched_cluster_paired_changes.csv`: per-cluster paired changes.
- `m80_common_feasible_budget_ids.csv`: exact budget IDs used in the paired comparison.
- `integrity_shard*.json`, `run_metadata_shard*.json`: runner integrity/provenance records.
- `environment_used_for_round2_rerun.json`: software environment used for this recovered-runner rerun.
