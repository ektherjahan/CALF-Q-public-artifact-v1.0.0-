# Section 9.11 budget-scaling diagnostic

Computed from the archived 1,200 CALF-U-Certified diagnostic rows.

Exact findings:
- Current landmark count is fixed across all six budgets within each base configuration.
- Current landmark count is below `theorem_c_required` in 1,200/1,200 runs.
- Therefore there is no finite shot-only multiplier under the unchanged acquisition rule.
- `theorem_c_required > m` in 1193/1200 runs (99.4%).

The `kappa_stability_diag` field is only a geometry-held-fixed square-root
precision extrapolation. It is not an exact theorem firing point.

Run `python budget_scaling_analysis.py` to reproduce the CSV summary.
