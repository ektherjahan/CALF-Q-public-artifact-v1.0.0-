# CALF-Q fresh five-size empirical audit report

## Scope

This report summarizes a newly regenerated shared-observation audit. It is not a
reconstruction of the unavailable historical frozen raw runs. The grid contains

- `m = 80, 120, 180, 270, 405`;
- `d = 3, 6`;
- `n = 8, 12`;
- `p = 0.03, 0.08`;
- five independent repetitions;
- exact categorical Hamming-shell observations;
- four low-rank budget multipliers and two quadratic budgets.

The empirical comparison includes Entrywise uniform, Uniform Nyström, Pilot
ridge-leverage Nyström, CALF-U, and CALF-W. CALF-U-Certified is retained only as
an abstention/certificate diagnostic.

## Integrity

```json
{
  "rows": 6660,
  "base_configurations": 200,
  "expected_base_configurations": 200,
  "base_grid_complete": true,
  "all_common_kernel_hashes": true,
  "all_calf_u_w_shared": true,
  "all_within_budget": true,
  "calibration_rows": 1200,
  "methods_present": [
    "CALF-U",
    "CALF-U-Certified",
    "CALF-W",
    "entrywise_uniform",
    "pilot_rls_nystrom",
    "uniform_nystrom"
  ],
  "expected_methods": [
    "CALF-U",
    "CALF-U-Certified",
    "CALF-W",
    "entrywise_uniform",
    "pilot_rls_nystrom",
    "uniform_nystrom"
  ],
  "all_expected_methods_present": true,
  "nonfinite_completed_rel_spec": 0,
  "duplicate_method_budget_rows": 0,
  "raw_results_sha256": "251f77ad26eeb914e6e96004ca728287d1fd38b9b2cfdfba7be3e18ebdcbe628",
  "calibration_results_sha256": "f86c7c17bd0b429edb007229b84bd33954a019f8dc85905cfc78b7b886d22c89"
}
```

## Cluster-balanced CALF-U versus entrywise recovery

For each independent `(m,d,n,p,rep)` cluster, the spectral-error ratio is first
computed on every shared nominal budget and then reduced to the median. The
reported interval bootstraps independent clusters, not repeated budget rows.

| m | Median ratio | 95% cluster bootstrap CI | Win rate |
|---:|---:|---:|---:|
| 80 | 1.790 | [1.437, 2.018] | 15.0% |
| 120 | 1.665 | [1.496, 1.898] | 17.5% |
| 180 | 1.717 | [1.344, 1.897] | 12.5% |
| 270 | 1.563 | [1.410, 1.885] | 12.5% |
| 405 | 1.526 | [1.340, 1.676] | 20.0% |

At `m=405`, the regenerated CALF-U/entrywise ratio is **1.526 (95% CI [1.340, 1.676])**.

## CALF-W versus CALF-U on identical acquisition and observations

| m | Median ratio | 95% cluster bootstrap CI | Win rate |
|---:|---:|---:|---:|
| 80 | 0.904 | [0.831, 0.950] | 80.0% |
| 120 | 0.891 | [0.819, 0.927] | 72.5% |
| 180 | 0.940 | [0.905, 1.007] | 60.0% |
| 270 | 0.970 | [0.909, 1.024] | 60.0% |
| 405 | 1.044 | [0.964, 1.069] | 45.0% |

At `m=405`, the regenerated CALF-W/CALF-U ratio is **1.044 (95% CI [0.964, 1.069])**.

## Other baselines versus entrywise recovery

### Uniform Nyström

| m | Median ratio | 95% cluster bootstrap CI | Win rate |
|---:|---:|---:|---:|
| 80 | 0.561 | [0.516, 0.609] | 92.5% |
| 120 | 0.567 | [0.469, 0.634] | 92.5% |
| 180 | 0.484 | [0.437, 0.579] | 100.0% |
| 270 | 0.529 | [0.424, 0.613] | 97.5% |
| 405 | 0.734 | [0.559, 0.878] | 72.5% |

### Pilot ridge-leverage Nyström

| m | Median ratio | 95% cluster bootstrap CI | Win rate |
|---:|---:|---:|---:|
| 80 | 0.566 | [0.517, 0.653] | 92.5% |
| 120 | 0.566 | [0.466, 0.655] | 92.5% |
| 180 | 0.532 | [0.437, 0.612] | 100.0% |
| 270 | 0.506 | [0.438, 0.618] | 92.5% |
| 405 | 0.568 | [0.430, 0.812] | 82.5% |

## CALF-U-Certified diagnostic

The certified path completed in **0 of 1200** method-budget
runs. Any oracle-threshold fields are implementation diagnostics only and must
not be presented as operationally certified results.

## Manuscript decision rule

The fresh numbers should replace the historical matrix-audit claims only after a
second independent aggregation check. The manuscript must not preserve a
historical headline number when it conflicts with this regenerated audit. It
must also continue to distinguish the theorem-level CALF-U-Certified object from
the conditional factorized CALF-U implementation.
