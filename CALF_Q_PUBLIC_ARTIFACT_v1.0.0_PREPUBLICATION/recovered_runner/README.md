# CALF-Q unified fresh audit runner

This package creates a **new shared-observation audit** for six methods:

1. Entrywise uniform recovery
2. Uniform Nyström
3. Pilot ridge-leverage Nyström
4. CALF-U (calibration-aware acquisition, unweighted factorized fit)
5. CALF-W (the same acquisition and observations, weighted factorized fit)
6. CALF-U-Certified (rescaled landmark sampling, thresholded Nyström, abstention)

It combines the controlled kernel and shell model from the uploaded v12 reproducibility script with a direct implementation of the certified landmark method. It does **not** claim to reproduce the unavailable historical frozen raw runs.

## Fairness and integrity design

- Each `(m,d,n,p,rep,budget)` uses one generated kernel, one calibration sample, and one pair-specific exact categorical observation bank.
- Overlapping methods read prefixes of the same Hamming-shell outcome stream for each pair.
- CALF-U and CALF-W use exactly the same landmark set, shot allocation, and observations; only the final reconstruction weighting differs.
- Calibration, pilot, probe, and final evaluation shots are charged to each method's nominal budget.
- Every method artifact records seeds, edges, shots, estimates, certificates, variance/sensitivity diagnostics, allocation hash, and observation hash.
- Entry point estimates use ridge-stabilized shell observables selected by a worst-case channel certificate, matching the empirical manuscript description.
- CALF-U-Certified abstains when its observed landmark block is not stable under the operational certificate.

## Important interpretation

The `beta_hat` quantity uses the true kernel leverage scores only as a diagnostic. It is never used to allocate shots or select landmarks.

The certified method uses an operational stability test based on the observed landmark-block eigenvalue and a Frobenius bound constructed from entry certificates. This is deliberately conservative. Completion/abstention is therefore an empirical diagnostic of the theorem-friendly implementation, not a proof that every run satisfies all theorem assumptions.

The raw result also records an `oracle_audit_*` reconstruction using the true `lambda_r(K)/4` threshold. This is only a code-path diagnostic; it is not a deployable or certified result and must not be used as headline evidence.

## Install

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the two-size validation audit

```bash
python unified_fresh_audit.py --preset validation --output-dir results_validation
```

This uses:

- `m in {80,120}`
- `d in {3,6}`
- `n in {8,12}`
- `p in {0.03,0.08}`
- one repetition
- one quadratic budget that is large enough to exercise all six methods

## Run the full five-size audit

The full grid is large. Run it in shards:

```bash
python unified_fresh_audit.py \
  --preset full \
  --num-shards 10 \
  --shard-index 0 \
  --output-dir results_full_shard_00
```

Repeat with shard indices `0` through `9`. Then merge:

```bash
python unified_fresh_audit.py \
  --output-dir results_full_merged \
  --merge-shards results_full_shard_00 results_full_shard_01 \
                 results_full_shard_02 results_full_shard_03 \
                 results_full_shard_04 results_full_shard_05 \
                 results_full_shard_06 results_full_shard_07 \
                 results_full_shard_08 results_full_shard_09
```

## Output files

- `raw_results.csv`: one row per method/run
- `calibration_results.csv`: shared calibration records
- `summary.csv` and `summary_by_size_method.csv`
- `integrity_checks.json`
- `run_metadata.json`
- `instances/<config>/instance.npz`
- `artifacts/<config>/<budget>/<method>.npz`
- figures for spectral error and certified completion rate

## Manuscript use

Do not replace the v12 claims with fresh-audit numbers until:

1. all smoke integrity checks pass;
2. the full five-size/five-repetition grid finishes;
3. cluster-balanced bootstrap intervals are computed;
4. a second person independently verifies the result aggregation;
5. the paper labels the audit as newly regenerated rather than the missing historical frozen run.
