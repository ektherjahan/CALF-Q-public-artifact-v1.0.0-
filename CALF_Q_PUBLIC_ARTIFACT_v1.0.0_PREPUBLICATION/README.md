# CALF-Q reproducibility artifact v1.0.0 (prepublication)

## Purpose

This package is the prepublication artifact prepared for CALF-Q Round-2 reproducibility revision R1. It contains the frozen five-size matrix audit records, deterministic seed columns, kernel/allocation/observation hashes, aggregation and independent verification scripts, the recovered `unified_fresh_audit.py` runner, an exact recovered-runner validation environment, and supporting R2/R4 diagnostic records.

The package does **not** invent missing historical QPU metadata. The original IBM job/session IDs and exact historical Qiskit/Qiskit Aer/Qiskit IBM Runtime patch versions remain unavailable in the retained archives.

## Main contents

- `main_five_size_audit/analysis/raw_results_all_methods.csv` - 6,660 method-budget rows with seeds and hashes.
- `main_five_size_audit/analysis/calibration_results.csv` - 1,200 calibration records.
- `main_five_size_audit/aggregate_fresh_audit.py` - aggregation pipeline.
- `main_five_size_audit/verify_aggregation.py` - independent aggregation verification.
- `recovered_runner/unified_fresh_audit.py` - recovered raw-data generation runner.
- `recovered_runner/r1b_pinned_environment_spotcheck_2026-08-28/` - fresh validation rerun reproducing 33/33 rows and 51/51 non-runtime fields for the frozen configuration `m80_d3_n8_p0.03_rep0`.
- `environment/` - exact recovery-environment lock and full `pip freeze`.
- `round2_calibration_share_m80/` - R2 matrix calibration-share rerun material.
- `certificate_budget_scaling/` - R4/Table-10 planning-scale support material.
- `SHA256SUMS.txt` and `MANIFEST.csv` - release integrity records.

## Verification

From the artifact root:

```bash
python VERIFY_RELEASE.py
python main_five_size_audit/verify_aggregation.py --analysis-dir main_five_size_audit/analysis
```

Expected result: both commands exit successfully and report all checks passing.

## Recovered-runner environment

Use CPython 3.13.5 and install:

```bash
python -m pip install -r environment/requirements-recovered-runner.txt
```

This environment is for the recovered **classical matrix-audit runner** only. Qiskit, Qiskit Aer, and Qiskit IBM Runtime are not imported by `unified_fresh_audit.py` and were not installed for the R1-B validation rerun. The exact historical QPU software versions remain unrecoverable.

## Public release step still required

Before journal resubmission, the authors must publish this frozen directory in a public repository, create an immutable release, archive that release in Zenodo or an equivalent service, and insert the resulting repository URL and DOI into the manuscript and response letter. `RELEASE_METADATA_TEMPLATE.json` and `CITATION.md` contain the fields that must be finalized.

## License

Code: MIT. Data/documentation: CC BY 4.0. See `LICENSE.md`.
