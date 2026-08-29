# CALF-Q fresh five-size shared-observation audit

This directory contains a newly regenerated matrix audit. It does not claim to
reconstruct the unavailable historical frozen raw runs.

## Grid

- Matrix size: 80, 120, 180, 270, 405
- Latent dimension: 3, 6
- Measured qubits: 8, 12
- Symmetric bit-flip probability: 0.03, 0.08
- Independent repetitions: 5
- Low-rank nominal-budget multipliers: 1, 2, 4, 8
- Quadratic budgets: 2 and 4 shots per off-diagonal pair
- Calibration share: 5%

## Empirical methods

1. Entrywise uniform recovery
2. Uniform Nyström
3. Pilot ridge-leverage Nyström
4. CALF-U
5. CALF-W

CALF-U and CALF-W share the same acquisition, shot allocation, and exact
Hamming-shell observations. They differ only in the final factorization weights.

## Certified diagnostic

CALF-U-Certified is stored separately as a completion/abstention diagnostic. It
is not included as a performance method when it abstains. Fields beginning with
`oracle_audit_` use an oracle threshold only to exercise the reconstruction code
path; they are not operational certificates and are not manuscript headline
results.

## Reproduction

The executable runner is `unified_fresh_audit.py`. The full run is divided into
five deterministic shards. `aggregate_fresh_audit.py` computes cluster-balanced
ratios and 10,000-replicate cluster bootstrap intervals. `verify_aggregation.py`
independently recomputes the non-bootstrap medians and checks the grid,
shared-observation hashes, and shot accounting.

## Evidence boundary

The audit can support empirical statements only about this regenerated code and
configuration. It does not establish an unconditional theorem for the nonconvex
CALF-U solver, does not alter the theorem assumptions of CALF-U-Certified, and
does not support a hardware-advantage claim.
