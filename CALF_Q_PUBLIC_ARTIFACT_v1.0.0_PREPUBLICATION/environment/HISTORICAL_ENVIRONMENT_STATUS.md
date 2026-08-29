# Historical environment status

The exact software environment used for the original historical Qiskit/QPU executions is **not recoverable from the retained archives**. In particular, the exact historical patch versions of Qiskit, Qiskit Aer, and Qiskit IBM Runtime are not present in the preserved records and are not inferred.

To provide a reproducible environment for the recovered classical matrix-audit runner, the R1-B validation rerun on 2026-08-28 used the exact environment in `recovered-runner-environment-lock.json` and `requirements-recovered-runner.txt`. `unified_fresh_audit.py` does not import Qiskit, Qiskit Aer, or Qiskit IBM Runtime, so those packages were not installed in the recovery environment.

The recovered-runner environment must therefore **not** be described as the historical QPU environment. Its purpose is only to document and reproduce the recovered matrix-audit spot check.
