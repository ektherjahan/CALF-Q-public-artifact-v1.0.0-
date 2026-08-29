# Source mapping

The runner was constructed from the uploaded materials:

- Controlled PSD fidelity-kernel generator, shell model, calibration logic,
  landmark baselines, and factorized reconstruction:
  `CALF_SODA27_v12_Reproducibility/scripts/calf/calf_experiment.py`.
- Certified rescaled landmark sampling, thresholded Nyström reconstruction,
  retained-rank checking, and abstention logic:
  CALF-U-Certified as defined in the v12 manuscript and the provisional
  implementation package.

Material changes made for the fresh audit:

- Gaussian observation approximation was replaced by exact categorical
  Hamming-shell streams.
- Pair-specific streams are shared and prefix-nested across methods.
- CALF-U and CALF-W use the same acquisition and observations.
- The primary empirical fit is unweighted CALF-U; CALF-W is its weighted
  same-data ablation.
- An operational certification test was added; an oracle threshold is stored
  separately only as an implementation diagnostic.
- The package explicitly labels all outputs as a fresh audit rather than a
  reproduction of missing historical raw runs.
