from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EMPIRICAL_METHODS = [
    "entrywise_uniform",
    "uniform_nystrom",
    "pilot_rls_nystrom",
    "CALF-U",
    "CALF-W",
]
DISPLAY = {
    "entrywise_uniform": "Entrywise uniform",
    "uniform_nystrom": "Uniform Nyström",
    "pilot_rls_nystrom": "Pilot ridge-leverage Nyström",
    "CALF-U": "CALF-U",
    "CALF-W": "CALF-W",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile_bootstrap(values: np.ndarray, reps: int = 10000, seed: int = 20260726) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (math.nan, math.nan, math.nan)
    median = float(np.median(values))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(reps, len(values)))
    samples = np.median(values[indices], axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return median, float(low), float(high)


def shared_budget_cluster_ratios(raw: pd.DataFrame, numerator: str, denominator: str) -> pd.DataFrame:
    cols = ["config_id", "m", "d", "n", "p", "rep", "budget_id", "budget_tag", "nominal_budget", "rel_spec"]
    a = raw[(raw.method == numerator) & (raw.status == "completed")][cols].rename(columns={"rel_spec": "num"})
    b = raw[(raw.method == denominator) & (raw.status == "completed")][cols].rename(columns={"rel_spec": "den"})
    merged = a.merge(
        b[["budget_id", "den"]], on="budget_id", how="inner", validate="one_to_one"
    )
    merged = merged[(merged["num"] > 0) & (merged["den"] > 0)].copy()
    merged["ratio"] = merged["num"] / merged["den"]
    clusters = (
        merged.groupby(["config_id", "m", "d", "n", "p", "rep"], as_index=False)
        .agg(cluster_ratio=("ratio", "median"), shared_budgets=("ratio", "size"))
    )
    clusters["numerator"] = numerator
    clusters["denominator"] = denominator
    return clusters


def ratio_summary(clusters: pd.DataFrame, reps: int = 10000) -> pd.DataFrame:
    rows = []
    for (m, numerator, denominator), group in clusters.groupby(["m", "numerator", "denominator"]):
        median, low, high = percentile_bootstrap(
            group.cluster_ratio.to_numpy(), reps=reps,
            seed=20260726 + int(m) + sum(map(ord, numerator + denominator)),
        )
        rows.append({
            "m": int(m),
            "numerator": numerator,
            "denominator": denominator,
            "clusters": int(len(group)),
            "median_ratio": median,
            "ci_low": low,
            "ci_high": high,
            "win_rate": float(np.mean(group.cluster_ratio < 1.0)),
            "median_shared_budgets": float(np.median(group.shared_budgets)),
        })
    return pd.DataFrame(rows).sort_values(["numerator", "denominator", "m"])


def cluster_method_summary(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    completed = raw[(raw.method.isin(EMPIRICAL_METHODS)) & (raw.status == "completed")].copy()
    cluster = (
        completed.groupby(["config_id", "m", "d", "n", "p", "rep", "method"], as_index=False)
        .agg(
            cluster_median_rel_spec=("rel_spec", "median"),
            cluster_median_rel_fro=("rel_fro", "median"),
            cluster_median_offdiag_mae=("offdiag_mae", "median"),
            cluster_median_accuracy=("accuracy", "median"),
            cluster_median_total_shots=("total_shots", "median"),
            cluster_median_runtime=("runtime_sec", "median"),
            budgets=("budget_id", "size"),
        )
    )
    rows = []
    for (m, method), group in cluster.groupby(["m", "method"]):
        med, lo, hi = percentile_bootstrap(group.cluster_median_rel_spec.to_numpy(), seed=20260726 + int(m) + sum(map(ord, method)))
        rows.append({
            "m": int(m), "method": method, "clusters": len(group),
            "median_cluster_rel_spec": med, "rel_spec_ci_low": lo, "rel_spec_ci_high": hi,
            "median_cluster_rel_fro": float(np.median(group.cluster_median_rel_fro)),
            "median_cluster_offdiag_mae": float(np.median(group.cluster_median_offdiag_mae)),
            "median_cluster_accuracy": float(np.median(group.cluster_median_accuracy)),
            "median_total_shots": float(np.median(group.cluster_median_total_shots)),
            "median_runtime_sec": float(np.median(group.cluster_median_runtime)),
            "median_budgets": float(np.median(group.budgets)),
        })
    return cluster, pd.DataFrame(rows).sort_values(["m", "method"])


def certified_summary(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cert = raw[raw.method == "CALF-U-Certified"].copy()
    status = (
        cert.groupby(["m", "status"], as_index=False)
        .size().rename(columns={"size": "runs"})
    )
    summary = (
        cert.groupby("m", as_index=False)
        .agg(
            runs=("status", "size"),
            completion_rate=("status", lambda x: float(np.mean(x == "completed"))),
            median_beta_hat=("beta_hat", "median"),
            median_mean_certificate=("mean_certificate", "median"),
            median_w_error_bound=("w_error_bound", "median"),
            median_rth_observed_eigenvalue=("rth_observed_eigenvalue", "median"),
            oracle_availability=("oracle_audit_rel_spec", lambda x: float(np.mean(np.isfinite(x)))),
            oracle_median_rel_spec=("oracle_audit_rel_spec", "median"),
        )
    )
    return status, summary


def integrity_checks(raw: pd.DataFrame, calibration: pd.DataFrame) -> dict:
    expected_methods = set(EMPIRICAL_METHODS + ["CALF-U-Certified"])
    budget_groups = raw.groupby("budget_id")
    common_kernel = budget_groups.kernel_hash.nunique().le(1).all()
    within_budget = bool((raw.budget_utilization <= 1.0000001).all())
    shared_pairs = []
    for budget_id, group in budget_groups:
        methods = set(group.method)
        if {"CALF-U", "CALF-W"}.issubset(methods):
            u = group[group.method == "CALF-U"].iloc[0]
            w = group[group.method == "CALF-W"].iloc[0]
            shared_pairs.append(
                u.allocation_hash == w.allocation_hash and u.observation_hash == w.observation_hash
            )
    configs = raw[["config_id", "m", "d", "n", "p", "rep"]].drop_duplicates()
    expected_configs = 5 * 2 * 2 * 2 * 5
    rep_counts = configs.groupby(["m", "d", "n", "p"]).rep.nunique()
    result = {
        "rows": int(len(raw)),
        "base_configurations": int(len(configs)),
        "expected_base_configurations": expected_configs,
        "base_grid_complete": bool(len(configs) == expected_configs and (rep_counts == 5).all()),
        "all_common_kernel_hashes": bool(common_kernel),
        "all_calf_u_w_shared": bool(all(shared_pairs)) if shared_pairs else False,
        "all_within_budget": within_budget,
        "calibration_rows": int(len(calibration)),
        "methods_present": sorted(raw.method.unique().tolist()),
        "expected_methods": sorted(expected_methods),
        "all_expected_methods_present": expected_methods.issubset(set(raw.method.unique())),
        "nonfinite_completed_rel_spec": int(raw[(raw.status == "completed") & ~np.isfinite(raw.rel_spec)].shape[0]),
        "duplicate_method_budget_rows": int(raw.duplicated(["budget_id", "method"]).sum()),
    }
    return result


def plot_ratio(summary: pd.DataFrame, numerator: str, denominator: str, output: Path, title: str) -> None:
    group = summary[(summary.numerator == numerator) & (summary.denominator == denominator)].sort_values("m")
    if group.empty:
        return
    yerr = np.vstack([group.median_ratio - group.ci_low, group.ci_high - group.median_ratio])
    plt.figure(figsize=(7.4, 4.8))
    plt.errorbar(group.m, group.median_ratio, yerr=yerr, marker="o", capsize=4)
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.xlabel("Kernel size m")
    plt.ylabel(f"{DISPLAY.get(numerator,numerator)} / {DISPLAY.get(denominator,denominator)} spectral-error ratio")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def make_report(raw: pd.DataFrame, ratio: pd.DataFrame, method_summary: pd.DataFrame, cert_summary_df: pd.DataFrame, integrity: dict) -> str:
    def ratio_rows(num: str, den: str) -> str:
        g = ratio[(ratio.numerator == num) & (ratio.denominator == den)].sort_values("m")
        lines = ["| m | Median ratio | 95% cluster bootstrap CI | Win rate |", "|---:|---:|---:|---:|"]
        for _, r in g.iterrows():
            lines.append(f"| {int(r.m)} | {r.median_ratio:.3f} | [{r.ci_low:.3f}, {r.ci_high:.3f}] | {100*r.win_rate:.1f}% |")
        return "\n".join(lines)

    u405 = ratio[(ratio.numerator == "CALF-U") & (ratio.denominator == "entrywise_uniform") & (ratio.m == 405)]
    w_u_405 = ratio[(ratio.numerator == "CALF-W") & (ratio.denominator == "CALF-U") & (ratio.m == 405)]
    headline = "not available"
    if len(u405):
        r = u405.iloc[0]
        headline = f"{r.median_ratio:.3f} (95% CI [{r.ci_low:.3f}, {r.ci_high:.3f}])"
    wu = "not available"
    if len(w_u_405):
        r = w_u_405.iloc[0]
        wu = f"{r.median_ratio:.3f} (95% CI [{r.ci_low:.3f}, {r.ci_high:.3f}])"

    cert_total = int(cert_summary_df.runs.sum()) if len(cert_summary_df) else 0
    cert_completed = int(round(float((cert_summary_df.runs * cert_summary_df.completion_rate).sum()))) if len(cert_summary_df) else 0

    return f"""# CALF-Q fresh five-size empirical audit report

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
{json.dumps(integrity, indent=2)}
```

## Cluster-balanced CALF-U versus entrywise recovery

For each independent `(m,d,n,p,rep)` cluster, the spectral-error ratio is first
computed on every shared nominal budget and then reduced to the median. The
reported interval bootstraps independent clusters, not repeated budget rows.

{ratio_rows('CALF-U', 'entrywise_uniform')}

At `m=405`, the regenerated CALF-U/entrywise ratio is **{headline}**.

## CALF-W versus CALF-U on identical acquisition and observations

{ratio_rows('CALF-W', 'CALF-U')}

At `m=405`, the regenerated CALF-W/CALF-U ratio is **{wu}**.

## Other baselines versus entrywise recovery

### Uniform Nyström

{ratio_rows('uniform_nystrom', 'entrywise_uniform')}

### Pilot ridge-leverage Nyström

{ratio_rows('pilot_rls_nystrom', 'entrywise_uniform')}

## CALF-U-Certified diagnostic

The certified path completed in **{cert_completed} of {cert_total}** method-budget
runs. Any oracle-threshold fields are implementation diagnostics only and must
not be presented as operationally certified results.

## Manuscript decision rule

The fresh numbers should replace the historical matrix-audit claims only after a
second independent aggregation check. The manuscript must not preserve a
historical headline number when it conflicts with this regenerated audit. It
must also continue to distinguish the theorem-level CALF-U-Certified object from
the conditional factorized CALF-U implementation.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = args.output_dir / "figures"
    figures.mkdir(exist_ok=True)

    raw = pd.read_csv(args.merged_dir / "raw_results.csv")
    calibration = pd.read_csv(args.merged_dir / "calibration_results.csv")
    raw.to_csv(args.output_dir / "raw_results_all_methods.csv", index=False)
    raw[raw.method.isin(EMPIRICAL_METHODS)].to_csv(args.output_dir / "empirical_raw_results.csv", index=False)
    raw[raw.method == "CALF-U-Certified"].to_csv(args.output_dir / "certified_diagnostics_raw.csv", index=False)
    calibration.to_csv(args.output_dir / "calibration_results.csv", index=False)

    cluster, method_summary = cluster_method_summary(raw)
    cluster.to_csv(args.output_dir / "cluster_method_medians.csv", index=False)
    method_summary.to_csv(args.output_dir / "method_summary_by_size.csv", index=False)

    comparisons = [
        ("CALF-U", "entrywise_uniform"),
        ("CALF-W", "entrywise_uniform"),
        ("CALF-W", "CALF-U"),
        ("uniform_nystrom", "entrywise_uniform"),
        ("pilot_rls_nystrom", "entrywise_uniform"),
        ("CALF-U", "pilot_rls_nystrom"),
    ]
    clusters = pd.concat([shared_budget_cluster_ratios(raw, a, b) for a, b in comparisons], ignore_index=True)
    ratios = ratio_summary(clusters)
    clusters.to_csv(args.output_dir / "cluster_balanced_ratios.csv", index=False)
    ratios.to_csv(args.output_dir / "ratio_summary_with_bootstrap.csv", index=False)

    status, cert = certified_summary(raw)
    status.to_csv(args.output_dir / "certified_status_by_size.csv", index=False)
    cert.to_csv(args.output_dir / "certified_summary_by_size.csv", index=False)

    integrity = integrity_checks(raw, calibration)
    integrity.update({
        "raw_results_sha256": sha256(args.merged_dir / "raw_results.csv"),
        "calibration_results_sha256": sha256(args.merged_dir / "calibration_results.csv"),
    })
    (args.output_dir / "aggregation_integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")

    plot_ratio(ratios, "CALF-U", "entrywise_uniform", figures / "calf_u_vs_entrywise_ratio.png", "Fresh audit: CALF-U versus entrywise")
    plot_ratio(ratios, "CALF-W", "CALF-U", figures / "calf_w_vs_calf_u_ratio.png", "Fresh audit: calibration weighting versus unweighted fit")
    plot_ratio(ratios, "pilot_rls_nystrom", "entrywise_uniform", figures / "pilot_rls_vs_entrywise_ratio.png", "Fresh audit: pilot ridge-leverage Nyström versus entrywise")

    # Method-level cluster medians by size.
    plt.figure(figsize=(8.2, 5.0))
    for method, group in method_summary.groupby("method"):
        group = group.sort_values("m")
        plt.plot(group.m, group.median_cluster_rel_spec, marker="o", label=DISPLAY.get(method, method))
    plt.yscale("log")
    plt.xlabel("Kernel size m")
    plt.ylabel("Median cluster spectral error")
    plt.title("Fresh five-size shared-observation audit")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(figures / "method_spectral_error_by_size.png", dpi=220)
    plt.close()

    report = make_report(raw, ratios, method_summary, cert, integrity)
    (args.output_dir / "FRESH_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
