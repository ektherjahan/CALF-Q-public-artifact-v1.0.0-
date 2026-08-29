#!/usr/bin/env python3
from pathlib import Path
import zipfile, io
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
with zipfile.ZipFile(HERE.parent/"CALF_Fresh_FiveSize_Audit_Summary_v1.zip") as z:
    df = pd.read_csv(io.BytesIO(z.read("analysis/certified_diagnostics_raw.csv")))

df["c_ratio"] = df["theorem_c_required"]/df["sampled_landmarks_with_replacement"]
df["query_bound_current"] = df["m"]*df["sampled_landmarks_with_replacement"] + df["sampled_landmarks_with_replacement"]**2
df["query_bound_required"] = df["m"]*df["theorem_c_required"] + df["theorem_c_required"]**2
df["kappa_query_bound"] = df["query_bound_required"]/df["query_bound_current"]
pos = df["rth_observed_eigenvalue"] > 1e-12
df["kappa_stability_diag"] = np.where(pos,(df["w_error_bound"]/df["rth_observed_eigenvalue"])**2,np.inf)
df["kappa_optimistic_lb"] = np.maximum(df["kappa_query_bound"],df["kappa_stability_diag"])

assert len(df)==1200
assert (df["sampled_landmarks_with_replacement"] < df["theorem_c_required"]).all()
assert df.groupby("config_id")["sampled_landmarks_with_replacement"].nunique().eq(1).all()

rows=[]
for m,g in df.groupby("m"):
    f=g[np.isfinite(g["kappa_stability_diag"])]
    flb=g[np.isfinite(g["kappa_optimistic_lb"])]
    rows.append({
        "m":int(m),"runs":len(g),
        "current_c_median":g["sampled_landmarks_with_replacement"].median(),
        "required_c_median":g["theorem_c_required"].median(),
        "required_c_p90":g["theorem_c_required"].quantile(.9),
        "c_ratio_median":g["c_ratio"].median(),
        "required_c_exceeds_m_fraction":(g["theorem_c_required"]>g["m"]).mean(),
        "kappa_query_bound_median":g["kappa_query_bound"].median(),
        "kappa_query_bound_p90":g["kappa_query_bound"].quantile(.9),
        "finite_stability_fraction":len(f)/len(g),
        "kappa_stability_median_finite":f["kappa_stability_diag"].median(),
        "kappa_stability_p90_finite":f["kappa_stability_diag"].quantile(.9),
        "kappa_optimistic_lb_median_finite":flb["kappa_optimistic_lb"].median(),
        "kappa_optimistic_lb_p90_finite":flb["kappa_optimistic_lb"].quantile(.9),
    })
out=pd.DataFrame(rows)
out.to_csv(HERE/"certificate_budget_scaling_by_size.csv",index=False)
df.to_csv(HERE/"certificate_budget_scaling_raw.csv",index=False)
print(out.to_string(index=False))
