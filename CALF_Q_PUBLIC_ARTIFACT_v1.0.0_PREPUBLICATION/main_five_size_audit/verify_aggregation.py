from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--analysis-dir', type=Path, required=True)
    args=ap.parse_args()
    d=args.analysis_dir
    raw=pd.read_csv(d/'raw_results_all_methods.csv')
    ratios=pd.read_csv(d/'ratio_summary_with_bootstrap.csv')
    clusters=pd.read_csv(d/'cluster_balanced_ratios.csv')
    checks={}
    checks['five_sizes']=sorted(raw.m.unique().tolist()) == [80,120,180,270,405]
    checks['five_reps_each_cell']=bool((raw[['config_id','m','d','n','p','rep']].drop_duplicates().groupby(['m','d','n','p']).rep.nunique()==5).all())
    checks['five_empirical_methods']=set(['entrywise_uniform','uniform_nystrom','pilot_rls_nystrom','CALF-U','CALF-W']).issubset(set(raw.method))
    checks['certified_separate']=bool((raw.method=='CALF-U-Certified').any())
    checks['no_budget_overrun']=bool((raw.budget_utilization <= 1.0000001).all())
    checks['calf_shared']=True
    for _,g in raw.groupby('budget_id'):
        u=g[g.method=='CALF-U']; w=g[g.method=='CALF-W']
        if len(u)==1 and len(w)==1:
            checks['calf_shared'] &= (u.iloc[0].allocation_hash==w.iloc[0].allocation_hash and u.iloc[0].observation_hash==w.iloc[0].observation_hash)
    # Independently recompute medians (not bootstrap bounds).
    median_checks=[]
    for _, row in ratios.iterrows():
        vals=clusters[(clusters.m==row.m)&(clusters.numerator==row.numerator)&(clusters.denominator==row.denominator)].cluster_ratio.dropna().to_numpy()
        median_checks.append(np.isclose(np.median(vals), row.median_ratio, rtol=0, atol=1e-12))
    checks['ratio_medians_recompute']=bool(all(median_checks))
    checks['unique_budget_method']=not raw.duplicated(['budget_id','method']).any()
    report={'all_pass':bool(all(checks.values())), 'checks':checks}
    (d/'independent_aggregation_verification.json').write_text(json.dumps(report,indent=2), encoding='utf-8')
    print(json.dumps(report,indent=2))
    if not report['all_pass']:
        raise SystemExit(1)

if __name__=='__main__': main()
