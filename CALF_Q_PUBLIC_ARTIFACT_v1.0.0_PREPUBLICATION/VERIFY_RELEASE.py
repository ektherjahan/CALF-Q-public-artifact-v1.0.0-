from pathlib import Path
import hashlib, csv, json, subprocess, sys
import pandas as pd

ROOT=Path(__file__).resolve().parent

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

manifest=ROOT/'MANIFEST.csv'
rows=list(csv.DictReader(manifest.open(newline='',encoding='utf-8')))
errors=[]
for row in rows:
    p=ROOT/row['path']
    if not p.exists(): errors.append(f"missing: {row['path']}"); continue
    if p.stat().st_size!=int(row['size_bytes']): errors.append(f"size mismatch: {row['path']}")
    if sha256(p)!=row['sha256']: errors.append(f"hash mismatch: {row['path']}")

raw=pd.read_csv(ROOT/'main_five_size_audit/analysis/raw_results_all_methods.csv')
required=['instance_seed','budget_seed','observation_seed','kernel_hash','allocation_hash','observation_hash','method','budget_id','m','d','n','p','rep']
missing=[c for c in required if c not in raw.columns]
if missing: errors.append('missing required raw columns: '+','.join(missing))
if len(raw)!=6660: errors.append(f'unexpected raw row count: {len(raw)} != 6660')
cal=pd.read_csv(ROOT/'main_five_size_audit/analysis/calibration_results.csv')
if len(cal)!=1200: errors.append(f'unexpected calibration row count: {len(cal)} != 1200')
comp=json.loads((ROOT/'recovered_runner/r1b_pinned_environment_spotcheck_2026-08-28/comparison.json').read_text())
if not comp.get('exact_match_all_non_runtime_fields'): errors.append('R1-B spotcheck comparison is not exact')

report={'all_pass':not errors,'manifest_files_checked':len(rows),'raw_rows':len(raw),'calibration_rows':len(cal),'required_raw_columns_present':not missing,'spotcheck_exact':comp.get('exact_match_all_non_runtime_fields'),'errors':errors}
(ROOT/'RELEASE_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
if errors: raise SystemExit(1)
