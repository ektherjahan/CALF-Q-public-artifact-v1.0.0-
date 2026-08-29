from pathlib import Path
from dataclasses import replace
import argparse
import unified_fresh_audit as u

parser=argparse.ArgumentParser()
parser.add_argument('--cal-share',type=float,required=True)
parser.add_argument('--output-dir',type=Path,required=True)
parser.add_argument('--shard-index',type=int,default=0)
parser.add_argument('--num-shards',type=int,default=1)
args=parser.parse_args()

base=u.PRESETS['full']
name=f'm80_cal{args.cal_share:.2f}'
u.PRESETS[name]=replace(base,m_values=(80,),calibration_fraction=args.cal_share,save_arrays=False,save_matrices=False)
_orig=u.make_budget_specs

def fixed_nominal_budget_specs(m,c,preset):
    # Keep the v25 audit's nominal total budgets fixed (defined at 5% calibration)
    # and reallocate only the calibration/evaluation split.
    return _orig(m,c,replace(preset,calibration_fraction=0.05))

u.make_budget_specs=fixed_nominal_budget_specs
u.run_audit(name,args.output_dir,base_seed=20260725,shard_index=args.shard_index,num_shards=args.num_shards)
