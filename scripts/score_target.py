"""Score all samples for one target. Reports model-ranked sample AND best-of-N (so ranking quality is visible)."""
import sys, glob, json, numpy as np, pandas as pd
from structpred_eval.score import score_pair
pid, ref, pred_dir, out = sys.argv[1:5]
rows = []
for cif in sorted(glob.glob(f"{pred_dir}/pred.model_idx_*.cif") + glob.glob(f"{pred_dir}/pred.model_idx_*.pdb")):
    idx = int(cif.rsplit("_", 1)[1].split(".")[0])
    r = score_pair(ref, cif); r.update(pdb_id=pid, sample=idx)
    try: r["model_confidence"] = float(np.load(f"{pred_dir}/scores.model_idx_{idx}.npz")["aggregate_score"][0])
    except Exception: r["model_confidence"] = np.nan
    rows.append(r)
pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
