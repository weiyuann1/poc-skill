"""Step 3: blend Transformer (weight 0.7) and LightGBM (0.3) predictions, write the prediction file and score it.

Usage: python blend.py --data data [--evaluator-dir <dir>] --tf runs/s0 --gbm runs_gbm/s0 --out final/s0 --seed 0 [--splits validation test train]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--evaluator-dir', default=None)
ap.add_argument('--tf', required=True); ap.add_argument('--gbm', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--w_tf', type=float, default=0.7)
ap.add_argument('--splits', nargs='+', default=['validation']); ap.add_argument('--method', default='融合:Transformer+增强(0.7)+GBM(0.3)')
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent)); from evaluator import get_evaluator
EVAL = get_evaluator(a.evaluator_dir, a.data)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
res = {'method': a.method, 'fold': a.seed, 'uses_ground_truth': False}
for split in a.splits:
    D = dict(np.load(Path(a.data) / f'cache_{split}.npz'))
    pred = (a.w_tf * np.load(Path(a.tf) / f'{split}_pred.npy') + (1 - a.w_tf) * np.load(Path(a.gbm) / f'{split}_pred.npy')) / 1.0
    f = pd.DataFrame({'system_id': np.repeat(D['dev'], 672), 'timestamp': pd.to_datetime(D['ts'].ravel()), 'prediction_w': pred.astype('float64').ravel()})
    f = f.groupby(['system_id', 'timestamp'], as_index=False, sort=True).prediction_w.mean()  # overlapping train windows -> mean
    p = out / f'{split}_predictions.parquet'; f.to_parquet(p, index=False, compression='zstd')
    r = EVAL(p.resolve(), split)
    (out / f'{split}.json').write_text(json.dumps(r, ensure_ascii=False, allow_nan=False, indent=1))
    print(split, 'MAE', round(r['metrics']['MAE'], 4), flush=True)
    if split == 'validation': res['metrics'] = r['metrics']
    res[f'{split}_MAE'] = r['metrics']['MAE']
(out / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
