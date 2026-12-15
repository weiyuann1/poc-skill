"""Step 2b: point-wise LightGBM (L1) with window self-calibration features, one seed. Same inputs as train.py.

Usage: python train_gbm.py --data data --seed 0 --out runs_gbm/s0 [--splits validation test train]
Writes <out>/{split}_pred.npy (window x 672 array, same order as the cache) and result.json.
"""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np, lightgbm as lgb
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent)); from features import build
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--splits', nargs='+', default=['validation'])
a = ap.parse_args(); t0 = time.time()
load = lambda s: dict(np.load(Path(a.data) / f'cache_{s}.npz'))
tr = load('train'); Xtr, names = build(tr); ytr = tr['y'].ravel(); m = np.isfinite(ytr)
ds = lgb.Dataset(Xtr[m], ytr[m], feature_name=names, free_raw_data=True)
params = dict(objective='l1', learning_rate=0.05, num_leaves=255, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, seed=a.seed, num_threads=a.threads, verbose=-1, max_bin=255)
bst = lgb.train(params, ds, 1500); del Xtr, ds
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); bst.save_model(str(out / 'model.txt'))
for split in a.splits:
    D = tr if split == 'train' else load(split); X, _ = build(D)
    pred = np.maximum(0, bst.predict(X, num_threads=a.threads)).reshape(D['y'].shape).astype(np.float32)
    np.save(out / f'{split}_pred.npy', pred); print(split, 'done', f'{time.time() - t0:.0f}s', flush=True)
