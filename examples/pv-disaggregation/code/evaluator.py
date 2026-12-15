"""Pluggable evaluator.

get_evaluator(evaluator_dir, data_dir) returns f(pred_parquet, split) -> {"metrics": {...}, ...}.
- If evaluator_dir is given, it must contain the official evaluation.py with
  evaluate_predictions(path, split=...). The official evaluator (19 metrics) is NOT bundled here.
- Otherwise a minimal evaluator is used: labels come from <data_dir>/cache_<split>.npz built by prepare.py.
  It reports MAE, WAPE, daytime MAE, RMSE, MBE and N only, so numbers are indicative, not official.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd


def _labels(data_dir, split):
    D = np.load(Path(data_dir) / f'cache_{split}.npz')
    f = pd.DataFrame({'system_id': np.repeat(D['dev'], D['y'].shape[1]),
                      'timestamp': pd.to_datetime(D['ts'].ravel()),
                      'y': D['y'].ravel().astype('float64'), 'irr': D['irr'].ravel().astype('float64')})
    return f.groupby(['system_id', 'timestamp'], as_index=False, sort=True).mean()  # overlapping windows: identical values


def simple_evaluate(pred_path, split, data_dir):
    p = pd.read_parquet(pred_path)
    m = _labels(data_dir, split).merge(p, on=['system_id', 'timestamp'], how='left')
    if m.prediction_w.isna().any():
        raise ValueError(f'{int(m.prediction_w.isna().sum())} label points have no prediction')
    m = m[np.isfinite(m.y)]
    e = m.prediction_w - m.y
    day = np.nan_to_num(m.irr) > 0  # daytime = irradiance > 0 (approximation of the official definition)
    metrics = {'MAE': float(e.abs().mean()), 'WAPE': float(e.abs().sum() / max(m.y.abs().sum(), 1e-9) * 100),
               '白天MAE': float(e[day].abs().mean()), 'RMSE': float(np.sqrt((e ** 2).mean())),
               'MBE': float(e.mean()), 'N': int(len(m))}
    return {'split': split, 'mode': 'simple', 'metrics': metrics}


def get_evaluator(evaluator_dir=None, data_dir=None):
    if evaluator_dir:
        sys.path.insert(0, str(Path(evaluator_dir).resolve()))
        import evaluation as EV
        return lambda path, split: EV.evaluate_predictions(path, split=split)
    return lambda path, split: simple_evaluate(path, split, data_dir)
