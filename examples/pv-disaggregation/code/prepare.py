"""Step 1: slice the customer's fixed 7-day windows into arrays.

Usage: python prepare.py <data root> <out dir>
<data root> contains dataset/processed/{windows.csv, device_split.csv, standard_15min/*.parquet}
(see ../sample_data for the format).
Reads only coupled_power_w, irradiance_w_m2, timestamp (inputs) and pv_w (label, for training/scoring)
from dataset/processed/standard_15min, following dataset/processed/windows.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

pkg, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
B = pkg / 'dataset/processed'
w = pd.read_csv(B / 'windows.csv', dtype={'system_id': str}, parse_dates=['start', 'end'])
s = pd.read_csv(B / 'device_split.csv', dtype={'system_id': str}).set_index('system_id')
for split in ['train', 'validation', 'test']:
    ws = w[w.split == split]; o = {k: [] for k in ['cp', 'irr', 'y', 'ts']}; dev = []
    for d, g in ws.groupby('system_id', sort=True):
        df = pd.read_parquet(B / s.parquet_path[d], columns=['timestamp', 'coupled_power_w', 'irradiance_w_m2', 'pv_w']).set_index('timestamp')
        for st in g.start:
            wk = df.loc[st: st + pd.Timedelta(minutes=15 * 671)]
            assert len(wk) == 672, (d, st)
            o['cp'].append(wk.coupled_power_w.to_numpy(np.float32)); o['irr'].append(wk.irradiance_w_m2.to_numpy(np.float32))
            o['y'].append(wk.pv_w.to_numpy(np.float32)); o['ts'].append(wk.index.to_numpy('datetime64[ns]').astype(np.int64)); dev.append(d)
    np.savez(out / f'cache_{split}.npz', **{k: np.stack(v) for k, v in o.items()}, dev=np.array(dev))
    print(split, len(dev), 'windows')
