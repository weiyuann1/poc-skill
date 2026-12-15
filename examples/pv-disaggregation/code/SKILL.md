---
name: pv-disaggregation-7day-demo
description: Reproduce the 7-day, 15-minute PV disaggregation demo. Input: coupled power (load − PV), irradiance and timestamps of one 7-day window. Output: PV power (W) per 15-min step. Use when asked to reproduce, retrain or evaluate this demo model.
---

# 7-day PV disaggregation (demo reproduction)

Files: `prepare.py` (window arrays), `features.py` (LightGBM features), `train.py` (Transformer), `train_gbm.py` (LightGBM), `blend.py` (0.7·Transformer + 0.3·LightGBM, writes predictions and scores them), `evaluator.py` (pluggable evaluator), `requirements.txt`.

Method = blend of two models with fixed weights 0.7 / 0.3 (not tuned):
1. Patch Transformer over the whole week (1-hour patches, 168 tokens, d=128, 4 layers, L1 loss, 15 epochs, OneCycle lr 1e-3, batch 32). Training-only augmentation with prob 0.5: load = coupled + PV (from training labels); PV × U[0.6,1.6], load × U[0.6,1.6], half of them take another window's load aligned by clock time; coupled power re-synthesised.
2. Point-wise LightGBM (L1, 255 leaves, lr 0.05, 1500 rounds) with window self-calibration features (per-window coupled-vs-irradiance slope, night load, same-clock-time stats, quantiles).
Both use an irradiance feature shifted back by 60 min during DST (derived from timestamps only).

## Data format
`<data root>/dataset/processed/` with `windows.csv` (system_id, split, start, end, missing_points), `device_split.csv` (system_id, split, parquet_path) and one parquet per device with at least `timestamp, coupled_power_w, irradiance_w_m2, pv_w`. See `../sample_data/` (3 synthetic devices, one 7-day window each).

## Steps

```bash
pip install -r requirements.txt        # Python 3.11, CPU only
DATA=../sample_data                    # or the real data root
EVAL=""                                # or: EVAL="--evaluator-dir /path/to/official/evaluator"
python prepare.py $DATA data
for s in 0 1 2; do
  python train.py     --data data $EVAL --seed $s --threads 5 --out runs/tf/s$s
  python train_gbm.py --data data --seed $s --threads 8 --out runs/gbm/s$s
  python blend.py     --data data $EVAL --tf runs/tf/s$s --gbm runs/gbm/s$s --seed $s --out runs/blend/s$s
done
```

Use `--splits validation test train` on all three scripts to also score test/train. Without `--evaluator-dir`, `evaluator.py` reports MAE, WAPE, daytime MAE, RMSE, MBE and N only (indicative, not the official 19 metrics).

On the sample data this is only a smoke test (one training window); the numbers are meaningless.

## Expected results on the full data (validation, 3-seed mean, official evaluator)

| metric | value |
|---|---|
| MAE (W, main) | 36.98 |
| WAPE (%) | 34.57 |
| Daytime MAE (W) | 79.88 |
| DayEnergyAcc(tol) (%) | 96.07 |

Per-seed MAE: 36.85 / 37.13 / 36.97. Final test (seed 0, run once): MAE 37.11 W. Time per seed on a 32-vCPU CPU machine: Transformer ≈ 55 min, LightGBM ≈ 16 min. Thread counts matter for bit-exact reproduction.
