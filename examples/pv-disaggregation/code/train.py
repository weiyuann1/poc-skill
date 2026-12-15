"""Step 2: train the patch-Transformer PV disaggregation model for one seed, predict, and score it.

Usage:
  python train.py --data data [--evaluator-dir <dir with evaluation.py>] --seed 0 --out runs/s0 [--aug 0.5] [--splits validation test train]
Writes <out>/{split}_predictions.parquet, <out>/{split}.json (evaluator output), <out>/result.json, <out>/model.pt.
Inputs used: coupled_power_w, irradiance_w_m2, timestamp of the current 7-day window only.
"""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--evaluator-dir', default=None, help='dir containing the official evaluation.py; default: bundled simple evaluator'); ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--epochs', type=int, default=15); ap.add_argument('--threads', type=int, default=5)
ap.add_argument('--d', type=int, default=128); ap.add_argument('--layers', type=int, default=4); ap.add_argument('--patch', type=int, default=4)
ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--bs', type=int, default=32)
ap.add_argument('--aug', type=float, default=0.5, help='prob. of re-synthesising a training window (PV/load rescale + load swap)')
ap.add_argument('--splits', nargs='+', default=['validation'])
ap.add_argument('--method', default='Transformer序列+增强')
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
sys.path.insert(0, str(Path(__file__).resolve().parent)); from evaluator import get_evaluator
EVAL = get_evaluator(a.evaluator_dir, a.data)
load = lambda s: dict(np.load(Path(a.data) / f'cache_{s}.npz'))

def eu_dst(ts_ns):
    """EU daylight-saving period (last Sunday of March 02:00 – last Sunday of October 03:00), derived from timestamps."""
    t = pd.to_datetime(ts_ns.ravel()); out = np.zeros(len(t), bool)
    for y in np.unique(t.year):
        mar = pd.Timestamp(f'{y}-03-31'); mar -= pd.Timedelta(days=(mar.dayofweek + 1) % 7)
        octo = pd.Timestamp(f'{y}-10-31'); octo -= pd.Timedelta(days=(octo.dayofweek + 1) % 7)
        out |= (t >= mar + pd.Timedelta(hours=2)) & (t < octo + pd.Timedelta(hours=3))
    return out.reshape(ts_ns.shape)

def shift(x, k):
    """x[:, t-k] with edge padding (k>0 = look back)."""
    if k == 0: return x
    o = np.empty_like(x)
    if k > 0: o[:, k:] = x[:, :-k]; o[:, :k] = x[:, :1]
    else: o[:, :k] = x[:, -k:]; o[:, k:] = x[:, -1:]
    return o

def inputs(D):
    """10 channels per 15-min step. Missing coupled power -> 0 plus a validity flag.
    irr_c: irradiance moved back by 60 min during EU DST (compensates the clock shift found in data check) and aligned by -1 step."""
    cp, irr, ts = D['cp'], D['irr'], D['ts']; W = cp.shape[0]
    ok = np.isfinite(cp); irr = np.nan_to_num(irr); t = pd.to_datetime(ts.ravel())
    dst = eu_dst(ts); irr_c = shift(np.where(dst, shift(irr, 4), irr), -1)
    h = ((t.hour * 4 + t.minute // 15).to_numpy().reshape(W, -1)) / 96 * 2 * np.pi
    dy = (t.dayofyear.to_numpy().reshape(W, -1)) / 366 * 2 * np.pi
    X = np.stack([np.nan_to_num(cp) / 1000, ok, irr / 1000, irr_c / 1000, np.sin(h), np.cos(h), np.sin(dy), np.cos(dy), dst,
                  np.maximum(0, -np.nan_to_num(cp)) / 1000], -1).astype(np.float32)
    return torch.from_numpy(X)

class Net(nn.Module):
    """Patch (4 steps = 1 h) embedding -> 4-layer pre-norm Transformer encoder over the whole week -> softplus power per step."""
    def __init__(s, cin=10, d=128, L=4, p=4):
        super().__init__(); s.p = p
        s.emb = nn.Linear(cin * p, d); s.pos = nn.Parameter(torch.zeros(1, 672 // p, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), L)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, p))
    def forward(s, x):
        B, T, C = x.shape; z = s.emb(x.reshape(B, T // s.p, s.p * C)) + s.pos
        return nn.functional.softplus(s.head(s.enc(z)).reshape(B, T))

tr, va = load('train'), load('validation')
Xtr, Xva = inputs(tr), inputs(va)
ytr = torch.from_numpy(np.nan_to_num(tr['y'], nan=-1) / 1000).float()
# Augmentation (training only): load = coupled + PV from training labels; new sample = a*PV, b*load (or another window's load aligned by clock time)
LOAD = torch.from_numpy(np.nan_to_num(tr['cp'] + tr['y'], nan=np.nan) / 1000).float()
HOD0 = torch.from_numpy(((tr['ts'][:, 0] // (15 * 60 * 10**9)) % 96).astype(np.int64))
def augment(xb, yb, idx):
    xb, yb = xb.clone(), yb.clone(); B = len(idx)
    use = torch.rand(B) < a.aug
    if not use.any(): return xb, yb
    a_pv = torch.empty(B).uniform_(0.6, 1.6); b_ld = torch.empty(B).uniform_(0.6, 1.6)
    load_ = LOAD[idx].clone()
    swap = use & (torch.rand(B) < 0.5); j = torch.randint(0, len(LOAD), (B,))
    for k in torch.nonzero(swap).ravel().tolist():
        sh = int((HOD0[idx[k]] - HOD0[j[k]]) % 96); load_[k] = torch.roll(LOAD[j[k]], sh)
    y = yb.clamp(min=0) * a_pv[:, None]; ld = load_ * b_ld[:, None]
    cp = ld - y; ok = torch.isfinite(cp) & (yb >= 0)
    cpn = torch.where(ok, cp, torch.zeros_like(cp)); u = use[:, None]
    xb[..., 0] = torch.where(u, cpn, xb[..., 0]); xb[..., 1] = torch.where(u, ok.float(), xb[..., 1])
    xb[..., 9] = torch.where(u, cpn.clamp(min=0) * 0 + (-cpn).clamp(min=0), xb[..., 9])
    yb = torch.where(u, torch.where(yb >= 0, y, yb), yb)
    return xb, yb

net = Net(cin=Xtr.shape[-1], d=a.d, L=a.layers, p=a.patch); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2)
steps = a.epochs * (len(Xtr) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
def predict(X):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 256): out.append(net(X[i:i + 256]))
    net.train(); return torch.cat(out).numpy() * 1000
for ep in range(a.epochs):
    perm = torch.randperm(len(Xtr)); tot = 0
    for i in range(0, len(perm) - a.bs + 1, a.bs):
        b = perm[i:i + a.bs]; xb, y = Xtr[b], ytr[b]
        if a.aug > 0: xb, y = augment(xb, y, b)
        m = y >= 0
        loss = (net(xb) - y).abs()[m].mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
    print(f'epoch {ep} train L1 {tot / (len(perm) // a.bs) * 1000:.2f} W  {time.time() - t0:.0f}s', flush=True)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), out / 'model.pt')
res = {'method': a.method, 'fold': a.seed, 'uses_ground_truth': False, 'args': vars(a)}
for split in a.splits:
    D = va if split == 'validation' else (tr if split == 'train' else load(split))
    pred = predict(Xva if split == 'validation' else inputs(D))
    np.save(out / f'{split}_pred.npy', pred.astype(np.float32))
    f = pd.DataFrame({'system_id': np.repeat(D['dev'], 672), 'timestamp': pd.to_datetime(D['ts'].ravel()), 'prediction_w': pred.astype('float64').ravel()})
    f = f.groupby(['system_id', 'timestamp'], as_index=False, sort=True).prediction_w.mean()  # train windows overlap 1 h -> mean
    p = out / f'{split}_predictions.parquet'; f.to_parquet(p, index=False, compression='zstd')
    r = EVAL(p.resolve(), split)
    (out / f'{split}.json').write_text(json.dumps(r, ensure_ascii=False, allow_nan=False, indent=1))
    print(split, 'MAE', round(r['metrics']['MAE'], 4), flush=True)
    if split == 'validation': res['metrics'] = r['metrics']
    res[f'{split}_MAE'] = r['metrics']['MAE']
(out / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
