"""逐点特征：只用窗口内 coupled_power_w、irradiance_w_m2、timestamp 及其衍生量。不读标签。"""
import numpy as np, pandas as pd

def eu_dst(ts_ns):
    """欧盟夏令时规则（3 月最后一个周日 ~ 10 月最后一个周日），由时间戳推出。"""
    t = pd.to_datetime(ts_ns.ravel())
    out = np.zeros(len(t), bool)
    for y in np.unique(t.year):
        mar = pd.Timestamp(f'{y}-03-31'); mar -= pd.Timedelta(days=(mar.dayofweek + 1) % 7)
        octo = pd.Timestamp(f'{y}-10-31'); octo -= pd.Timedelta(days=(octo.dayofweek + 1) % 7)
        out |= (t >= mar + pd.Timedelta(hours=2)) & (t < octo + pd.Timedelta(hours=3))
    return out.reshape(ts_ns.shape)

def shift(a, k):
    """a[:, t-k]，边缘用最近值填充。k>0 取过去。"""
    if k == 0: return a
    out = np.empty_like(a)
    if k > 0: out[:, k:] = a[:, :-k]; out[:, :k] = a[:, :1]
    else: out[:, :k] = a[:, -k:]; out[:, k:] = a[:, -1:]
    return out

def window_ls(cp, x, hod, ok):
    """每个窗口: cp ≈ b·x + 每小时截距（24 个），x 为校正辐照度。返回斜率 b（应为负，即 -装机系数）。"""
    W = cp.shape[0]; b = np.zeros(W, np.float32); r2 = np.zeros(W, np.float32)
    H = (hod // 4).astype(int)
    for i in range(W):
        m = ok[i]
        if m.sum() < 50: continue
        X = np.zeros((m.sum(), 25), np.float64); X[:, 0] = x[i, m] / 1000; X[np.arange(m.sum()), 1 + H[i, m]] = 1
        coef, *_ = np.linalg.lstsq(X, cp[i, m], rcond=None); b[i] = coef[0]
        res = cp[i, m] - X @ coef; r2[i] = 1 - res.var() / max(cp[i, m].var(), 1e-6)
    return b, r2

def build(D, irr_fix=True, v2=False):
    cp_raw, irr_raw, ts = D['cp'], D['irr'], D['ts']
    W, T = cp_raw.shape
    cp_ok = np.isfinite(cp_raw); irr_ok = np.isfinite(irr_raw)
    cp = np.where(cp_ok, cp_raw, np.nan)
    irr = np.where(irr_ok, irr_raw, 0).astype(np.float32)
    t = pd.to_datetime(ts.ravel())
    hod = ((t.hour * 4 + t.minute // 15).to_numpy()).reshape(W, T)
    doy = t.dayofyear.to_numpy().reshape(W, T)
    dst = eu_dst(ts)
    # 夏令时校正后的辐照度：夏令时期间取 1 小时前（4 步）的值；只用输入+时间戳
    irr_c = np.where(dst, shift(irr, 4), irr) if irr_fix else irr
    irr_c = shift(irr_c, -1)  # 瞬时值在区间起点，光伏是区间均值；数据检查显示非夏令时期最佳对齐 -1 步
    F = {}
    F['irr'] = irr; F['irr_c'] = irr_c
    for k in (-3, -2, -1, 1, 2, 3): F[f'irr_c_s{k}'] = shift(irr_c, k)
    F['hod'] = hod.astype(np.float32); F['doy'] = doy.astype(np.float32); F['dst'] = dst.astype(np.float32)
    F['cp'] = np.where(cp_ok, cp_raw, np.nan)
    F['cp_ok'] = cp_ok.astype(np.float32)
    cpf = pd.DataFrame(cp.T)
    for k in (1, 2, -1, -2): F[f'cp_s{k}'] = shift(np.nan_to_num(cp, nan=np.nan), k)
    F['cp_roll5'] = cpf.rolling(5, center=True, min_periods=1).median().to_numpy().T
    F['cp_roll13'] = cpf.rolling(13, center=True, min_periods=1).median().to_numpy().T
    F['vis'] = np.maximum(0, -np.nan_to_num(cp, nan=0))
    # 同一时刻（hod）7 天统计
    cp3 = cp.reshape(W, 7, 96); irr3 = irr_c.reshape(W, 7, 96)
    with np.errstate(all='ignore'):
        hod_med = np.nanmedian(cp3, axis=1); hod_min = np.nanmin(cp3, axis=1); hod_max = np.nanmax(cp3, axis=1)
        irr_hod_mean = irr3.mean(1); irr_hod_max = irr3.max(1)
    def tile(a): return np.tile(a, (1, 7))  # (W,96)->(W,672)，窗口起点即第一个点，按位置对齐
    # 注意窗口起点不一定是 00:00，按位置 i%96 对齐等价于同一钟点
    F['cp_hod_med'] = tile(hod_med); F['cp_hod_min'] = tile(hod_min); F['cp_hod_max'] = tile(hod_max)
    F['irr_hod_mean'] = tile(irr_hod_mean); F['irr_hod_max'] = tile(irr_hod_max)
    F['cp_minus_hodmed'] = F['cp'] - F['cp_hod_med']; F['irr_minus_hodmean'] = irr_c - F['irr_hod_mean']
    # 日级
    cpd = np.nanmean(cp3, axis=2); irrd = irr3.mean(2)
    F['day_cp_mean'] = np.repeat(cpd, 96, axis=1); F['day_irr_mean'] = np.repeat(irrd, 96, axis=1)
    # 窗口级：回归斜率、夜间负荷、分位数
    ok = cp_ok
    b, r2 = window_ls(np.nan_to_num(cp), irr_c, hod, ok)
    night = ok & (irr_c == 0) & (shift(irr_c, 4) == 0) & (shift(irr_c, -4) == 0)
    with np.errstate(all='ignore'):
        night_med = np.nanmedian(np.where(night, cp, np.nan), axis=1)
        q = np.nanquantile(cp, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95], axis=1)
        neg_frac = np.nanmean(np.where(ok, cp < 0, np.nan), axis=1)
        day = ok & (irr_c > 200)
        day_cp = np.nanmean(np.where(day, cp, np.nan), axis=1)
        day_irr = np.nanmean(np.where(day, irr_c, np.nan), axis=1)
        # 白天低于夜间负荷的程度 / 辐照度 → 粗装机估计
        k_vis = np.nanquantile(np.where(day, (night_med[:, None] - cp) / np.maximum(irr_c, 1) * 1000, np.nan), [0.5, 0.9], axis=1)
    win = {'w_slope': b, 'w_r2': r2, 'w_night_med': night_med, 'w_neg_frac': neg_frac, 'w_day_cp': day_cp, 'w_day_irr': day_irr,
           'w_kvis50': k_vis[0], 'w_kvis90': k_vis[1], 'w_miss': 1 - ok.mean(1)}
    for j, qq in enumerate([1, 5, 25, 50, 75, 95]): win[f'w_cp_q{qq}'] = q[j]
    for k, v in win.items(): F[k] = np.repeat(np.asarray(v, np.float32)[:, None], T, axis=1)
    # 物理估计
    F['est_pv'] = np.maximum(0, -b[:, None] * irr_c / 1000)
    F['est_pv_k90'] = np.nan_to_num(win['w_kvis90'])[:, None] * irr_c / 1000
    F['est_load'] = F['cp'] + F['est_pv']
    F['night_minus_cp'] = night_med[:, None] - F['cp']
    if v2:
        # 同钟点（小时）上 7 天的 cp~irr 斜率：反映朝向/遮挡导致的日内增益差异；向窗口斜率收缩
        H = (hod // 4).astype(int); slope_h = np.zeros((W, 24), np.float32)
        x = irr_c / 1000; y = np.nan_to_num(cp)
        for h in range(24):
            mh = ok & (H == h); nh = mh.sum(1)
            xm = np.where(mh, x, 0).sum(1) / np.maximum(nh, 1); ym = np.where(mh, y, 0).sum(1) / np.maximum(nh, 1)
            sxx = np.where(mh, (x - xm[:, None]) ** 2, 0).sum(1); sxy = np.where(mh, (x - xm[:, None]) * (y - ym[:, None]), 0).sum(1)
            lam = 0.5  # 收缩强度（以 (kW/m2)^2 计）
            slope_h[:, h] = (sxy + lam * b) / (sxx + lam)
        sh = np.take_along_axis(slope_h, H, axis=1)
        F['h_slope'] = sh; F['est_pv_h'] = np.maximum(0, -sh * x)
        F['cp_d1'] = F['cp'] - F['cp_s1']; F['cp_d_1'] = F['cp_s-1'] - F['cp']
        for k in (4, -4, 8, -8): F[f'cp_s{k}'] = shift(cp, k)
        F['cp_rmin9'] = cpf.rolling(9, center=True, min_periods=1).min().to_numpy().T
        F['cp_rmin25'] = cpf.rolling(25, center=True, min_periods=1).min().to_numpy().T
        F['cp_rmax9'] = cpf.rolling(9, center=True, min_periods=1).max().to_numpy().T
        F['irr_d1'] = irr_c - shift(irr_c, 1)
        F['cp_minus_rmin25'] = F['cp'] - F['cp_rmin25']
    names = list(F)
    X = np.stack([np.asarray(F[n], np.float32).ravel() for n in names], axis=1)
    return X, names
