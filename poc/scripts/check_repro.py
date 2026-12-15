"""检查交付代码从头重跑的结果是否和原实验一致。

用法: python check_repro.py --ref exp/runs --new exp/verify_runs --method 方法A --metric <主指标> [--tol 0.01]

ref 和 new 下的 result.json 格式与 make_table.py 相同。逐折对比主指标，
每折的相对差 |重跑 − 原| ÷ |原| 都不超过 tol 才算通过（与指标单位无关），否则以退出码 1 结束。
生成式或有随机性的方法做不到逐位一致时，按任务卡说明放宽 tol。
"""
import argparse, glob, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--new", required=True)
ap.add_argument("--method", required=True)
ap.add_argument("--metric", required=True)
ap.add_argument("--tol", type=float, default=0.01, help="每折允许的最大相对差，默认 0.01（1%%）")
a = ap.parse_args()


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*", "result.json")):
        r = json.load(open(f))
        if r["method"] == a.method and not r.get("final_test"):
            out[r["fold"]] = r["metrics"][a.metric]
    return out


ref, new = load(a.ref), load(a.new)
if not ref or not new:
    sys.exit(f"错误: 找不到方法「{a.method}」的结果 (ref {len(ref)} 折, new {len(new)} 折)")
if set(ref) != set(new):
    print(f"复现检查 不通过: 折不一致，ref {sorted(ref)}，new {sorted(new)}"); sys.exit(1)
bad = []
for f in sorted(ref):
    d = new[f] - ref[f]
    print(f"第 {f} 折: 原 {ref[f]:.4f}  重跑 {new[f]:.4f}  差 {d:+.4f}")
    if abs(d) > a.tol * max(abs(ref[f]), 1e-12):
        bad.append(f)
mr, mn = sum(ref.values()) / len(ref), sum(new.values()) / len(new)
print(f"均值: 原 {mr:.4f}  重跑 {mn:.4f}  差 {mn - mr:+.4f}")
if bad:
    print(f"复现检查 不通过: 第 {bad} 折相对差超过 {a.tol:.1%}"); sys.exit(1)
print(f"复现检查 通过: 所有折相对差 ≤ {a.tol:.1%}")
