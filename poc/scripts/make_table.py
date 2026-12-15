"""从各次实验的结果文件生成结果表，并判定最优方法。报告里的数字只能从这里复制。

用法: python make_table.py exp/runs --metric <主指标> [--higher-better] [--out exp/results.md]

每次实验写一个 exp/runs/<run_id>/result.json:
{
  "method": "方法A",               # 方法名，同一方法的各折用同一名字
  "fold": 0,                       # 折号；固定划分时为种子号或自助抽样编号
  "metrics": {"<主指标>": 0.22, ...},
  "uses_ground_truth": false       # 用到了真实标签（oracle、由标签算出的特征）就必须写 true
}
同时在 runs 的上一级目录写 selection.json（选定的最优方法），供 check_final.py 使用。
判定规则: 只在可上线方法（uses_ground_truth=false）中选最优；最优方法与次优方法逐折配对比较，
平均优势大于逐折差值的标准差，才算"显著更优"，否则视为打平。
"""
import argparse, glob, json, os, statistics as st, sys

ap = argparse.ArgumentParser()
ap.add_argument("runs")
ap.add_argument("--metric", required=True, help="主指标（验收指标）")
ap.add_argument("--higher-better", action="store_true")
ap.add_argument("--out", default=None)
a = ap.parse_args()

R, has_final = {}, False
for f in glob.glob(os.path.join(a.runs, "*", "result.json")):
    r = json.load(open(f))
    if r.get("final_test"):
        has_final = True
        continue  # 最终测试结果不参与选择
    m = R.setdefault(r["method"], {"gt": False, "folds": {}})
    m["gt"] |= bool(r.get("uses_ground_truth", False))
    if r["fold"] in m["folds"]:
        sys.exit(f"错误: 方法「{r['method']}」第 {r['fold']} 折有重复结果 ({f})")
    m["folds"][r["fold"]] = r["metrics"]
if not R:
    sys.exit("错误: 没有找到 result.json")

metrics = sorted({k for m in R.values() for fm in m["folds"].values() for k in fm})
if a.metric not in metrics:
    sys.exit(f"错误: 主指标 {a.metric} 不在结果里，已有指标: {metrics}")
sign = -1 if a.higher_better else 1  # 统一成"越小越好"
warn = []
all_folds = set().union(*(m["folds"].keys() for m in R.values()))
for name, m in R.items():
    if set(m["folds"]) != all_folds:
        warn.append(f"折数不齐：方法「{name}」只有第 {sorted(m['folds'])} 折，与其他方法不一致，比较可能不公平")


def mean_std(name, k):
    v = [fm[k] for fm in R[name]["folds"].values() if k in fm]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)


order = sorted(R, key=lambda n: sign * mean_std(n, a.metric)[0])
lines = [f"主指标: {a.metric}（{'越大越好' if a.higher_better else '越小越好'}），数值为各折均值 ± 标准差", "",
         "| 方法 | 折数 | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
for n in order:
    cells = []
    for k in metrics:
        mu, sd, _ = mean_std(n, k)
        cells.append("—" if mu is None else f"{mu:.4f} ± {sd:.4f}")
    label = n + ("（上限，用到真实标签，不可上线）" if R[n]["gt"] else "")
    lines.append(f"| {label} | {len(R[n]['folds'])} | " + " | ".join(cells) + " |")

deploy = [n for n in order if not R[n]["gt"]]
lines.append("")
if not deploy:
    lines.append("判定: 没有可上线的方法")
elif len(deploy) == 1:
    lines.append(f"判定: 只有一个可上线方法「{deploy[0]}」，无法比较")
else:
    best, second = deploy[0], deploy[1]
    common = sorted(set(R[best]["folds"]) & set(R[second]["folds"]))
    diffs = [sign * (R[second]["folds"][f][a.metric] - R[best]["folds"][f][a.metric]) for f in common]
    gain = st.mean(diffs); sd = st.stdev(diffs) if len(diffs) > 1 else float("inf")
    wins = sum(d > 0 for d in diffs)
    verdict = "显著更优" if gain > sd else "与次优打平（优势小于波动）"
    lines.append(f"判定: 最优可上线方法「{best}」，比次优「{second}」平均好 {gain:.4f}，"
                 f"逐折差值标准差 {sd:.4f}，{wins}/{len(diffs)} 折更好 → {verdict}")
    sel_path = os.path.join(os.path.dirname(os.path.abspath(a.runs)), "selection.json")
    if has_final and os.path.exists(sel_path):
        lines.append("已有最终测试结果，selection.json 保持不变（选择在最终测试前已冻结）")
    else:
        json.dump({"best_method": best, "metric": a.metric, "cv_mean": mean_std(best, a.metric)[0],
                   "runner_up": second, "significant": gain > sd},
                  open(sel_path, "w"), ensure_ascii=False, indent=1)
    oracle = [n for n in order if R[n]["gt"]]
    if oracle:
        ub = mean_std(oracle[0], a.metric)[0]; bm = mean_std(best, a.metric)[0]
        lines.append(f"距上限「{oracle[0]}」还差 {sign * (bm - ub):.4f}（为负表示已超过该上限）")
for w in warn:
    lines.append("警告: " + w)

text = "\n".join(lines)
print(text)
if a.out:
    open(a.out, "w").write(text + "\n")
