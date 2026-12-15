"""负对照检查：用与输入无关的标签训练（"打乱标签"），得分不应明显好于常数基线，否则说明有泄漏或评估有误。

用法: python leak_check.py exp/runs --metric <主指标> --shuffled <打乱标签方法名> --trivial <常数基线方法名> [--higher-better] [--tol 0.02]

两种方法的 result.json 和其他实验一样写在 exp/runs/ 下，至少各有 1 折。
打乱方式要让标签和所有输入都无关，具体做法见 domains/ 对应问题类型的说明。
tol 是相对容差：打乱标签比常数基线好的幅度 ÷ |常数基线得分|，默认 2%，与指标单位无关。
"""
import argparse, glob, json, os, statistics as st, sys

ap = argparse.ArgumentParser()
ap.add_argument("runs")
ap.add_argument("--metric", required=True)
ap.add_argument("--shuffled", required=True, help="打乱标签实验的方法名")
ap.add_argument("--trivial", required=True, help="常数/随机基线的方法名")
ap.add_argument("--higher-better", action="store_true")
ap.add_argument("--tol", type=float, default=0.02, help="允许好于常数基线的相对幅度，默认 0.02")
a = ap.parse_args()

v = {a.shuffled: [], a.trivial: []}
for f in glob.glob(os.path.join(a.runs, "*", "result.json")):
    r = json.load(open(f))
    if r["method"] in v and not r.get("final_test"):
        v[r["method"]].append(r["metrics"][a.metric])
for k, x in v.items():
    if not x:
        sys.exit(f"错误: 没有找到方法「{k}」的结果")
s, t = st.mean(v[a.shuffled]), st.mean(v[a.trivial])
better = (s - t) if a.higher_better else (t - s)  # 打乱标签比常数基线好多少
rel = better / max(abs(t), 1e-12)
print(f"打乱标签 {s:.4f}（{len(v[a.shuffled])} 折）  常数基线 {t:.4f}（{len(v[a.trivial])} 折）  打乱标签好 {better:+.4f}（{rel:+.2%}）")
if rel > a.tol:
    print(f"泄漏检查 不通过: 打乱标签后仍比常数基线好 {rel:.2%} > {a.tol:.0%}，检查特征是否含标签信息、划分或评估代码是否有误")
    sys.exit(1)
print("泄漏检查 通过")
