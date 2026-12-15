"""检查最终测试集是否只用了一次，且只用于事先选定的最优方法。

用法: python check_final.py exp

要求:
- exp/split.json 有 "final_test": [...]，且与各折的实体不重叠（check_split.py 也会检查）;
- exp/selection.json 由 make_table.py 生成，记录选定的最优方法;
- 最终测试结果写成 exp/runs/<id>/result.json，带 "final_test": true，不带 fold;
- 实验结果可以带 "entities": [...]，记录这次实验用到的全部实体，用于检查是否碰过最终测试集。
"""
import glob, json, os, sys

exp = sys.argv[1]
split = json.load(open(os.path.join(exp, "split.json")))
final = set(map(str, split.get("final_test", [])))
err = []
if not final:
    sys.exit("错误: split.json 中没有 final_test")
fold_entities = {str(e) for f in split["folds"] for n in ("train", "val", "test") for e in f.get(n, [])}
if final & fold_entities:
    err.append(f"{len(final & fold_entities)} 个最终测试实体出现在交叉验证的折里")

sel_path = os.path.join(exp, "selection.json")
if not os.path.exists(sel_path):
    sys.exit("错误: 没有 selection.json，先运行 make_table.py 选定最优方法")
sel = json.load(open(sel_path))

finals = []
for f in glob.glob(os.path.join(exp, "runs", "*", "result.json")):
    r = json.load(open(f))
    if r.get("final_test"):
        finals.append((f, r))
    elif final & set(map(str, r.get("entities", []))):
        err.append(f"非最终测试的实验用到了最终测试实体: {f}")
if len(finals) != 1:
    err.append(f"最终测试结果应恰好 1 个，实际 {len(finals)} 个: {[f for f, _ in finals]}")
else:
    f, r = finals[0]
    if r["method"] != sel["best_method"]:
        err.append(f"最终测试的方法「{r['method']}」不是事先选定的「{sel['best_method']}」")
    if os.path.getmtime(f) < os.path.getmtime(sel_path):
        err.append("最终测试结果早于 selection.json，说明是先看了最终测试才选方法")

if err:
    print("最终测试检查 不通过:"); [print("  - " + e) for e in err]; sys.exit(1)
r = finals[0][1]
print(f"最终测试检查 通过: 方法「{r['method']}」，{sel['metric']} = {r['metrics'][sel['metric']]:.4f}"
      f"（交叉验证 {sel['cv_mean']:.4f}）")
