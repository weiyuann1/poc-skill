"""检查报告里的结果数字是否都能在结果表中找到，以及"上限"类方法是否都被标注。

用法: python check_report.py exp/report.md exp/results.md [exp/runs]

检查范围: 报告中标题含"结果"的章节里的所有表格。表格里每个带小数点或 % 的数字，
都必须和 results.md 里某个方法的均值或最终测试结果一致。允许百分数和"1 − 值"两种写法，
容差为显示精度的一半。被标为上限的方法出现在报告的任何一行时，同一行必须带"上限"二字。
"""
import glob, json, os, re, sys

report, results = open(sys.argv[1]).read(), open(sys.argv[2]).read()
# 只认结果表里的均值（± 前面的数），不认单折数值，避免碰巧对上
vals = [float(x) for x in re.findall(r"(-?\d+\.\d+) ±", results)]
if len(sys.argv) > 3:  # 最终测试结果
    for f in glob.glob(os.path.join(sys.argv[3], "*", "result.json")):
        r = json.load(open(f))
        if r.get("final_test"):
            vals += [float(x) for x in r["metrics"].values() if isinstance(x, (int, float))]
cands = set()
for v in vals:
    cands |= {v, 1 - v}

err, in_results, checked = [], False, 0
for n, line in enumerate(report.splitlines(), 1):
    if line.startswith("#"):
        in_results = "结果" in line
        continue
    if not (in_results and line.strip().startswith("|")):
        continue
    for m in re.finditer(r"(-?\d+(?:\.(\d+))?)\s*(%?)", line):
        num, dec, pct = m.group(1), m.group(2), m.group(3)
        if not dec and not pct:
            continue  # 整数（折数、数量）不检查
        x = float(num) / (100 if pct else 1)
        tol = 0.5 * 10 ** -(len(dec) if dec else 0) / (100 if pct else 1) + 1e-9
        checked += 1
        if not any(abs(x - c) <= tol for c in cands):
            err.append(f"第 {n} 行: {m.group(0).strip()} 在结果表中找不到")

upper = re.findall(r"\|\s*([^|]+?)（上限，用到真实标签", results)
for n, line in enumerate(report.splitlines(), 1):
    for u in upper:
        if u in line and "上限" not in line:
            err.append(f"第 {n} 行: 方法「{u}」用到了真实标签，但没有标注为上限")

if err:
    print(f"报告检查 不通过（检查了 {checked} 个数字）:"); [print("  - " + e) for e in err]; sys.exit(1)
print(f"报告检查 通过: 结果章节中 {checked} 个数字都能在结果表中找到，上限方法均已标注")
