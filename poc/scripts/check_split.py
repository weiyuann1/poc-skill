"""检查数据划分有没有泄漏。

用法: python check_split.py exp/split.json

split.json 格式:
{
  "folds": [{"train": [...], "val": [...], "test": [...]}, ...],
  "groups": {"实体ID": "组ID", ...},     # 可选：同组实体（如同一户）必须在同一集合
  "final_test": [...]                    # 可选：最终测试实体，不能出现在任何一折
}
检查项: 同一折内 train/val/test 不重叠; 同组实体不跨集合; 每个实体恰好在一折里当过测试。
有任何问题则以退出码 1 结束。
"""
import json, sys
from collections import Counter

spec = json.load(open(sys.argv[1]))
folds, groups = spec["folds"], spec.get("groups", {})
errors = []

for k, f in enumerate(folds):
    sets = {name: set(map(str, f.get(name, []))) for name in ("train", "val", "test")}
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        both = sets[a] & sets[b]
        if both:
            errors.append(f"第 {k} 折: {len(both)} 个实体同时在 {a} 和 {b}，例如 {sorted(both)[:3]}")
    where = {}
    for name, s in sets.items():
        for e in s:
            if e in groups:
                where.setdefault(groups[e], set()).add(name)
    split_groups = [g for g, names in where.items() if len(names) > 1]
    if split_groups:
        errors.append(f"第 {k} 折: {len(split_groups)} 个组被拆到不同集合，例如 {split_groups[:3]}")

test_count = Counter(e for f in folds for e in map(str, f["test"]))
all_entities = {e for f in folds for name in ("train", "val", "test") for e in map(str, f.get(name, []))}
missing = all_entities - set(test_count)
repeated = [e for e, c in test_count.items() if c > 1]
if len(folds) > 1 and missing:
    errors.append(f"{len(missing)} 个实体从未当过测试，例如 {sorted(missing)[:3]}")
if repeated:
    errors.append(f"{len(repeated)} 个实体在多折里当过测试，例如 {repeated[:3]}")

final = set(map(str, spec.get("final_test", [])))
if final & all_entities:
    errors.append(f"{len(final & all_entities)} 个最终测试实体出现在交叉验证的折里，例如 {sorted(final & all_entities)[:3]}")
for g in {groups[e] for e in final if e in groups}:
    if any(groups.get(e) == g for e in all_entities):
        errors.append(f"组 {g} 同时出现在最终测试集和交叉验证的折里")

for k, f in enumerate(folds):
    print(f"第 {k} 折: train {len(f['train'])}  val {len(f.get('val', []))}  test {len(f['test'])}")
if errors:
    print("划分检查 不通过:"); [print("  - " + e) for e in errors]; sys.exit(1)
print(f"划分检查 通过: {len(folds)} 折, {len(all_entities)} 个实体" + (f", 最终测试 {len(final)} 个" if final else "") + ", 无泄漏")
