"""检查任务卡是否完整。用法: python check_card.py exp/task.json

不通过以退出码 1 结束。字段含义见 templates/task.json。
"""
import json, sys

c = json.load(open(sys.argv[1]))
err = []


def need(path, ok=lambda v: v not in (None, "", [], {})):
    v = c
    for k in path.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    if not ok(v):
        err.append(f"缺少或无效: {path}")
    return v


for p in ("goal", "entity", "target", "output", "inputs_online", "metric.name", "metric.formula",
          "metric.direction", "metric.target_value", "split.type", "split.group_by", "split.variance",
          "depth", "budget_hours", "deliverables", "audience"):
    need(p)
need("metric.direction", lambda v: v in ("lower", "higher"))
need("depth", lambda v: v in ("preliminary", "full"))
need("budget_hours", lambda v: isinstance(v, (int, float)) and v > 0)
if c.get("depth") == "full" and not c.get("split", {}).get("final_test", False):
    err.append("depth=full 时必须留最终测试集 (split.final_test=true)")
if c.get("confirmed_by_user") is not True:
    err.append("任务卡还没有经用户确认 (confirmed_by_user 必须为 true)")

if err:
    print("任务卡检查 不通过:"); [print("  - " + e) for e in err]
    print("  metric.target_value 是上线门槛，必须由用户给出；用户确实没有时，写明原因，例如\"无：用户确认只和参考方案做相对比较\"")
    sys.exit(1)
print(f"任务卡检查 通过: 主指标 {c['metric']['name']}（{'越小越好' if c['metric']['direction'] == 'lower' else '越大越好'}），"
      f"目标 {c['metric']['target_value']}，深度 {c['depth']}，预算 {c['budget_hours']} 小时")
