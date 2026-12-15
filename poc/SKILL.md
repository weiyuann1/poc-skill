---
name: poc
description: 定制化算法项目 POC 的规范流程：任务卡、数据检查、评测协议、基线与上限、优化、最终测试、报告、交付、复盘，每个阶段都有脚本闸门。适用于预测、分类回归、排序推荐、检测、信号分解等有标签、可离线评测的项目。只在用户明确指定使用 poc 时使用。
disable-model-invocation: true
---

# 定制化算法项目 POC

目标：中途不需要人指示，最后交付一份可信的最优结果。

分工：
- **方法交给你**：选模型、做特征、调参、搜索最新方法、写代码，本 skill 不做规定。
- **验证交给脚本**：每个阶段的闸门脚本通过后才能进入下一阶段。脚本报错时，修正问题后重跑，不能跳过，也不能修改脚本。
- **决定交给人**：人只参与两次：确认任务卡；看最终报告并决定是否继续。

## 约定
- 下文 `$S` 指本 skill 目录。所有产物放在项目的 `exp/` 目录下。
- 每次实验写一个 `exp/runs/<id>/result.json`：

```json
{"method": "方法名", "fold": 0, "metrics": {"主指标": 0.22}, "uses_ground_truth": false, "entities": ["可选：这次实验用到的实体"]}
```

- `fold`：折号。固定划分时写种子号或自助抽样编号。
- `uses_ground_truth`：只要用到真实标签（oracle、由标签算出的特征），就必须写 `true`。这类结果只能称为"上限"，不能称为"实测"。
- 最终测试结果带 `"final_test": true`，不写 fold。
- `exp/progress.md` 记录任务卡摘要、计划（待回答的问题 → 对应实验 → 预计时间）、已完成的步骤、后台任务（命令、PID、日志）、下一步。每完成一步更新一次；会话中断后先读它再继续。
- **最终测试集的标签，在第 5 阶段之前不能读取**，数据检查的统计也不行。
- 每完成一个阶段，用两三句话告诉用户结论和下一步。用户问到时，先讲方法（任务、输入、输出、模型、验证），再给结果。

## 阶段与闸门

### 0. 任务卡
- 读完所有资料，按 `$S/templates/task.json` 起草 `exp/task.json`。
- 资料里没有的，用 AskUserQuestion 一次问清，重点是：
  - 验收指标的公式和**目标值**（上线门槛）；
  - 上线时能拿到哪些输入；
  - 评测协议，以及如何估计波动；
  - 深度和预算；
  - 结论倾向。
- 用户确实没有目标值时，在 `target_value` 里写明原因。报告的结论会因此只能做相对比较，要在报告里说明。
- 客户已经给出的定义（指标、划分、输入范围）一律沿用，不要改。
- 用户确认后，把 `confirmed_by_user` 设为 `true`。
- 读 `$S/domains/` 里对应问题类型的说明。
- **闸门**：`python $S/scripts/check_card.py exp/task.json`

### 1. 数据检查
只看训练集和验证集的标签。检查：
- 统计量和客户资料是否对得上；
- 缺失、异常值、重复样本；
- 多个数据源之间是否对齐：时间（时区、夏令时、采样周期）、ID、单位；
- 近似重复或同源的实体；
- 常识检查：目标量是否出现在按业务或物理常识不可能出现的条件下，是否超出合理范围；
- 标签的含义和采集方式，是否和上线场景一致。

每个问题都写明处理方式，记进 progress.md。

判断"客户的数据或处理有错"时：
- 把涉及的**每一路数据源单独核对**，追到原始数据，写清证据和你没有核对到的部分；
- 主结果仍按客户的默认设置；如有必要，另做敏感性对比，只作补充。

需要客户回答的问题，按 `$S/templates/customer_questions.md` 写成 `exp/customer_questions.md`。其中标为"待人工审核"的，人审过才能发出。

- **闸门**：问题清单里每一项都有处理方式。

### 2. 评测协议
- 客户已经给定划分时，沿用客户的划分：
  - `split.json` 只写 1 折：`folds: [{"train": 训练实体, "val": 验证实体, "test": []}]`；
  - `final_test` 写客户的测试实体；
  - 相似实体跨集合，只记录为风险，不改划分。
- 否则按 domains 说明划分。同源或近似重复的实体归为同一组。
- `depth=full` 时，先留出最终测试集，再在剩下的数据上划分。
- 波动的估计方式写进任务卡 `split.variance`：多折、多种子或自助抽样。每个方法至少 3 个。
- 写进 `exp/split.json`。
- **闸门**：`python $S/scripts/check_split.py exp/split.json`

### 3. 基线、上限、负对照
- 至少做常数基线、一个简单方法、一个常规模型。有已有方案的，复现它，并说明和原报告差多少。
- 做上限分析（见 domains 说明），结果标 `uses_ground_truth: true`。
- 负对照：用常规模型跑一次"打乱标签"。打乱方式要让标签和所有输入都无关，见 domains 说明。
- **闸门**：`python $S/scripts/leak_check.py exp/runs --metric <主指标> --shuffled <打乱标签方法名> --trivial <常数基线方法名> [--higher-better]`

### 4. 优化
- 先读 `$S/knowledge/` 里同类问题记录的有效做法，作为优先尝试的候选。它们只是候选，必须在本项目里重新验证。也可以搜索最新方法。
- 每次只改一项，每项都跑满所有折（或所有种子）。没效果的尝试也要记录。
- 需要回答"增加数据能提升多少"时（可行性评估类项目必做），做学习曲线：分别用约 1/8、1/4、1/2 和全部训练实体，再外推到客户能提供的数据量。
- 每轮优化后运行：`python $S/scripts/make_table.py exp/runs --metric <主指标> [--higher-better] --out exp/results.md`。它会同时写出 `exp/selection.json`。
- **停止条件**，满足任意一条就停：
  - 最优方法和次优"打平"；
  - 最优方法已贴近上限，这时转为列出需要补充的数据；
  - 达到目标值；
  - 达到预算。
- **闸门**：results.md 里没有"折数不齐"的警告。

### 5. 最终测试（`depth=full` 时必做）
- 用 selection.json 里选定的方法，在最终测试集上只跑一次。结果带 `final_test: true`。
- **闸门**：`python $S/scripts/check_final.py exp`

### 6. 报告
- 按 `$S/templates/report_customer.md` 写 `exp/report.md`，按 `$S/templates/report_internal.md` 写 `exp/report_internal.md`。
- 结果数字只能从 results.md 复制。
- 有目标值时，结论要写离目标还差多少。
- 措辞：
  - 上限要写明前提条件；
  - 推断出来、没有验证的写"未验证"；
  - 外推要说明不确定性。
- 结论按任务卡的 framing 组织，但数字和事实不能改。
- **闸门**：`python $S/scripts/check_report.py exp/report.md exp/results.md exp/runs`

### 7. 交付
- 只保留最优方法的代码，加依赖清单，再按 `$S/templates/delivery/SKILL.md` 写复现说明。
- 用交付代码从头重跑全部折，结果写到 `exp/verify_runs/`。
- **闸门**：`python $S/scripts/check_repro.py --ref exp/runs --new exp/verify_runs --method <最优方法> --metric <主指标>`

### 8. 复盘
- 按 `$S/knowledge/README.md` 的格式，起草本项目的经验条目，写到 `exp/knowledge_entry.md`。由人审核后，再并入 `$S/knowledge/`。
- 在 report_internal.md 里写明：哪里卡住了、闸门拦下了什么、本 skill 下次该补什么规则。

完成后，向用户汇报：
- 报告和交付包的位置；
- 每个闸门的通过情况；
- 需要人审核的内容：待审的客户问题、经验条目；
- 需要用户做的判断。
