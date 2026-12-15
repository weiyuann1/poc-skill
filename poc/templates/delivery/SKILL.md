---
name: <short-name>
description: Reproduce <task> on <dataset>. Input: <inputs>. Output: <outputs>. Evaluated with <protocol>. Use when asked to reproduce, retrain or evaluate this model.
---

# <Task> (reproduction)

## Files
| file | purpose |
|---|---|
| `<script>` | <data preparation / training / inference / evaluation> |
| `requirements.txt` | pinned dependencies |

## Steps
```bash
pip install -r requirements.txt
<one command per step, in order, with every argument spelled out>
```

Hardware and time: <e.g. 32 CPU cores, about N minutes per seed>.

## Expected results
| metric | value (mean ± std over <folds / seeds>) |
|---|---|
| <main metric> | <value> |

Per-fold or per-seed values: <...>. Expect about ±<tol> variation on other hardware.

## Notes
- Metric definitions and the evaluation script used:
- Data excluded and why:
- Options that use ground truth (upper bound only, not deployable):
