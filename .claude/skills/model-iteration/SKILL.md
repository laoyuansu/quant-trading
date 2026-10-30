---
name: model-iteration
description: 推进全市场排序模型的迭代研究。当用户说「继续迭代」「继续研究」「跑一轮」「下一步试什么」「模型还有什么问题」「自动推进」时使用。维护一个跨会话的假设账本，零预算地证伪候选方向，只在结论稳定后才动用实验预算。
---

# 模型迭代循环

## 这个 skill 解决什么

这个项目有一个已确诊的缺陷：**全市场排序模型在排名顶端把方向弄反了**
（top10% 内分数与未来收益相关 −0.06，t=−5.1）。围绕它的候选解释已经否证了 10 条，
每次重新推导都是浪费。这个 skill 让每一轮都从账本继续，而不是从零开始。

## 先读什么（按顺序，不要跳）

1. `outputs/market/research_loop/LEADERBOARD.md` —— 已经试过哪些变体、各自结果
2. `outputs/market/research_loop/ledger.jsonl` —— 每行的完整参数和逐折树数
3. `outputs/market/portfolio_backtest/REPORT_SKIP_TOP.md` —— 十一个结论 + 排除过的解释清单
4. `outputs/market/research_loop/FINDINGS.md` —— 若存在，这是最近的归纳

**不要重复账本里已经有的变体。** 想试之前先搜 `ledger.jsonl` 里的 variant 名。

## 硬约束（违反就是错的）

- **五个指纹模块不得修改**：`model.py`、`features.py`、`execution.py`、
  `research.py`、`conditions.py`，以及 `config.toml`。所有改动只能在新脚本里做。
- **实验预算只剩 3 组**（`EXPERIMENT_LIMIT=24`，已用 21）。零预算路径优先，
  动用预算必须先向用户报告理由和预期代价。
- 不连接券商、不执行真实资金订单。
- 临时文件进 `_tmp\`，不散落。

## 零预算迭代怎么做

```bash
PYTHONPATH=src .venv/Scripts/python.exe scripts/market_research_loop.py --horizon 5
```

脚本会跳过账本里已有的变体，只拟合新的，跑完重写 `LEADERBOARD.md`。
加变体就改 `scripts/market_research_loop.py` 里的 `VARIANTS` 字典，可选三样：
`params`（LightGBM 超参）、`monotone`（单调约束）、`weight`（样本权重函数）。

新增变体时必须写明 `description`，否则账本无法自解释。

## 判断标准（重要）

**看 `top10_corr`，不看 `rank_ic`。** 全局 rank_ic 正是当初掩盖反转的那个指标。
辅助看 `top50_excess`（组合实际能拿到的超额）和 `deciles`（十档形状）。

判成功的最低条件：
1. `top10_corr` 转正或趋近 0，且 t 值不显著为负
2. `top50_excess` 转正
3. 十档形状单调（D1 最好，而不是 D2/D3 最好）
4. 五折里至少 4 折同向 —— 逐折结果在 `ledger.jsonl` 的 `trees_per_fold` 旁边，
   若需要看单折指标，用 `predictions/<variant>.parquet` 重算，不要重训

## 已知的坑（不要再踩）

| 坑 | 教训 |
|---|---|
| 只拟合最后一折做扫描 | 那折只有 10 个交易日，值是全年的 5.6 倍。必须 5 折拼接 |
| `lightgbm.sklearn` 自定义 eval 签名 | 是 `(labels, preds)`，不是 `(preds, dataset)`。IC 恒为 1.0 就是这个 bug |
| **传了自定义 metric 就以为早停用它** | **`early_stopping(first_metric_only=True)` 锁的是第一个指标，而内置指标排在你传的之前。想用自定义指标早停，就不要同时传内置指标名**。我曾因此误判「IC 早停无效」 |
| 单调约束给没生效的信号 | `monotone_constraints` 遇到方向冲突时会一棵树都建不出来（`trees=0`），两个方向得到同一个常数预测。跑完必须看 `trees_per_fold`，出现 0 就是实验无效 |
| 把早停选出的树数当模型能力 | IC/L2 曲线上千轮都在 ±0.007 内振荡，早停是在噪声里挑点。要判断信号强弱，扫固定树数，不要信单个早停结果 |
| 把 `horizons` 改成 `[5]` | 它是特征缓存 key 的一部分，会触发 5222 只股票全量重算特征 |
| 相关系数不写口径 | 报告用 Pearson，但组合实际的秩口径是 Spearman，mid/bot 差 3–4 倍 |
| 认为容量是根因 | 已否证：叶子加到 16 倍，反转只减半，仍在 −0.033 |

## 每一轮结束做什么

1. 把本轮结论写进 `outputs/market/research_loop/FINDINGS.md`（追加，不覆盖）
2. 若某条解释被否证，同时更新 `REPORT_SKIP_TOP.md` 的「排除过的解释清单」
3. 复盘：这一轮有没有改动到指纹模块之外不该动的东西
4. 只在结论稳定（复现 2 次以上）后，才考虑动实验预算
