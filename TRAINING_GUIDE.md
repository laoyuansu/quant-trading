# 量化模型训练、验证与日常使用步骤

本手册对应当前实现。完整使用入口见 [README.md](/D:/Codex/量化炒股/README.md)，源码位于 [features.py](/D:/Codex/量化炒股/src/quant_stock/features.py)、[model.py](/D:/Codex/量化炒股/src/quant_stock/model.py)、[execution.py](/D:/Codex/量化炒股/src/quant_stock/execution.py) 和 [research.py](/D:/Codex/量化炒股/src/quant_stock/research.py)。此前的 [公开参数研究路线](/D:/Codex/量化炒股/RESEARCH_ROADMAP.md) 保留为设计背景，其中“拟实现”不代表当前已经运行成功的实验证据。

训练的目标是学习股票的相对强弱，随后通过模拟组合检查它能否转化为扣费后的表现。代码和历史结果可以检验；未来最低点、确定收益和每次都能成交无法由日线模型预先确定。

## 第一步：固定项目环境

所有命令在项目目录运行，使用项目内 `.venv`：

```powershell
Set-Location 'D:\Codex\量化炒股'
New-Item -ItemType Directory -Force .tmp | Out-Null
$env:TEMP = (Join-Path $PWD '.tmp')
$env:TMP = $env:TEMP
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip show lightgbm pandas scikit-learn streamlit
```

当前环境已经建立时，不必重复安装依赖。环境重建步骤见 README。依赖、缓存和数据优先留在 D 盘项目内；只有明确技术限制导致项目内安装不可行时，才按既定规则说明具体 C 盘路径并先取得同意。

## 第二步：确定研究股票池与日期

打开 [config.toml](/D:/Codex/量化炒股/config.toml)，确认默认设置：

```toml
start_date = "20150101"
end_date = "today"
provider = "baostock"
adjust = "qfq"
cost_bps = 10.0

[research]
universe = "historical_cohort"
evaluation_start = "20210101"
train_sessions = 756
valid_sessions = 252
top_k = 10
max_weight = 0.1
slippage_bps = 5.0
initial_cash = 1000000.0
```

这里的 `historical_cohort` 使用 `data/universe.json` 记录的历史固定队列，优先于顶层 `symbols`。先根据历史选择时点建立队列，而不是拿今天仍上市的股票反推过去。

需要单独研究 `symbols` 时，在已有 `[research]` 表中把 `universe` 改为 `"configured"`，不要重复添加同名 TOML 表。配置股票池缺乏完整历史选择依据时，会在质量报告中标明，不能据此声称无幸存者偏差。

固定 2015 年历史沪深 300 队列与动态指数不同：后来的新成分不会自动进入，退出或退市证券也不能因为后续数据难取就悄悄删除。结果仅适用于清单和数据实际覆盖的队列。

## 第三步：准备行情、交易状态和日历

首次创建一个默认 60 只股票的历史固定队列：

```powershell
.\.venv\Scripts\python.exe -m quant_stock fetch-cohort --as-of 2015-01-05 --limit 60
```

该命令同时采集历史选择依据、队列行情与交易日历。`--limit` 是研究范围，不是“收益越好”的参数。数据接口失败、退市后行情缺口、历史成分来源局限需要保留到清单。

以后更新已有股票池：

```powershell
.\.venv\Scripts\python.exe -m quant_stock fetch
```

只下载指定证券可以用：

```powershell
.\.venv\Scripts\python.exe -m quant_stock fetch --symbols 600000,000001 --start-date 20150101 --end-date today
```

单独下载并不等于改变研究股票池；研究仍按所选 `universe` 和起止日期过滤。查看 [数据目录](/D:/Codex/量化炒股/data) 中的行情、历史队列、交易日历及版本化清单。用于特征的复权价和用于实际模拟报价的 `raw_*` 字段必须分开；复权收盘价不能直接显示成可下单报价。

运行质量检查：

```powershell
.\.venv\Scripts\python.exe -m quant_stock doctor
```

重点查看：实际报价和交易状态是否完整、股票池是否足够、数据是否落后已完成交易日、下一执行日是否有日历依据、下载失败证券是否被记录。`doctor` 写入 `outputs/research/quality.json`。即使命令正常退出，仍应读取 `status` 与 `issues`，不能只看退出码。

## 第四步：理解每条训练样本

每个样本对应“某只股票、某个信号日”。当前构造 15 个历史特征：

| 特征组 | 具体内容 |
| --- | --- |
| 多周期收益 | 1、5、10、20、60 个交易日收益，共 5 个 |
| 波动 | 20 日收益波动率、20 日下行波动率 |
| 成交量 | 相对 20 日均量、5 日量变化 |
| 均线偏离 | 相对 20 日和 60 日均线的偏离 |
| 日线形态 | 振幅、收盘位置、日内收益 |
| 动量反转 | 20 日收益减去 5 日收益 |

窗口按共同交易日历对齐。缺失一个交易日不能偷偷变成向前多取一条可用行情；无未来标签的最新交易日仍可以产生特征。

标签与模拟时点：

```text
交易日 t 收盘后：构造历史特征，产生相对强弱分数
交易日 t+1 开盘：最早模拟入场，检查当时可成交条件
交易日 t+1+h 开盘：计算 h 个交易日的标签收益
```

分别训练 h=5、10、20 的模型。原始标签收益为复权开盘价的持有期变化；学习目标再减去同日股票池平均收益。实际组合回测使用真实报价、资金、份额和交易约束，与直接把标签收益相加不同。

训练时标签结果必须已经可知。例如，训练段结束前产生但到验证段才结束的 20 日标签不能进入该训练段。最新日推理只需要历史特征，输出不能包含已经实现的未来收益。

## 第五步：查看预设计划，再执行滚动训练

先查看计划，不启动训练：

```powershell
.\.venv\Scripts\python.exe -m quant_stock plan
```

当前 12 组冻结实验如下，每行分别对应 5／10／20 日：

| 模型 | 实验编号前缀 | 主要设置 |
| --- | --- | --- |
| 简单动量 | `momentum_h` | 20 日收益减去 5 日收益 |
| Ridge 线性回归 | `ridge_h` | 训练段拟合标准化，alpha=10 |
| LightGBM 第一组 | `lightgbm15_h` | 15 个叶子，学习率 0.03 |
| LightGBM 第二组 | `lightgbm31_h` | 31 个叶子，学习率 0.05 |

LightGBM 当前默认最多 500 轮、最大深度 6、叶子最少 100 条样本；行采样比例 0.8 配合 `subsample_freq=1`，列采样 0.8，验证指标连续 40 轮不改善时早停。以当前源码和 `plan.json` 中记录的配置为准。

开始完整研究：

```powershell
.\.venv\Scripts\python.exe -m quant_stock research
```

默认流程是约三年（756 个交易日）训练、约一年（252 个交易日）验证，随后季度评估，向前滚动。预处理只在训练段拟合；验证段用于早停。训练、验证和评估按日期分组，同一天的股票不分散进不同集合。

需要先运行一组以排查流程时：

```powershell
.\.venv\Scripts\python.exe -m quant_stock research --only lightgbm15_h5
```

这只能验证指定实验，不能当成已完成三类模型和三个周期的完整比较。兼容入口 `backtest --horizon 5` 也采用新版滚动口径，结果写入新版目录。

每组完整实验都写入账本，成功与失败均保留，首轮最多 24 组。相同实验键可使用缓存；数据、核心源码或设置变化可能产生新键。不能清空失败账本或删除不好看的实验来重新获得预算。

## 第六步：检查信号与组合，而非只看收益

研究完成后，先查看 `outputs/research/experiments.csv` 与 `summary.json`，确认完成数、失败数和选中实验；失败原因在对应实验目录中。

| 输出 | 检查内容 |
| --- | --- |
| `plan.json`、`experiment_ledger.jsonl` | 本轮设置、实验预算、尝试与失败记录 |
| `fold_metrics.csv` | 每段训练／验证／评估边界和分期收益 |
| `signal_metrics.csv` | 每日 Rank IC，即分数排序与未来收益排序的相关性 |
| `quantile_returns.csv` | 从低分到高分的 5 组平均未来收益 |
| `daily_returns.csv`、`stress_returns.csv` | 基础成本与更高成本的组合表现 |
| `trades.csv` | 已模拟成交和被阻止的订单及原因 |
| `quality.json` | 数据覆盖、缺口和时效 |
| `models/`、`experiments/` | 模型、元数据、版本和完整实验产物 |

策略与等权基准使用同样的费用和滑点假设，并按各自实际换手扣费。默认交易成本是固定综合费率近似，还包含最低佣金与滑点；它不是各日期、市场、账户真实税费的完整实现。

当前筛选要求数据与模拟信息完整、有足够历史季度，并共同检查扣费累计收益超过基准、Rank IC 为正、夏普为正、正超额季度占比超过一半、更高成本下仍有正超额，以及最大回撤不超过 30%。**30% 是本轮研究筛选值，不是用户实盘风险预算，也不是未来损失上限。**

系统区分通过、未通过和数据不足。预算内没有通过模型时，保留失败结论并显示等待；不能因为程序跑通就宣称策略有效。历史评估已经参与选择，不能再次把它称作从未查看的最终测试。

## 第七步：生成最新候选并查看买入条件

完成至少一组研究后，可以更新近期成熟标签并重新生成最新预测：

```powershell
.\.venv\Scripts\python.exe -m quant_stock predict
.\.venv\Scripts\streamlit.exe run dashboard.py
```

候选保存在 `outputs/research/latest_candidates.csv`，按 5／10／20 日分别展示。检查信号日期、最早执行日、实际收盘价、模型版本、相对排名、入场条件和失效条件。

- “研究候选”表示值得按既定规则观察；不表示已经买入，也不表示上涨概率高于某个百分比。
- “等待”表示研究筛选、排名、交易状态或其他条件尚未满足。
- “数据不足”或“失效”表示先补数据、更新日历或重新生成信号。
- 次日行情尚未发生时，次日可成交条件不能提前标成已满足。没有满足条件的机会时允许空候选和等待。

过期判断以交易日历为依据。自然日间隔较长可能来自节假日，不能直接等同于漏掉数个交易日。日线也无法确认盘中触价先后与实际排队成交。

工作台可分别查看候选、策略净值与回撤、模型实验、各季度评估、分组收益、数据质量和前瞻记录。文件更新后会按修改时间重新加载；必要时点击刷新结果。

## 第八步：保存前瞻记录并日常更新

冻结当时的候选、模型版本和执行条件：

```powershell
.\.venv\Scripts\python.exe -m quant_stock paper-record
```

快照保存于 `outputs/paper/snapshots/`，索引保存在 `outputs/paper/forecasts.csv`。已有快照不能被同名新结果覆盖，后续修改模型应生成新的版本。记录时间晚于计划入场时点的历史信号，不属于真实前瞻样本。

行情更新后运行：

```powershell
.\.venv\Scripts\python.exe -m quant_stock paper-replay
```

结果位于 `outputs/paper/replay.csv`，区分未来尚未到期、到期观察收益、事后记录或数据缺口。观察收益只是信号核对，不能当作真实成交收益。

已经完成研究后的日常流程可以合并执行：

```powershell
.\.venv\Scripts\python.exe -m quant_stock daily --fetch
```

它先更新行情，再预测、记录和回放。网络不可用且已明确知道本地数据状态时，可运行 `daily` 使用本地行情；过期或缺数据状态仍应保持。该命令不会创建定时任务，也不会连接券商下单。

## 验证实现与保留局限

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

检查测试摘要，并在工作台核对真实产物。针对性测试覆盖标签时点、边界隔离、最新预测、成本和不可成交、候选状态及前瞻记录等行为；它们不能替代更长时间的前瞻表现观察。

旧版根目录 `outputs/daily_returns.csv`、`outputs/predictions.csv`、`outputs/metrics.json` 保留为旧版演示。旧版曾使用当天完整日线并假设按同日收盘成交，其演示收益不得并入新版、不得作新版效果证明。

当前仍受历史固定队列抽样、公司行动近似、退市回收、特殊交易规则、盘口冲击、完整税费、行业集中度及接口稳定性限制。没有数据支撑的结论应标明数据不足；没有通过研究筛选的模型不能显示成已验证买入建议。

## 参考来源

- [Microsoft Qlib 工作流](https://github.com/microsoft/qlib/blob/main/docs/component/workflow.rst)、[Alpha158 LightGBM 示例](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml) 和 [MIT 许可证](https://github.com/microsoft/qlib/blob/main/LICENSE)。示例的历史参数、标准化标签和交易口径不同，需要在本项目重新验证；复制实质代码时保留版权与许可。
- [LightGBM 回归器参数](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html) 与 [官方调参指南](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html)。
- [scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)：时间顺序验证原则；股票面板还需按日期分组和隔离标签。
