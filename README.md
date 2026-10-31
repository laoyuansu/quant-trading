# A 股量化研究与候选分析工作台

本项目在本地完成日线数据准备、滚动训练、含成本的组合回测和最新候选分析。工作台展示 5／10／20 个交易日的相对强弱、执行条件及验证依据。模型分数不是上涨概率；“研究候选”也不表示已经成交。

2026-10-27 一期已完成：60 只历史队列股票、12 组真实滚动实验及三个周期的独立模型已保存，66 项测试和 51 项产物核验通过。当前研究筛选为**数据不足**，最新预测均保持等待；原因、结果与验证证据见 [一期验收报告](/D:/Codex/量化炒股/reports/VALIDATION.md)。

用户提出的后续方向为全 A 股历史训练与 AI 政策/公告/新闻辅助分析，范围、数据来源和验证要求已记录在 [二期方案](/D:/Codex/量化炒股/PHASE2_ALL_A_EVENTS.md)。这是待实施扩展，当前 60 只版本尚未接入全市场或新闻模型。

AI 接入偏好已明确为现有 Codex 订阅额度，通过官方应用/CLI 处理事件资料；暂不新增按量付费的大模型 API。东方财富数据先评估现有 AKShare 入口，正式 Choice 数据服务按缺口另行评估。具体接入尚待实施。

2026-10-27 已执行现有三周期模型重新拟合，记录见 [本轮训练状态](/D:/Codex/量化炒股/reports/TRAINING_START.json)。同时新增全市场证券清单预检：`.\.venv\Scripts\python.exe scripts\prepare_market_inventory.py`。当前缓存筛出 5,563 条沪深候选记录（含退市），北交所尚未覆盖；这不是已下载的行情数，全 A 股训练尚未开始。详见 [覆盖预检](/D:/Codex/量化炒股/reports/MARKET_INVENTORY.json)。

## 快速使用

在 PowerShell 进入项目，始终使用项目内虚拟环境：

```powershell
Set-Location 'D:\Codex\量化炒股'
$env:TEMP = (Join-Path $PWD '.tmp')
$env:TMP = $env:TEMP
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m quant_stock plan
.\.venv\Scripts\python.exe -m quant_stock doctor
```

已有数据与研究结果时，刷新预测并保存前瞻记录：

```powershell
.\.venv\Scripts\python.exe -m quant_stock daily
.\.venv\Scripts\streamlit.exe run dashboard.py --server.address=127.0.0.1
```

默认地址为 [本地研究工作台](http://127.0.0.1:8501/)。页面分为最新候选、组合回测、实验与分期、信号检验、行情与数据、前瞻记录。刷新按钮会重新读取本地产物；文件修改时间也参与缓存失效。

首次准备数据和运行完整研究：

```powershell
.\.venv\Scripts\python.exe -m quant_stock fetch-cohort --as-of 2015-01-05 --limit 60
.\.venv\Scripts\python.exe -m quant_stock doctor
.\.venv\Scripts\python.exe -m quant_stock research
.\.venv\Scripts\python.exe -m quant_stock paper-record
.\.venv\Scripts\python.exe -m quant_stock paper-replay
```

下载耗时取决于数据源。先检查 `doctor` 的问题列表，再判断结果是否具有研究意义。命令退出成功不代表策略通过筛选。

## 数据与股票池

默认数据源为 BaoStock。日线同时保留用于特征与收益比较的复权价格，以及用于模拟成交和报价展示的 `raw_open/raw_close/raw_preclose` 等实际价格；交易状态、风险警示标记、数据来源、下载版本和失败记录写入数据清单。既有数据版本应保留，不把下载失败的股票悄悄移出历史队列。

默认 `research.universe = "historical_cohort"`，优先采用 [历史队列清单](/D:/Codex/量化炒股/data/universe.json) 中的 `selected_symbols`。`fetch-cohort` 从 2015 年指定日期的历史沪深 300 成分确定一个固定研究队列，再下载这些证券的后续行情。**它是历史固定队列，不是动态沪深 300，也不是全 A 股。** 抽样、退市回收和上游数据缺口均需在结果中保留。

若只研究配置中的 `symbols`，修改 [config.toml](/D:/Codex/量化炒股/config.toml)：

```toml
[research]
universe = "configured"
```

然后按需运行 `fetch`。配置中的起止日期和股票池会显式过滤研究数据；旧文件留在目录中不应自动混入本轮研究。未建立历史队列时回退为配置股票池，并在质量检查中报告限制。

## 当前训练与评估口径

- 15 个只使用已知历史的价量特征：多周期收益、波动率、成交量比、均线偏离、振幅、收盘位置、日内收益和动量反转等。
- 信号在交易日 t 收盘后形成；5／10／20 日标签分别计算 **t+1 开盘到 t+1+h 开盘** 的收益，再减去当天可计算股票池的平均收益。
- 训练和验证按标签实际结束日隔离，默认过去 756 个交易日训练、252 个交易日验证，随后按季度滚动评估。它们近似对应三年、一年，不是固定自然年。
- 预设 12 组实验：动量、Ridge、两组 LightGBM 参数 × 3 个持有周期。每组记录模型、参数、标签周期、组合规则和失败信息；首轮最多 24 组完整实验。缓存复用已有实验，修改数据、代码或设置可能产生新实验键。
- 组合采用次日开盘的现金与份额模拟，默认选 10 只、单股目标权重上限 10%，按预测周期调仓；策略与基准按各自实际换手使用同样的费用和滑点假设。
- 最新预测不要求未来标签。候选必须通过数据、排名、研究筛选和可交易性检查；次日尚未知的条件保持待确认，不能使用事后最低价假设成交。

公开模型和参数是对照起点。当前实现参考 Qlib 的研究工作流与信号分析结构，没有把它的历史参数直接认定为本项目最优值。详细步骤见 [TRAINING_GUIDE.md](/D:/Codex/量化炒股/TRAINING_GUIDE.md)。

## 常用命令

以下命令均接在 `.\.venv\Scripts\python.exe -m quant_stock` 后：

| 命令 | 作用 |
| --- | --- |
| `plan` | 显示预设实验，不开始训练 |
| `fetch-cohort --as-of 2015-01-05 --limit 60` | 建立历史固定队列、下载行情与交易日历 |
| `fetch` | 更新当前研究股票池行情 |
| `doctor` | 检查股票池、实际报价、交易状态、行情时效和日历 |
| `research` | 执行滚动实验，保存模型、评估和最新候选 |
| `research --only lightgbm15_h5` | 只执行指定预设实验；不会完成三个周期的全部比较 |
| `predict` | 根据已选择的实验重新拟合近期成熟标签，更新最新候选 |
| `daily --fetch` | 先更新行情，再预测、记录前瞻快照并回放 |
| `daily` | 使用本地行情完成预测、记录和回放 |
| `paper-record` | 保存不可覆盖的预测快照 |
| `paper-replay` | 用后续行情核对前瞻观察收益 |
| `check-entry` | 用已知开盘报价核对模拟入场条件；保存独立检查结果，不发送订单 |
| `backtest --horizon 5` | 兼容入口：运行修正时序后的指定 LightGBM 研究实验 |

自定义配置参数放在子命令之前，例如：

```powershell
.\.venv\Scripts\python.exe -m quant_stock --config config.toml research
```

## 输出与研究筛选

新版结果保存在 `outputs/research/`：`plan.json`、`experiment_ledger.jsonl`、`experiments.csv`、`fold_metrics.csv`、`signal_metrics.csv`、`quantile_returns.csv`、`daily_returns.csv`、`latest_candidates.csv`、`quality.json` 和 `summary.json`。每组实验的完整结果放在 `outputs/research/experiments/`；保存的模型及元数据放在 `outputs/research/models/`。

前瞻快照位于 `outputs/paper/snapshots/`，索引为 `outputs/paper/forecasts.csv`，观察回放为 `outputs/paper/replay.csv`。记录发生在计划入场时点之后的历史信号，应标为事后记录，不计为未见前瞻样本。回放观察收益不等同真实订单收益。

`check-entry` 的当前检查在 `outputs/research/entry_checks.csv`，各次不可覆盖的检查记录在 `outputs/paper/entry_checks/`。它只使用已知开盘报价与交易状态，并使用配置中的模拟资金、整手和费用假设。即使显示“条件满足”，也只是模拟条件检查，不表示真实下单或当前仍可按过去开盘价成交；原始收盘预测不会被该检查改写。

**旧版 `outputs/daily_returns.csv`、`outputs/predictions.csv` 和 `outputs/metrics.json` 仅保留为旧版演示。** 它们使用旧成交时点与示例股票池，不能与新版结果拼接或当作新版有效性证据。工作台只有缺少新版结果时才将旧结果明确标记后展示。

研究筛选区分 `passed`（通过）、`failed`（未通过）和 `insufficient_data`（数据不足）。规则检查多段扣费后超额收益、Rank IC、夏普、成本压力和回撤等。当前 **30% 最大回撤门槛只是事先设置的研究筛选值，不是用户的实盘风险预算，也不是未来亏损上限**。未通过时系统继续显示等待并保留结果，不承诺一定找到通过筛选的策略。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\streamlit.exe run dashboard.py
```

测试覆盖标签与成交时点、滚动边界、成本和不可成交、最新日预测、候选状态及前瞻记录等关键行为。测试通过证明这些实现符合测试案例，不代表未来收益得到验证。

## 环境与限制

环境面向 Windows、Python 3.11+。现有虚拟环境位于项目的 `.venv`。若要重建，使用已有 D 盘 Python 创建项目虚拟环境，并把临时文件和缓存留在项目内：

```powershell
Set-Location 'D:\Codex\量化炒股'
New-Item -ItemType Directory -Force .tmp, .cache\pip | Out-Null
$env:TEMP = (Join-Path $PWD '.tmp')
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = (Join-Path $PWD '.cache\pip')
& 'D:\Python\python.exe' -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --no-deps -e .
```

日线不能重现盘口排队、盘中先后顺序及完整市场冲击。税费使用固定综合假设，公司行动采用近似处理；退市回收、特殊交易规则和行业风险约束仍有局限。已经查看并参与模型选择的历史评估，不能重新声称为从未接触过的最终测试。系统不连接券商，不执行真实资金订单。

## 来源

- [Microsoft Qlib](https://github.com/microsoft/qlib) 与 [MIT 许可证](https://github.com/microsoft/qlib/blob/main/LICENSE)：参考其滚动研究、Alpha158、模型比较和 TopkDropout 思路；复制实质代码时应保留许可证。
- [LightGBM 官方调参指南](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html) 与 [回归器参数](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html)：树复杂度、行采样频率和早停等依据。
- [scikit-learn 时间序列切分](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)：按时间顺序评估的原则；本项目按交易日期分组并隔离标签。

开源软件许可证不等于行情数据可任意再分发或商用，数据使用需遵守来源条款。
