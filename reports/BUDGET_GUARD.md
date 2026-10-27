# 24 组预算已经不能重跑了（2026-10-27 核查）

**一句话：12 组冻结实验的缓存现在一组都命中不了，而账本已用 15/24。任何触发票算重跑的操作都会在训练到一半时耗尽预算，留下一批花了钱却不产生可用比较的残次结果。**

本轮没有训练、没有改动任何实验产物、账本仍是 15 条。改的是"下一次重跑会发生什么"。

## 一、缓存全部失效，已核实

用当前源码与当前数据重算 12 组实验的缓存键，逐个检查产物目录：

| 检查项 | 结果 |
|---|---|
| 12 组实验的缓存命中数 | **0 / 12** |
| 账本已用 | 15 / 24 |
| 重跑需要的单位 | 12 |
| 缺口 | **3 个单位** |

即使预算从头开始也不够——但如果预算充足，重跑会成功；现在的预算不足以支撑一次完整重跑。

### 为什么全失效

`_fingerprint` 把五个引擎模块的**字节**哈希进去：`model.py`、`features.py`、`execution.py`、`research.py`、`conditions.py`。缓存键是 `sha256({**spec, **settings})`，而 `settings` 里含 `dataset=fingerprint` 与 `config_id=sha256(config.toml)`。

所以**改任何一个被哈希的模块，或者改 `config.toml`，12 个键同时全变**。这不是 bug，是设计——它保证了"实验产物与产生它的代码数据一一对应"。但它有一个代价，此前没有被写清楚：

> 一期交付之后，凡是修过 `research.py` / `execution.py` 的日子，缓存就已经全部作废了。从那一刻起，"重跑 research"不再是读缓存，而是全量重训。

本次核查确认：`research.py` 与 `execution.py` 在 2026-10-27 白天被修改（退市结算、阻断项口径），`config.toml` 自初始提交起未变。快照里的旧源码加旧数据能复现 `78c4d88774263c52`，当前源码加同一份数据得到 `1ac9ec16a312b018`，加当前数据得到 `e57a2056337e67ab`。

## 二、原来的预算是怎么被悄悄绕过的

`run_research` 的检查在**循环体内部**：

```python
for spec in planned:
    ...
    elif len(started) >= EXPERIMENT_LIMIT:
        raise RuntimeError("首轮24组完整实验预算已达到…")
```

这意味着：跑到第 25 组时才报错。前面 24 组已经训练完、已经写入 `started`、已经消耗了预算，而 `experiments.csv` 只在循环里逐组重写、`summary.json` 只在循环**结束之后**才写。所以超预算时结果是：

- 预算烧光；
- 没有新的 `summary.json`，页面继续显示旧结论；
- 没有可用的横向比较；
- 失败记录按规矩不可擦除。

对一次 10 分钟的单组重训，这个顺序无关紧要。对一次 12 组的全量重训，它就是"花钱买了个半成品"。

### 已修

在写入第一条 `started` 之前先算清楚这批要新训几组：

```python
pending = _uncached(planned, settings, output_dir, started_keys)
if len(started_keys) + len(pending) > EXPERIMENT_LIMIT:
    raise RuntimeError("本次需要新训练 N 组，而账本已用 M/24，合计超出预算。…")
```

已缓存的、以及此前已 `started` 的（可续跑）都不计入。实测：现在直接跑 `research` 会在**任何训练开始前**拒绝，账本保持 15 条不变。

`tests/test_research_workflow.py::BudgetGuardTests` 用四个用例锁住它，其中一个断言"拒绝时不得写入新的 `started` 记录"。

## 三、还有一个更安静的口径不一致：`cost_bps` 写在那会被忽略

`_portfolio_args` 里两个费率读的位置不一样：

```python
"cost_bps":     float(config.get("cost_bps", 10))        # 只读顶层
"slippage_bps": float(cfg.get("slippage_bps", 5))        # 读 [research]
```

`config.toml` 的 `[research]` 段里就摆着 `slippage_bps = 5.0`。任何人**照着它的样子**在同段加一行 `cost_bps = 2.5`（真实佣金就贴近这个量级），会被静默忽略，佣金仍是 10bp——也就是实际费率的两倍多。没有报错，没有提示。

这条直接关系到 `COST_RESTATEMENT.md` 的结论能不能落地：如果打算用"改配置里的费率再重跑"来正式改判，而改的这一行不生效，重跑出来的压力档仍然是旧口径，白烧预算。

### 已修

两个费率现在走同一个读取函数，`[research]` 优先、顶层兜底（兼容旧配置）。当前 `config.toml` 未改，实测取值不变：基准 `cost 10 / slip 5`，压力档 `20 / 10`。`FeeSettingTests` 用五个用例锁住，包括"压力档仍然对两档同时翻倍"。

## 四、这对"费用口径可配置"计划意味着什么

`NEXT_PHASE_PLAN.md` 的线 1 写的是：把费率口径移进实验记录，让改费率不改变指纹，从而避免重跑。

核查后的结论是：**这个方向对，但现在做不成，而且理由和原计划写的不一样。**

原计划认为"把常量挪到 `config.toml` 或独立数据文件"就能绕开。实际上 `config.toml` 的哈希作为 `config_id` 进了 `settings`，**挪进去反而同样失效**。真能绕开的只有"独立数据文件、且不被 `_fingerprint` 读取、也不进 `settings`"这一条路。而即便如此：

- 已冻结的 12 组记录里，`stress_excess_total_return` 就是用旧费率算出来的。让门禁改判，必须让 `research_gate` 去读新口径——而 `research_gate` 就在被哈希的 `research.py` 里；
- 换句话说，**"让门禁认真实费率"这件事本身，无法与"不重算指纹"同时成立**，除非把费率与门禁判据一起搬出哈希范围，而那是比"挪一个常量"大得多的一次改动。

所以本轮的处置是维持 `COST_RESTATEMENT.md` 的做法：**两个口径并列在报告里，门禁状态不动**。区别在于，现在页面不再把这个状态说成"数据不足"。

## 五、页面：三种状态分开说

`gate_view` 原先把 `failed` 和 `insufficient_data` 一起显示为"数据不足"。这两件事对读者的含义相反：

| 状态 | 含义 | 读者该做什么 |
|---|---|---|
| `insufficient_data` | 数字还**算不出来**（数据或记账缺陷） | 等修复 |
| `failed` | 数字**算出来了，没达标** | 这是结论，不是等待 |
| `passed` | 历史筛选通过 | 仍需前瞻验证 |

现在三种分开，`passed` 明确标注"待前瞻验证"。实测页面当前显示：**未通过研究筛选**（此前会显示"数据不足"）。三个新测试锁定这三态。

## 六、顺带修掉的一个死断言

`scripts/verify_dashboard.py` 找的是列名 `日线条数`，而页面从初始提交起显示的就是 `行情行数`。这个断言从一期交付起就没通过过，`reports/UI_VALIDATION.json` 里的 `passed` 是更早一次运行留下的。已改为匹配实际列名，现在整套页面校验 0 异常、12 组收益数字齐全。

## 七、下一步的硬约束

在预算恢复到能覆盖一次全量重跑之前，**任何会改变 `dataset` / `config_id` / 被哈希模块的事情都不能做**，包括：

- 改 `model.py` / `features.py` / `execution.py` / `research.py` / `conditions.py` 任何一个字节；
- 改 `config.toml` 任何一行；
- 行情再往前更新一个交易日（`dataset` 会变）。

也就是说：**从今天起，这个项目的冻结实验已经进入只读状态。** 新想法只能走独立目录的研究脚本（如 `scripts/buffer_study.py`、`scripts/cost_stress_probe.py` 的做法），在预算护栏外单独记账，并且要明确标注"不属于 12 组冻结结果"。

这不是限制，是把已经发生的事说清楚——它今天之前就已经是这样了，只是没人算过。

## 相关文件

- `src/quant_stock/research.py` — `_experiment_key`、`_uncached`、预检、`_fee_setting`
- `tests/test_research_workflow.py` — `BudgetGuardTests`、`FeeSettingTests`
- `tests/test_dashboard.py` — 三态门禁显示
- `scripts/verify_dashboard.py` — 死断言的修复
- `reports/COST_RESTATEMENT.md` — 并列口径的原始依据
- `reports/NEXT_PHASE_PLAN.md` — 线 1 的前提需要按本文第四节修正
