# 二期数据扩容：3.2 跨市场小批实测

对应 `PHASE2_ALL_A_EVENTS.md` 第二步的通过条件。这份报告只做一件事：把「全量要多久、要多少内存、要多少盘」从估计换成这台机器上的实测数字，并如实记录哪几条通过条件**没有通过**。

实测日期 2026-10-28。机器：23.2 GiB 内存，24 逻辑 CPU，D 盘可用 143 GiB（`PHASE2_ALL_A_EVENTS.md` 记录的是 2026-10-27 的 68 GiB，当天之后释放过空间，以本表为准）。

## 一、结论先行

| 通过条件 | 结论 | 依据 |
|---|---|---|
| 运行资源实测可控 | **通过** | 全量单线程 26–60 小时，10 并发约 3 小时；峰值内存 2.66 MiB/只；基线磁盘 1.4 GiB。**但 10 并发从未实测成功**，见 3.3 |
| 中断可恢复 | **通过（写入层面）** | 下载中途杀进程，磁盘上无残留文件、无临时文件、无半截 parquet |
| 增量与完整重算一致 | **通过** | 合并 + `incremental=True`；连续交易日实网 3 只逐值全等，跨除权日实网验证护栏触发且全等，见 3.5 / 3.6 |
| 跨市场代码与公司行动测试通过 | **通过** | 退市、科创板、北交所路由已验证；公司行动已加护栏并实网验证，见 3.6 |
| 原一期仍可复现 | **未验证** | 291 项测试全过，但这不等于 12 组冻结实验可复跑 |

每日流水线已切增量：全量 66 只 51 分 46 秒 → 1 分 17 秒，产物与备份逐值全等（3.5 末节）。

另有五项发现会直接改变扩容设计，放在第三节。其中 3.1、3.2、3.5 当日已修复，3.3、3.4 是待处理项。

## 二、实测数据

### 2.1 单只下载成本（2015-01-01 起，含前复权与不复权各一次请求）

| 市场 | 代码 | 耗时 | 峰值内存 | 行数 | 区间 |
|---|---|---|---|---|---|
| 沪主板 浦发银行 | 600000 | 17.21 s | 2.66 MiB | 2870 | 2015-01-05..2026-10-28 |
| 深主板 平安银行 | 000001 | 22.65 s | 2.61 MiB | 2870 | 2015-01-05..2026-10-28 |
| 创业板 宁德时代 | 300750 | 53.02 s | — | **失败** | `10002007 网络接收错误` |
| 科创板 华兴源创 | 688001 | 14.33 s | 1.87 MiB | 1651 | 2020-01-02..2026-10-28 |
| 退市 \*ST富润 | 600070 | 9.03 s | 1.44 MiB | 1290 | 2020-01-02..2025-04-30 |
| 退市 银鸽投资 | 600069 | 56.21 s | — | **失败** | `10002007 网络接收错误` |
| 沪主板 工商银行 | 601398 | 18.53 s | 2.60 MiB | 2870 | 2015-01-05..2026-10-28 |
| 深主板 比亚迪 | 002594 | 33.28 s | 2.61 MiB | 2870 | 2015-01-05..2026-10-28 |

- 6 只成功：中位 17.87 s，均值 19.17 s，最快 9.03 s，最慢 33.28 s。
- 8 只实际耗时 224.3 s，即**含失败重试摊薄后每只 37.4 s**。
- 峰值内存最大 2.66 MiB，且不随耗时增长——瓶颈在网络，不在内存。
- 磁盘 95.6 B/行；全量 66 个文件的实测中位是 88.5 B/行、241 KiB/文件。

失败的两只都是 `10002007 网络接收错误`，不是代码问题：它们是本批耗时最长的两只（53 s / 56 s），BaoStock 在长查询上更早断连。`download_many` 已有的「重新登录后重试一次」逻辑只能覆盖 `10001001 用户未登录`，覆盖不了这一类。

### 2.2 全量外推

按 5917 个证券（`data/market_inventory/securities.csv`）计算：

| 口径 | 单线程 | 10 并发 |
|---|---|---|
| 按中位 17.87 s | 29.4 h | 2.9 h |
| 按含失败的 37.4 s | 61.4 h | 6.1 h |
| 只算在市 5224 只（中位口径） | 25.9 h | 2.6 h |

磁盘基线：5917 × 241 KiB ≈ **1.4 GiB**。峰值内存不构成约束（串行，2.66 MiB/只）。

**但这 1.4 GiB 不是真实占用**，见 3.3。

### 2.3 中断可恢复

在下载进行到 2.5 秒时 `kill` 进程：

```
files_on_disk: []
tmp_leftovers: []
verdict: "no partial file"
```

目录为空——不是因为写入成功，而是因为 `_save_daily` 的全部写入都发生在请求返回之后，杀在请求中途等于什么都没写。这验证的是**不会留下半截文件**，不是「断点续传」。真正的续传能力不存在：没有分区、没有已下载水位记录、没有按证券跳过已完成项。中断后重跑会从第 1 只重新开始。

### 2.4 增量 vs 完整重算

```
rows_after_full:          2870
rows_after_short_window:     2
history_survived:        false
```

先用 8 年窗口下载得到 2870 行，再用 `2026-10-27..2026-10-28` 更新同一路径，文件变成 **2 行**。`_save_daily` 只有 `frame.to_parquet(temporary); temporary.replace(path)`，没有和旧文件做任何 `concat` / `merge`。`data.py` 全文搜索确认：唯一的 `concat` 在 `research_panel` 里读多个文件，唯一的 `merge` 是复权价与原始价的列拼接。

所以「增量更新」在这一版代码里不是「实现得不对」，是**不存在**。日常流水线 `daily_run.py` 的 `step_fetch` 每天也用 `start_date=20150101` 全量重下，从没走过增量路径。

**这一条已于 2026-10-28 修复，流水线于 10-29 切换，见 3.5。** 上面的实测数字保留，作为修复前的基线。

## 三、四项会改变设计的发现

### 3.1 六只文件仍是旧 schema —— **已修复 2026-10-28**

`data/raw` 的 66 个文件曾有两套列结构：

| 列数 | 文件数 | `raw_close` | `downloaded_at` | 例子 |
|---|---|---|---|---|
| 22 | 60 | 有 | 有 | 000001, 000002, 000009 |
| 10 | **6** | **无** | **无** | 002594, 300750, 600000, 600036, 600519, 601318 |

这 6 只是旧版下载器写的，停在 2026-10-26。它们缺 `raw_open` / `raw_close` / `raw_preclose` / `tradestatus` / `is_st`，即**执行与状态字段全部缺失**，只有复权价。回测本身不受影响（用复权价），但三处判断会退化：

- `execution.py:56-69` 的开盘价成交判断
- `conditions.evaluate_entry` 的入场条件（`raw_open` / `raw_preclose` / `tradestatus` / `is_st` 全在 `prepared` 里）
- `research.data_quality` 的 `execution_data_complete`，进而让 `research_gate` 带上「模拟成交数据不完整」

这 6 只正好是 `config.toml` 10 只里最早下载的那批，占面板 182594 行中的 16371 行（约 9%）。

**修复前先证明重下安全。** 若旧文件的历史价量本身有错，重下就会悄悄改掉所有用过它们的结果。所以先下到临时目录做重叠比对：6 只全部 `identical`，最大相对差 **0.00e+00**。价量正确，缺的只是执行字段。

**修复后**：`data/raw` 统一为 1 套 22 列 × 66 文件；`raw_open`/`raw_close`/`raw_preclose`/`tradestatus`/`is_st` 从覆盖 60/66 变成 **182606/182606 行全有值**；`data_quality_summary` 的 `raw_price_missing_rows` 与 `status_missing_rows` 归零，`source_verified: True`。

`research_gate` 仍是 `failed`，但原因已不含「模拟成交数据不完整」——剩下三条是策略本身的真实表现（回撤超 30%、提费后跑不赢基准、正超额季度不过半），不是数据缺陷。

### 3.2 快照不去重，重复请求也生成新快照 —— **已修复 2026-10-28**

同一天对同一只股票、同一区间连续下载两次：

```
hash changed on identical request: True
snapshot dirs after 2 identical downloads: 2
```

原因是 `downloaded_at` 被写进 parquet，每次请求都不同，内容哈希必然变化，于是 `old_hash` 的目录名每次都新。`_save_daily` 的注释说快照是 content-addressed，实际是 **request-addressed**。

当前规模：`data/raw` 15.6 MiB，`data/snapshots` **109 MiB，378 个目录 / 66 个文件 ≈ 5.7 份/文件**。

外推到 5917 只：每天全量重下，每天新增一份，**每天约 +1.4 GiB**。D 盘剩 143 GiB，大约 **100 天填满**。`PHASE2_ALL_A_EVENTS.md` 明确写了「不自动删除旧快照换空间」——所以不能靠清理解决，只能改写入路径。

**修复方式与最初设想不同。** 原计划是「把 `downloaded_at` 移出 parquet 放进 manifest」，实现时发现不能这么做：`research.py:718` 把它读成报价的 `available_at`，`conditions.evaluate_entry` 用它拒绝「检查时点尚不可用」的报价（`conditions.py:129-137`）。列一旦缺失，`pd.notna` 为假、整个分支被跳过，这条未来数据护栏会**静默 fail-open**。所以字段保留，改为只从**内容标识**里排除：

- `src/quant_stock/data.py` 新增 `_PROVENANCE_COLUMNS` / `_content_digest()` / `_archive_if_changed()`。
- `data.py:_save_daily` 与 `etf.py` 的基金写入路径都改走 `_archive_if_changed`。
- 归档目录名仍是文件哈希——`manifest.json` 的 `previous_snapshot` 和 `test_data_layer.py` 的替换测试都依赖它，换 key 会同时破坏两处。
- 比较用 pandas DataFrame 而非原始字节：下游读的是 parquet，dtype 或列序漂移也算变化。只宽恕 provenance 一列。

这与 `research._fingerprint` 已有的先例一致（那条测试 `test_data_and_calendar_revision_change_model_fingerprint` 早就规定 `downloaded_at` 不影响指纹）。

实测：同一请求连续下载三次，快照目录数保持 0；改动一只股票的 close 仍会归档旧版本。

测试 `tests/test_snapshot_dedup.py`（6 项）。做过变异验证：改回「总是归档」→ 2 项失败；改成「从不归档」→ 3 项失败；把时间戳塞回摘要 → 3 项失败。三条保证各自都有测试兜底。

**注意：已有的 109 MiB 陈旧快照没有删除。** 按项目约定不擅自删数据；它们是修复前的历史，是否清理由用户决定。修复只保证今后不再增长。

### 3.3 北交所 353 只无法下载 —— **升级为整批阻断，2026-10-29 已修**

`_baostock_code` 对 920 开头的代码直接 `raise NotImplementedError`。`securities.csv` 里 BSE 353 只，`source_status` 全部是 `not_reported`，`local_daily_file_present` 全为 False。

全量外推的 5917 里包含这 353 只，它们会全部失败。真实可下载上限是 5564。这与 `BSE_COVERAGE_AUDIT.md` 的结论一致。

**但只记「它们会失败」低估了后果。** 2026-10-29 实跑 6 只小批：

```
queued: 6   completed: 0   failed: 3
failures: BSE:920000, BSE:920001, BSE:920002  (10004011 股票代码未标识sh或sz)
```

两只都没走到。原因是两处缺陷叠加：

1. `build_master` 用 `sort_values(["exchange","symbol"])` 存盘，队列沿用这个顺序，于是 `BSE:` 全部排在最前（索引 0–352）。
2. `fetch_market` 把 920 的 `NotImplementedError` 当成普通失败计数，`max_failures=3` 一满就 `break`。

353 只里失败 3 只 → 整批结束。SSE 和 SZSE 的 5564 只**一只都没被尝试**。外推表里「单线程 29 小时」的前提是跑得动，实际是跑两步就停。

**修法两处：**

- `market_data.is_symbol_level_failure()`：`10004011` 与 `NotImplementedError` 记为 `unsupported`，单独计数，**不消耗失败预算**。失败预算的用途是发现「数据源已经不应答」，而「这只代码这个源不支持」是结论，不是故障。`10001001`（会话过期）故意不在此列——那说明会话死了，下一只也会一样失败，停下来是对的。
- 队列排序改成 `(exchange == "BSE", exchange, symbol)`：能下的市场排在前面。改在 `fetch_market` 而不是 `build_master`，这样库存表本身保持中性顺序。

修完后 `unsupported` 与 `failed` 分开记在 `last_fetch` 里，崩溃与不支持的证券不会混成同一个数字。

**并发能力尚未测定，而且账号被拉黑了。**

单只全量 17–33 秒，5564 只单线程约 38 小时。能否多会话并发决定这是 38 小时还是 4 小时。探测脚本开了 3 组（4/8/12 workers）共约 60 次 login，之后所有 login 都返回 `10001011`。

**这个码不是限流，是黑名单。** 一开始按「等一会儿就好」处理，等了半小时、三次间隔 10 分钟的尝试全部同样失败，才去翻 SDK 的错误码表：

```
BSERR_BLACKLIST_USER = "10001011"  # 黑名单用户
BSERR_LOGIN_COUNT_LIMIT = "10001005"  # 账号登陆数达到上限
```

等待不会恢复。服务端按账号或 IP 封，端口 10030 仍然可连（`public-api.baostock.com` 114.94.20.42 可达），封在应用层。

**东方财富这条退路也不通**（2026-10-29 实测）：

```
600000   FAIL ProxyError: push2his.eastmoney.com:443 Max retries exceeded
000001   FAIL ProxyError: 同上
直连     FAIL ConnectionError: RemoteDisconnected('Remote end closed connection')
经代理   FAIL ProxyError（同）
```

本机系统代理是 `127.0.0.1:7897`。经代理访问 `https://www.baidu.com` 返回 200，访问东财根路径返回 404（说明 TLS 通），但真实的 kline 接口在直连和代理下都被对端中断，加浏览器 UA 与 Referer 后仍中断。这是反爬特征，不是本机网络问题。

**结论：当前这台机器上，baostock 与东方财富两个行情来源同时不可用。** 在这条恢复之前，二期扩容（5564 只行情下载）、模型重训、以及任何需要新行情的步骤都无法推进。这不是代码问题，换网络出口或换数据源才能解。

**顺带修掉一个测试缺陷。** 发版前跑全量测试，11 项失败全部是 `ConnectionError: BaoStock login failed: 10001011`。原因是 `tests/test_incremental_download.py` 与 `tests/test_corporate_action_merge.py` 只 patch 了查询函数，没 patch `bs.login()`——**单元测试实际在联网**。这次是黑名单暴露了它；平时会表现为「本机没网时这 11 项全红」，而被误读成合并逻辑回归。三处一并修掉后，这 20 项从 11.5 秒降到 7.3 秒，且断网也能跑。

**再加一道：把「被封」和「网络抖动」分成两个异常。** 原来的写法是 `if login.error_code != "0": raise ConnectionError(...)`，于是黑名单和断网长得一模一样——都是 `ConnectionError`，都读作「网络问题，明天再试」。新增 `ProviderBlocked(ConnectionError)` 与 `_login_or_raise()`，把 `10001011` / `10001002` / `10001006` 归为不会自愈，其余仍是普通 `ConnectionError`。继承关系保持 `ConnectionError`，现有调用方不用改。

`download_many` 里被封时直接抛出而不是逐只记失败——否则 66 只就是 66 条一模一样的错误行，把真正的原因埋掉。`fetch_market` 单独捕获它，在 `fetch_attempts.jsonl` 里记为 `provider_blocked` 而不是 `source_stopped`：两者的区别在于，后者明天值得再试，前者需要有人换数据源。

测试 `tests/test_provider_block.py`（6 项），含变异验证：把 `PERMANENT_LOGIN_ERRORS` 清空 → 3 项立刻失败；还原 → 全过。

### 3.4 B 股是静默零，但当前不可达

900901、200002 查询返回 `err=0` 但 0 行。`_query_baostock_daily` 对空返回 `raise ValueError`，所以不会静默写成空文件——这一点是安全的。而 `securities.csv` 的 `classify_security` 只保留显式 A 股板块，900/200 从来不在表里，所以这个静默零当前无法被触发。属于「已知且已挡住」，不是待修项。

### 3.4b 整个队列同时停更时，日报会说"一切正常" —— **2026-10-29 已修**

`_stale_symbols` 判断"陈旧"的方式是拿每只证券的最新交易日，和**队列内部**的最新交易日比：

```python
cohort_latest = max(newest_by_symbol.values())
...
lag = int(len(pd.bdate_range(newest, cohort_latest)) - 1)
if lag < STALE_SESSIONS:   # 5
    continue
```

这回答的是"有没有哪一只掉队了"。它看不到的是**所有证券一起停**：66 只全停在同一天时，每一只的 `lag` 都是 0，`stale` 列表为空。

而这正是数据源中断时会发生的事。实测（`_stale_symbols(['000001','000002','000009'])` 在 66 只全部停更的数据上返回 `0 条`）：日报会打印 `ok: true`、`stale_count: 0`，而模拟盘台账静默停止积累。台账是策略能否成立唯一的前瞻证据（见 `NEXT_PHASE_PLAN.md` 线 2），它停了两周不会有任何一处报警。

**修法：拿队列和"今天"比，而不是和它自己比。**

```python
def _cohort_freshness(symbols, today) -> dict:
    latest = max(每只的最新日期)
    lag = _calendar_lag(latest, today)      # 按交易日历数，周末和长假不算
    return {"newest", "lag_sessions", "readable", "stale": lag >= COHORT_LAG_LIMIT}
```

`lag >= 5` 才报警——单日落后是收盘前的正常状态，长假多几天也正常，落后一周才是行情源没在供数。实测各日期的 lag：

```
2026-10-28 -> 1 个交易日    (正常，今天还没收盘)
2026-10-27 -> 2
2026-10-24 -> 4             (周五到周四，含周末)
2026-10-20 -> 7             触发
2026-10-15 -> 10            触发
```

触发时摘要里多一行 `warning`，写清"这不是个别证券的问题，是行情源没在供数；模拟盘台账今天不会新增"。放在 `main()` 的汇总段而不是 `step_fetch` 里，因为下载阶段失败时会提前返回，而**恰恰是那种运行最需要这个数字**——文件还在盘上，最新一根 K 线有多旧是可知的，哪怕数据源已经不应答。

顺带修掉一个类型错误：`_calendar_lag` 收到 `now()` 返回的 `datetime` 时崩在 `.normalize()`（那是 `Timestamp` 才有的方法），异常被上层 `except` 吞掉，`cohort_newest` 输出 `null`。现在两边都先 `pd.Timestamp()` 化。

测试 `tests/test_cohort_freshness.py`（5 项），含变异验证：把 `lag` 写死为 0 → 3 项立刻失败；还原 → 全过。

### 3.5 增量更新 —— **已实现 2026-10-28**

#### 先证伪了报告最初的判断

本节初稿写过一条结论：「前复权的基期跟着最新价走，所以每次全量重下得到的历史序列都会变，增量 == 全量重算在前复权口径下永远不可能成立」。**这条是错的，实测推翻了它。**

三项独立证据：

| 检验 | 方法 | 结果 |
|---|---|---|
| 同一日期、不同请求窗口 | 2015-01-01 起，末尾分别取 2020-12-31 与 2026-10-28，比 2015–2020 重叠段 | 600519 / 000001 × qfq / hfq，**0 行变化**，`max_rel = 0.00e+00` |
| qfq 是否锚在窗口末端 | 比同一日期 qfq 与 raw 的比值 | 2020-12-31：qfq 1710.8215 / raw 1998.0000 = **0.856**，不是 1，说明锚点不在末尾 |
| 归档快照 vs 当前文件 | 382 组跨日对比（`data/snapshots` 里的历史版本对当前 `data/raw`） | **0 个价格差异** |

结论：BaoStock 的 qfq 序列在**追溯上是稳定的**——来了新交易日不会重算旧行。这就是增量合并可以成立的前提，而且它是服务的性质，不是我们代码的性质，所以只能用实测确认，不能靠推理。

#### 实现

- `data.py` 新增 `_merge_with_stored(path, fresh)`：按 `symbol` + `date` 拼接旧文件与新片段，**重叠取新值**（`keep="last"`），按日期排序。列取并集，任一文件缺列时该列填 NaN 而不是丢弃——这样旧 schema 文件遇到新片段会自然补齐。
- `data.py` 新增 `_last_stored_date(path)`：读已有文件的最大日期，作为增量请求的起点。
- `download_daily(..., incremental=False)` 与 `download_many(..., incremental=False)` 新增开关；默认关，行为不变。
- `_save_daily(..., merge=True)`：日常单只下载也走合并，短窗口不再摧毁历史。

起点取 `_last_stored_date` 而非「最后日期 + 1 天」，是**故意重叠一天**：最后一根 K 线在盘中可能是不完整的快照，下次要把修订值抓回来。`keep="last"` 保证新值赢。

**合并前先比复权口径。** qfq 与 hfq 是两套价格标尺，拼在一起会在接缝处留一个台阶，而每一行看上去都是合理价格，下游没有任何一处会质疑它。所以发现新旧口径无交集时**拒绝合并、直接覆盖**——覆盖会丢历史，但丢得响（行数骤降能被看见），好过静默产出一条前半段另一套标尺的序列。当前 66 个文件全是 qfq，这条护栏暂时不会触发；它是给以后改口径的人留的。

`downloaded_at` 的语义因此分成两段：旧行保留它们自己的抓取时间，新抓的行是今天。这一点有测试盯着（`test_old_rows_keep_their_own_provenance`），因为它直接决定 `available_at`，进而决定 `conditions.evaluate_entry` 的未来数据护栏。

#### 验证

单元测试 `tests/test_incremental_download.py`（6 项）：

| 测试 | 挡的缺陷 |
|---|---|
| `test_short_window_extends_instead_of_replacing` | 短窗口覆盖全历史——修复前实测 2870 行变 2 行 |
| `test_incremental_result_equals_a_full_recompute` | 通过条件本身：逐值比对，不是只比行数 |
| `test_incremental_starts_from_the_last_stored_session` | 请求区间没有收缩，等于没省任何时间 |
| `test_overlap_takes_the_fresh_value` | 修订过的末根 K 线被旧值冻住 |
| `test_a_different_adjustment_mode_does_not_get_spliced_in` | qfq 与 hfq 拼成一条序列，接缝处有台阶且无人质疑 |
| `test_old_rows_keep_their_own_provenance` | 合并把旧行的抓取时间刷成今天，污染 `available_at` |

变异验证（改坏源码看测试是否报警）：

```
恢复「不合并」（即修复前的缺陷）  -> 3 failed, 2 passed
重叠时旧值赢                      -> 1 failed, 5 passed
incremental 参数被忽略            -> 1 failed, 5 passed
去掉复权口径护栏                  -> 1 failed, 5 passed
源码已还原                        -> True
```

**实网端到端**（`_tmp/verify_incremental_live.py`）：对 600519 / 000001 / 601398，路径 A 先下 2015-01-01..2026-10-15 再增量刷新到 2026-10-28，路径 B 一次性全量下同一区间，比 8 列 × 2870 行：

```
600519: rows 2870 vs 2870  IDENTICAL
000001: rows 2870 vs 2870  IDENTICAL
601398: rows 2870 vs 2870  IDENTICAL
```

这一步不能只靠单元测试：合并规则是我们写的，但「能不能合并」取决于 BaoStock 的复权序列是否追溯稳定，那是服务的性质，mock 证明不了。

**这次实网验证的边界要说清：**三只股票、区间 2015-01-01..2026-10-28 是**不间断的连续交易日**，增量片段接在旧文件末尾，中间没有跨过任何除权除息日。所以它证明的是「追加新交易日不会改旧行」，**没有**证明「跨除权日时旧行会不会被追溯重算」。后者见 3.6——查下来答案是「会」，并且需要一道护栏。

#### 已接进每日流水线 —— 2026-10-29

`scripts/daily_run.py` 的 `step_fetch` 已改为 `incremental=True`。切换前先备份了 `data/manifest.json` 与 `data/raw`（66 个文件、182606 行）到 `_tmp/pre_incremental/`，因为「增量结果与全量一致」此前只在 3 只上验证过，全量 66 只没有。

实测同一天连跑两次（第二次是为了把 `request_start` 的旧格式刷成新格式，见下文）：

| | 切换前（2026-10-28 21:18） | 切换后（2026-10-29 09:59） |
|---|---|---|
| 耗时 | **51 分 46 秒** | **1 分 17 秒** |
| saved / failed | 57 / 3 | 60 / 0 |
| stale / stale_live | 3 / 0 | 3 / 0 |

约 **40 倍**。省下的正是「重下八年历史」那部分——每只只剩一次重叠日的短请求。

**产物口径的变化，逐条说明：**

1. **文件内容不变。** 对备份逐日逐列比对（排除 `downloaded_at`），66 个文件全部 `identical`，没有一只丢行或改了历史价。行数总和 182606 前后一致。
2. **manifest 多两个字段。** `fetch_mode` 记录实际走的是哪条路径（`full` / `incremental` / `anchor_reset`），`requested_window_start` 记录**这次请求实际从哪里开始**。`request_start` 保持为文件覆盖的**逻辑区间**——若把它收窄成「最后几天」，一个完整的文件和 一个被截断的文件在 manifest 里就长得一样了，而这正是 2.4 里那个缺陷的形态。这是沿用 `market_data.py` 已有的约定：请求跨度与实际路径分开记。
3. **`fetch_mode` 是给未来读日志的人看的。** 40 倍提速的前提是多数日子走增量。若哪天所有证券都变成 `anchor_reset`（例如全市场集中除权），运行仍然正确，但会悄悄退回 51 分钟——输出没问题，所以只有这个字段能暴露它。误报检查（3.6）测的就是这条：66 只零误报。
4. **`request_end` 仍是 `today`。** 它是一个跨度词而不是日期，按原样记录，否则两次运行会声称请求了两个不同的终点。

**顺带修掉一个格式分裂。** 切换后发现 manifest 里 `request_start` 同时存在 `20150101`（60 个，来自 `config.toml` 经增量路径）与 `2015-01-01`（6 个，来自 `_download_daily_logged` 经 pandas 归一化）。同一个字段两种拼写，任何把它当日期解析的消费者都得试两种格式，而拿两个文件比区间会在字符串层面静默不相等。新增 `_iso_date()` 在写 manifest 时统一转 ISO，`today` / `now` 这类跨度词原样保留（`pd.to_datetime('today')` 是能解析的，所以必须先判词再解析，否则会被静默改写成运行当天）。修完后重跑一次 fetch 把存量刷齐，现在 66 个文件全是 `2015-01-01`。

### 3.6 公司行动：复权锚点跟着最新价走 —— **已加护栏 2026-10-29**

（题外：上一节 3.5 里那句“382 组对比零差异，qfq 追溯稳定”，其实只是“两天之内没有公司行动”——结论没错，但覆盖面比当时想的窄。）

#### 先定位锚点

比亚迪 002594 在 2025-07-29 做了 3 拆 1：前一天 raw 收盘 337.00，当天 111.42。取 2024-01-01 起的前复权序列，算每日 `close / raw_close`：

```
last pre : 2025-07-28 close=110.5946 raw=337.0000 ratio=0.328174
first post: 2025-07-29 close=111.0031 raw=111.4200 ratio=0.996258
step in qfq/raw at the ex-date: 3.035762
```

比值在除权日跳 **3.0358 倍**，且最新一行恰好是 **1.000000**。扫全部 66 个已存文件：

```
last-row ratio  min=1.000000000  max=1.000000000  median=1.000000000
files with last-row ratio == 1 exactly: 66/66
files whose ratio varies over history: 63/66
```

**结论：前复权的锚点是服务器的最新价。** 每发生一次公司行动，服务器就把全部历史重算一遍，旧文件里每一行都变成另一个数字。这和 3.5 的“追溯稳定”不矛盾——没有公司行动时确实稳定；一旦有，整条线重来。

#### 这为什么危险

增量片段是新刻度的，存盘的行是旧刻度的，拼起来是一条两段标尺的序列。接缝处是个大台阶，但**每一行单独看都是合理价格**，下游没有任何一处会质疑它。3.5 的实网验证没发现，是因为它的“旧文件”和“新文件”都是当天下的，锚点相同——那个测试根本没构造出真正的旧文件。

#### 护栏：重叠日比因子

增量请求是从**最后一个已存交易日**开始的（见 3.5 的“故意重叠一天”），所以同一天会被取两次。这一天就是探针：

- `_adjust_factor_at(path, date)` 读存盘文件在该日的 `close / raw_close`
- `_anchor_moved(path, fresh)` 拿新响应的同一比值去比，差超过 1e-6 就判定锚点移动
- 移动了就不能合并，退回到**全量重下**

比“各自文件最新行的比值”是没有意义的：两边都锚在自己的终点，都恰好是 1.0。这个坑我第一版测试就踩了——构造“旧文件”时把重叠行也一起重写了，两边比值一致，护栏静默通过。

`raw_*` 列不参与缩放：拆股不改变 2020 年一股实际成交多少钱，它是这套比较里唯一固定的参照物。

#### 验证

单元测试 `tests/test_corporate_action_merge.py`（3 项）。测试内的假 provider 复刻了“锚在最新价”的行为，于是接缝是数据本身的性质，不是测试算出来的：

| 测试 | 挡的缺陷 |
|---|---|
| `test_a_split_between_two_downloads_does_not_splice_scales` | 跨除权日的增量结果 ≠ 全量重下 |
| `test_the_whole_series_moves_onto_the_new_anchor` | 只重算新抓的行，旧行留在旧刻度上 |
| `test_no_corporate_action_keeps_the_cheap_path` | 平常日子被误判成有事件，退化成全量 |

变异验证：把护栏改成 `if False` → 前两项立刻失败；还原 → 全过。

**实网验证**（`_tmp/verify_corporate_action.py`）：用真实拆股构造真实场景。把当前文件按实测因子 0.328174 倒推回“2025-07-28 那天下的样子”（首行 close 38.8310，2568 行），再对着实时接口增量刷新：

```
after refresh: 2870 rows, first close 12.7433 (stale was 38.8310)
guard fired: True
matches a full download: True
```

首行 38.8310 → 12.7433 正是 1/3.0358，说明整条历史被搬到了新锚点上，且结果与全量重下逐值全等。

**误报检查**（`_tmp/check_guard_false_positive.py`）：对全部 66 只重取重叠日、比因子，**0 次误报**。这条必须单独验——护栏若天天触发，增量会悄悄退化成全量，输出仍然正确所以没人会发现，只是慢。

## 四、通过条件的逐条判定

**运行资源实测可控 — 通过（单线程）；并发仍未实测。** 中位口径 29.4 小时单线程、10 并发 2.9 小时；内存不是约束；磁盘基线 1.4 GiB。前提是 3.2 的快照问题先修，否则磁盘成为约束——**3.2 已修**，磁盘约束解除。

**但「10 并发 2.9 小时」一直是按单只耗时除出来的算术，不是实跑。** 2026-10-29 想实测时，探测脚本的多会话 login 触发了账号限流（`10001011`），实测没完成。所以现在只能说单线程 29–60 小时可控，说不出并发能到多少。这条要么补测，要么如实标为未验证。

**中断可恢复 — 通过，但只在写入层面。** 不产生半截文件。续传能力不存在，中断即从头开始。如果通过条件的本意是断点续传，这条应记为不通过。3.5 的增量路径改变了这个答案的一半：单个证券已完成的历史不会因为重跑而丢失，但「跑到第 N 只时中断」仍然要重新扫过前 N-1 只（每只一次短请求，代价远低于全量）。

**增量与完整重算一致 — 通过。** 实测原先确实不成立（2870 行 → 2 行），已实现合并路径并验证：单元测试逐值比对全等，实网 3 只 × 2870 行 × 8 列全等。前提条件也一并验证过——BaoStock 的 qfq 序列追溯稳定（382 组跨日快照对比零差异），否则合并会得到断裂的价格。详见 3.5。

每日流水线已于 2026-10-29 切到增量（3.5 末节）：全量 66 只从 51 分 46 秒降到 1 分 17 秒，产物与切换前的备份逐值全等。

**跨市场代码与公司行动 — 通过。** 退市（600070 在自己的上市窗口内可完整下载）、科创板（688001）、北交所路由（正确拒绝）已验证。公司行动这次做了，结论比预期严重：前复权锚在最新价，公司行动会让服务器重算全部历史（66/66 文件末行比值恰为 1.0，002594 拆股日比值跳 3.0358 倍）。已加护栏——重叠日比因子，变了就退回全量重下；实网用真实拆股验证护栏触发且结果与全量全等，66 只零误报。详见 3.6。

**原一期仍可复现 — 未验证。** `pytest tests/ -q` 291 passed，15 subtests passed，35.78 s（各次修复陆续加的测试）。这是代码层面的回归，不是实验层面的复现。真正验证需要重跑 12 组冻结实验，需要 12 个预算单元，而预算只剩 2 个（22/24）。这一条在预算约束下无法在本步完成，应当如实标注为未验证而不是通过。

## 五、下一步建议

按依赖顺序：

1. ~~**修快照去重**~~ —— **已完成**，见 3.2。`downloaded_at` 不能移出 parquet（会击穿 `available_at` 的 fail-open 护栏），改为从内容摘要中排除。
2. ~~**统一 schema**~~ —— **已完成**，见 3.1。6 只重下，价量与原文件逐日比对差 0.00e+00。
3. ~~**实现增量**~~ —— **已完成**，见 3.5。合并按 `symbol`+`date`、重叠取新值、起点故意重叠一天以抓修订。
4. ~~**公司行动验证**~~ —— **已完成**，见 3.6。结论比预期严重：锚点在最新价，公司行动会重算全部历史。已加护栏（重叠日比因子，变了退回全量），实网真实拆股验证通过，66 只零误报。
5. ~~**每日流水线切增量**~~ —— **已完成**，见 3.5 末节。51 分 46 秒 → 1 分 17 秒；产物与切换前备份 66/66 逐值全等；manifest 新增 `fetch_mode` / `requested_window_start`，`request_start` 统一为 ISO。
6. 以上都过了再谈全量。

报告初稿曾断言「前复权的基期跟着最新价格走，所以增量 == 全量重算永远不可能成立」。这条在 3.5 被实测推翻（连续交易日下确实稳定），**但 3.6 又以另一种形式站住了**：不做公司行动的普通日子里稳定，做了就整条重算。两次结论的差别，正好说明从定义推外部服务行为有多不可靠——第一次推错方向，第二次差点因为第一次的实测而漏掉真正的风险面。

## 相关文件

- `_tmp/phase2_batch_measure.py` / `_tmp/phase2_batch_measure.json` — 8 只跨市场批的耗时、内存、磁盘实测
- `_tmp/phase2_verify_32.py` / `_tmp/phase2_verify_32.json` — schema 分裂、增量覆盖、中断恢复三项验证
- `src/quant_stock/data.py` `_content_digest` / `_archive_if_changed` / `_save_daily` — 去重后的快照与覆盖写入
- `src/quant_stock/data.py` `_merge_with_stored` / `_last_stored_date` — 增量合并与起点推导
- `src/quant_stock/etf.py` `fetch` 尾部 — 基金写入走同一归档函数
- `tests/test_snapshot_dedup.py` — 6 项，含变异验证
- `tests/test_incremental_download.py` — 8 项，含变异验证
- `tests/test_corporate_action_merge.py` — 3 项，跨除权日合并，含变异验证
- `src/quant_stock/data.py` `_adjust_factor_at` / `_anchor_moved` — 复权锚点护栏
- `src/quant_stock/data.py` `_iso_date` — manifest 日期归一（`today` 等跨度词原样保留）
- `src/quant_stock/market_data.py` `is_symbol_level_failure` / `SYMBOL_LEVEL_ERRORS` — 源不支持与运行故障分开计数
- `src/quant_stock/market_data.py` `fetch_market` 队列排序 — 可下载的市场排前面
- `tests/test_market_data.py` — 9 项，含 BSE 阻断与队列顺序两项回归
- `tests/test_provider_block.py` — 6 项，黑名单与网络故障分开，含变异验证
- `tests/test_cohort_freshness.py` — 5 项，队列整体停更检测，含变异验证
- `scripts/daily_run.py` `_cohort_freshness` / `_calendar_lag` — 队列对照今天而非对照自己
- `src/quant_stock/data.py` `ProviderBlocked` / `_login_or_raise` — 不会自愈的登录错误单独成类
- `_tmp/probe_concurrency.py` / `_tmp/probe_conc_serial.py` — 多会话并发探测（触发限流，未完成）
- `_tmp/pre_incremental/` — 切换增量前的 `manifest.json` 与 66 个 parquet 备份
- `_tmp/diff_incremental_run.py` / `incremental_run_diff.json` — 切换后与备份的逐值比对
- `_tmp/adjust_window_test.py` / `.json` — qfq/hfq 是否随请求窗口改写历史
- `_tmp/verify_incremental_live.py` / `.json` — 实网增量 vs 全量逐值比对
- `_tmp/scan_corporate_actions.py` / `corporate_action_scan.json` — 从 `preclose` 跳变扫描除权日
- `_tmp/probe_qfq_anchor.py` / `qfq_anchor_probe.json` — 定位复权锚点
- `_tmp/verify_anchor_model.py` / `anchor_model.json` — 66 个文件的末行比值
- `_tmp/verify_corporate_action.py` / `corporate_action_verify.json` — 用真实拆股验证护栏
- `_tmp/check_guard_false_positive.py` / `guard_false_positive.json` — 66 只误报检查
- `scripts/daily_run.py:58` `step_fetch` — 每日增量刷新的调用点（2026-10-29 起 `incremental=True`）
- `PHASE2_ALL_A_EVENTS.md` 第二步 — 通过条件的原始定义
