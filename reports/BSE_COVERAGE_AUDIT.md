# 北交所覆盖审计：主表补了 353 条，训练候选仍是 0 条

**执行日期：2026-10-28。** 零模型训练、零实验预算。本文只回答一件事：北交所在证券主表里到底有没有、算什么、能不能进训练。

## 结论

**北交所证券已进入主表（353 条），但一条都不能进训练候选，因为没有可用的历史行情。**

这两句话必须分开读。主表有条目 ≠ 覆盖完整；能查到代码 ≠ 有行情；有行情 ≠ 有标签。三者在本项目里是三个不同的核验层级，本文按层级分别列出，不合并成一个"已覆盖"。

| 层级 | 数量 | 状态 |
|---|---:|---|
| 证券代码在主表里 | 353 | 已核实（数据源直接返回） |
| 有本地行情文件 | 1 | 已核实（但字段不全，见下） |
| 能生成可用标签 | 0 | 已核实为零 |
| 进入训练拟合/评估 | 0 | 已核实 |
| 退市状态已知 | 0 | **未核实**（数据源不提供） |
| 历史代码映射已知 | 0 | **未核实** |

## 一、原先为什么是 0

不是"北交所没有股票"，是**数据源根本没返回**。

`reports/MARKET_INVENTORY.json` 原先的上游只有一个：baostock 的 `query_stock_basic()`。这个接口返回的 9,022 行里，代码前缀只有 `sh.` 和 `sz.` 两种，`bj.` 前缀一行都没有。`prepare_market_inventory.py::classify_security()` 当时也只认 `bj.` 前缀，两道限制叠在一起，北交所的计数就恒等于 0。

这个 0 属于本项目明令禁止的**覆盖范围静默缩小**：报告里写 `candidate_securities: 0`，读起来像"查过了，北交所没有证券"，实际是"没查北交所"。现在这条路径已改成显式的第二来源分支，抓不到就写 `status: not_captured`，不再以 0 冒充结论。

另外定位到一处连带的路由缺陷（本次未修改，`src/quant_stock/data.py` 另有任务在改）：`_baostock_code()` 把 `920001` 映射成 `sh.920001`。920 是北交所代码族，这个前缀是错的。

## 二、现在有多少

`data/market_inventory/securities.csv` 从 5,563 行变成 **5,917 行**：

| 交易所 | 行数 | 变化 |
|---|---:|---|
| SSE | 2,467 | 0 |
| SZSE | 3,097 | +1（见下） |
| **BSE** | **353** | **+353** |

**关于 SZSE 的 +1，不是我造成的，但必须说清。** 已有的 5,563 行逐行比对结果：**0 行丢失，0 行内容改动**（只有 `as_of` 一列从 2026-10-27 更新到 2026-10-28）。SZSE 多出来的那条是 `SZSE:302132`（中航成飞，302 创业板代码族）。它一直在 `data/stock_basic.csv` 里，HEAD 版的 `classify_security()` 也一直认 302 前缀——**是落盘的 `securities.csv` 落后于脚本**，上次生成用的是更早的版本，把 302132 留在了 `excluded.csv`。我用未改动的 HEAD 脚本在临时目录复跑，同样得到 SZSE 3,097，证实与本次改动无关。重新生成等于让数据追上了代码。

北交所 353 条的画像：

```
代码族        : 920 开头 353 / 353（本机 akshare 1.19.3 返回值）
上市日期      : 2020-07-27 .. 2026-10-23，无一缺失
证券简称      : 无重复
source_status : not_reported 353 / 353
out_date      : 全空
board         : BSE
本地行情文件  : 1 / 353
```

`listing_interval_state` 用的是新增的 `within_reported_interval_status_unreported`，不是 SSE/SZSE 用的 `within_reported_listing_interval`。差别在于：baostock 会告诉你 `status=0`（已退市），北交所这个接口只返回**当前上市公司名单**，没有状态字段。名字出现在当前名单里，不能反推它在审计日仍然上市，所以状态一栏留空、区间状态标注为"状态未报告"。

## 三、哪些核实过，哪些没核实

### 已核实

- **353 个代码、简称、上市日期**：来自 `ak.stock_info_bj_name_code()` 的一次完整抓取，原始响应按内容哈希存为 `data/market_inventory/sources/bse_stock_info_09dc76c6….csv`（sha256 `09dc76c6006b65a2f95b8b50e8e2b7286b52fe9151284cf1ca36cd2f0d4da4f8`），353 行 8 列，与主表逐条对应。
- **合并没有破坏既有行**：合并前旧表原样归档到 `data/market_inventory/snapshots/metadata/ef3762318eb5443821460a9c7c167e7f49377309df8a1285948bd06833f46a59/securities.csv`，字节数与 HEAD 提交完全一致（`git show HEAD:data/market_inventory/securities.csv` 的 sha256 就是同一串）。逐行比对 5,563 行，0 丢失、0 改动。
- **重复运行幂等**：连跑两次，`securities.csv` 的 sha256 都是 `428ff7f795d9c4c746dfbc9c2eb45f3409acce83fbfb5b3f27c143d532acf037`，字节级一致。`reports/MARKET_INVENTORY.json` 逐字段比对，两次运行**只有 `checked_at` 不同**（那是真实的运行时刻），其余 100% 相同。
- **北交所行情确实取不到**：baostock 对任何 `bj.*` 代码返回 `10004011 股票代码未标识sh或sz`；东方财富 `ak.stock_zh_a_hist` 对 `920001` / `830799` / `920002` 在本机全部 `ProxyError`。这是两条来源都失败的实测结果，不是"没试"。

### 未核实（**不能当作已知**）

- **退市状态 353 条全部未知。** 接口不提供。历史上有过北交所退市和转板（转科创板/创业板）的公司，它们**不在**这 353 条里——所以这 353 条是"当前名单"，不是"历史全集"。真实历史成员数 ≥ 353，具体多多少，未知。
- **历史代码映射 0 条已核实。** `historical_code_mapping_verified` 对全部 353 条为 `False`。本机实测这次返回的 353 个代码**全部是 920 开头**，4xx / 8xx 一个没有；classifier 认这些族，但数据源没回报。北交所存量证券从 43x/83x/87x 改成 920 的映射关系，本地无权威来源可核，**本文不给出任何数量或对应表**。
- **行情覆盖未知（对 352 条而言）。** 353 条里只有 `BSE:920002` 有本地 bar 文件（583 行，2024-05-30 .. 2026-10-26，东方财富，2026-10-27 抓取——早于代理故障）。剩下 352 条本地没有任何行情文件，历史行情是否存在、有多长，未知。
- **`BSE:920002` 的行情字段不全，已实测确认。** 它不是"有行情所以能训练"：
  - `tradestatus`、`is_st` **整列为空**，`raw_preclose` 列**不存在**；
  - `features.build_labels()` 里 `tradable &= tradestatus.fillna(0).eq(1)`，整列为空 → 全 False → **583 行里可用标签 0 个**（对照 `SZSE:000001` 是 2,862 个）；
  - 结果是：特征缓存里它有 523 行特征（`build_features` 对缺失 tradestatus 用 `fillna(1)`，与打标签的 `fillna(0)` 是两条相反方向的口径），但训练拟合/验证/评估集里 61 / 60 / 60 只证券**都不含它**；
  - 它唯一出现的地方是 `latest_predictions.csv` 的当日打分（1 行，研究观察），那是横截面打分，不是训练样本。
- **全 A 股覆盖是否完整：仍然未知。** `complete_all_a_coverage_verified` 保持 `false`。

## 四、北交所能不能进训练

**不能。理由是行情，不是代码识别。**

具体是三层缺口叠在一起，任何一层都足以拦住：

1. **352 / 353 没有本地行情**，无从训练；
2. 唯一有行情的 `BSE:920002` **没有任何可用标签**（缺 tradestatus），进不了拟合集和评估集；
3. 即使补上行情的成分，**退市状态和历史成员未知**，意味着任何"北交所历史横截面"都会带着幸存者偏差——这正是本项目从第一天起就拒绝的做法。

所以本文的主张只有一句：**北交所证券现在以"代码已知、状态未报告、行情未取得"的身份待在主表里，不进入任何训练候选。** 不能由这 353 条推出"北交所有 353 只可训练标的"，也不能推出"北交所已覆盖"。

`reports/MARKET_INVENTORY.json` 的 `limitations` 里已经写死这条：

> 北交所行情历史在 baostock 与东方财富两个来源下均未获取成功，因此北交所证券只进入主表，不进入任何训练候选。

## 五、我自己加的守卫

- `merge_inventory()` 合并后回查：只要发现已存在的 SSE/SZSE `security_key` 在新表里消失，直接 `RuntimeError` 中止，不落盘。宁可失败，不可静默缩小。
- `_bse_rows()` 抓取失败时退回最新一份**哈希校验通过**的快照；校验不过的快照跳过；两份都没有就记 `not_captured`，绝不以 0 充数。
- **归档只在内容真的变了时才写**（2026-10-28 补）。原先每次运行都无条件把旧表复制进 `snapshots/metadata/<sha256>/`，于是一次空跑也会留下一份和现表**字节相同**的"改变前快照"。事后看目录，这跟"表确实变过一次又变回来了"无法区分——正是那种看起来有证据、实际什么都没发生的东西。现在归档并进了原子写入：先序列化到临时文件，与现表比对字节，不同才归档，相同就什么都不留。测试 `test_rerun_after_bse_merge_is_byte_identical` 断言空跑**不产生**归档，`test_a_real_change_archives_the_table_it_replaces` 断言真改动**产生**归档且报告里的 `previous_securities_archived_to` 指向它。两条对旧实现都会失败。

  ⚠️ **磁盘上还留着一份修正前产生的噪声归档**：`snapshots/metadata/428ff7f7…/securities.csv`，它是 21:15 那次空跑归档的，内容与当前主表完全一致。保留未删是因为它属于既有文件，删不删由用户决定；**读审计时不要把它当成一次真实变更**。
- `qualify_bse_symbol()` 只接受 6 位以内纯数字，不做"取最后一段"的抢救——`920001.0` 那样处理会变成 `bj.000000`，测试里锁住了这个坑。

## 六、复现命令

```bash
# 重新抓取北交所名单并合并（需要网络）
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 .venv/Scripts/python.exe scripts/prepare_market_inventory.py --refresh-bse --as-of 2026-10-28

# 只回放已存快照，不联网（幂等，可用于核对）
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 .venv/Scripts/python.exe scripts/prepare_market_inventory.py --as-of 2026-10-28

# 只看结果
python -c "import json;d=json.load(open('reports/MARKET_INVENTORY.json',encoding='utf-8'));print([(e['exchange'],e['candidate_securities']) for e in d['exchanges']])"

# 测试
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 .venv/Scripts/python.exe -m pytest tests/ -q
```

核对锚点（任何人都能重算）：

```
data/market_inventory/securities.csv          sha256 428ff7f795d9c4c746dfbc9c2eb45f3409acce83fbfb5b3f27c143d532acf037
北交所来源快照（353 行）                       sha256 09dc76c6006b65a2f95b8b50e8e2b7286b52fe9151284cf1ca36cd2f0d4da4f8
合并前旧表（= HEAD 提交版本）                   sha256 ef3762318eb5443821460a9c7c167e7f49377309df8a1285948bd06833f46a59
BSE:920002 本地行情                           sha256 5f37dd84db0efb77ac7e59e82832278c1a8192c6924f3ab19466500e1e693408
```

## 相关文件

- `data/market_inventory/securities.csv` — 主表，5,917 行
- `data/market_inventory/sources/bse_stock_info_09dc76c6….csv` — 北交所原始响应快照
- `data/market_inventory/snapshots/metadata/ef376231….securities.csv` — 合并前旧表归档
- `reports/MARKET_INVENTORY.json` — 覆盖报告（`exchanges[]` 里 `exchange == "BSE"` 那一条的 `candidate_securities` 为 353；文件没有顶层 `BSE` 键）
- `scripts/prepare_market_inventory.py` — `classify_security` / `qualify_bse_symbol` / `prepare_bse_inventory` / `merge_inventory` / `_bse_rows` / `_atomic_csv`（带按内容比对的归档）
- `tests/test_market_inventory_bse.py` — 北交所代码族识别、合并不破坏既有行、幂等、快照篡改
