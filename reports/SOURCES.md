# 实现来源与适用范围

2026-10-27 核查。本项目优先借鉴可靠的开源方案，保留来源；公开配置在本项目重新验证。

- Microsoft Qlib，MIT：[代码与许可证](https://github.com/microsoft/qlib)。参考 Alpha158 价量特征类别、时间切分、验证集早停与控制换手的研究思路，没有直接复制历史收益或统一涨跌停阈值。
- [Qlib LightGBM 配置](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml)：历史模型参数作为参考，未直接搬用标签标准化、正则系数或旧费率。
- [LightGBM 参数文档](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html)：行采样需要正采样频率，模型使用验证段早停、固定随机种子。
- [scikit-learn 时间切分](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)：按时间评估；本项目按证券面板交易日期分组并按标签结束日隔离。
- [Alphalens](https://github.com/quantopian/alphalens)：借鉴 Rank IC、五组未来收益和换手的评估方式，未安装或复制其代码。

交易限制采用日线研究近似，以下交易所来源用于核查日期化常见规则：

- [上交所 2026 交易规则发布通知](https://www.sse.com.cn/lawandrules/sselawsrules2025/fund/trading/c/c_20260424_10817739.shtml)：2026-07-06 生效，暂缓条文须另核对。
- [上交所技术实施指南](https://www.sse.com.cn/services/tradingtech/development/c/10816505/files/8006a51174524e7cae832568b5e726a6.pdf)：主板风险警示股票涨跌幅从 5% 调整至 10%。
- [深交所 2026 交易规则](https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf)：主板/创业板幅度、申报数量及生效日。
- [创业板改革交易说明](https://www.szse.cn/aboutus/trends/conference/t20200821_580925.html)：2020-08-24 实施相关改革后的涨跌幅。
- [上交所科创板投教](https://edu.sse.com.cn/tib/qa/c/4866268.shtml)：20% 幅度与 200 股起的数量规则；实现使用 200 股整数倍作更保守子集。

当前固定历史队列主要为深市成熟股票。新股、复牌特殊情形、退市回收、北交所规则、盘口排队和公司行动现金账未得到完整建模。模型可用于研究比较，不能称作券商撮合或完整实盘风控。综合基点费率与滑点是冻结的研究假设，不是当前每类证券的精确法定费率。

行情来源为 BaoStock；软件开源许可不等于取得任意商用或转发行情的授权。本期只在本机保存研究数据。
