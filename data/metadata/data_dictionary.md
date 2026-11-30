# 数据字典（Data Dictionary）

项目 crypto-multifactor 阶段 0 产出的全部数据文件字段口径。做因子 / 回测时先查这张表，避免忘字段口径。

数据源：Binance USDT-M 永续（`data.binance.vision`）。日频 K 线 + funding 原生频率。

目录约定：
- `data/` 只放**输入**：`raw/`（原始月度 ZIP 解出的逐币表）、`interim/`（中间合并）、`processed/`（日频面板）、`metadata/`（元数据与本文档）
- `artifacts/` 放**可重跑的实验输出**：`stage0_data/`、`stage1_factor/`、`stage2_portfolio/`、`beta_management/`、`stage3_risk/`、`stage4_robustness/`

---

## 1. `data/metadata/symbol_metadata.csv`

一行一个合约，纯 USDT-M 永续 917 个（含已下架 settled 16 个）。

| 字段 | 类型 | 含义 |
|---|---|---|
| symbol | str | 合约名（全局唯一主键，如 BTCUSDT） |
| base_asset | str | 基础币（BTC） |
| quote_asset | str | 计价币，恒为 USDT |
| contract_type | str | 恒为 PERPETUAL（交割合约已剔除） |
| market_type | str | 恒为 USDT-M |
| onboard_date | str | 官方上线日，**全空**（Binance exchangeInfo 被封，拿不到，用 data_start 代） |
| delist_date | str | 官方下架日，**全空**（同上，用 data_end 代） |
| data_start | str | K 线首日（YYYY-MM-DD），即「可交易起点」 |
| data_end | str | **最后有成交（quote_volume>0）的 K 线日**，即「最后有效交易日」 |
| status_raw | str | 原始命名分类：`perpetual`（无 SETTLED 后缀）/ `settled`（SETTLED 后缀下架） |
| status_final | str | 二次分类：`trading` / `delisted` / `too_short`（见下方规则） |
| source | str | 恒为 Binance |
| has_kline | int | 1 = 有 K 线，0 = 无 |
| has_funding | int | 1 = 有 funding，0 = 无 |

**status_final 二次分类规则**（不信原始分类，按下述顺序判定，靠前的优先）：
- `invalid`：无 K 线（本数据集为 0 个）
- `too_short`：K 线 < 180 根（上市太晚未到成熟期；**优先于 delisted**，故多数 settled 占位币落在此）
- `delisted`：K 线 ≥ 180 根但 data_end 距今 > 30 天（停发 K 线 / 占位 K 线僵尸币；16 个 settled 里仅 1 个达标）
- `trading`：其余（K 线 ≥ 180 根且 data_end 距今 ≤ 30 天）

---

## 2. `data/raw/klines/{symbol}.csv` — K 线原始表（12 列，每币一个文件）

日频（1d）。落盘 12 列，保留 Binance 原始字段，主键 ts。

| 字段 | 类型 | 含义 |
|---|---|---|
| ts | int | 开盘时间戳（毫秒，= Binance open_time），主键 |
| open | float | 开盘价 |
| high | float | 最高价 |
| low | float | 最低价 |
| close | float | 收盘价 |
| volume | float | 成交量（基础币数量） |
| close_time | int | 收盘时间戳（毫秒），完整性校验用 |
| quote_volume | float | **USDT 成交额（精确）**，universe 排名依据 |
| count | int | 成交笔数，异常检测用 |
| taker_buy_volume | float | 主动买入量（v1.1 可选） |
| taker_buy_quote_volume | float | 主动买入成交额（v1.1 可选） |
| ignore | int | 忽略位，不用 |

关键口径：
- **成交额 = quote_volume**（Binance 自带精确值），**不用 close × volume 近似**。
- data_end 反推用「最后 quote_volume > 0 的 K 线」，因为下架/僵尸币会继续发占位 K 线（价格冻结、volume=0、quote_volume=0）。

---

## 3. `data/raw/funding/{symbol}.csv` — funding 原始表（4 列）

原生频率（8h / 4h / 1h，按实际 interval），每币一个文件。

| 字段 | 类型 | 含义 |
|---|---|---|
| calc_time | int | 结算时间戳（毫秒），主键 |
| funding_interval_hours | int | 结算周期（8 / 4 / 1） |
| last_funding_rate | float | 资金费率（**正 = 多付空**） |
| symbol | str | 合约名（对齐合约） |

关键口径：
- funding 正 = 多头付空头。Long-only 持仓跨结算点时：`funding_pnl = - funding_rate × 名义持仓`。
- 16 个 settled 币无 funding 文件（源站下架后删 funding 留 kline，已 curl 实锤 404），声明后接受。

---

## 4. `data/processed/klines_daily.csv` — 日线主表（8 列，单文件）

由 `build_processed_single.py` 把 917 个每币 processed 文件合成一张。一行 = 一根日 K × 一个 symbol。共 625,200 行 × 904 币（13 个 settled 币占位 K 线被清洗后无数据行，不出现）。

| 字段 | 类型 | 含义 |
|---|---|---|
| ts | int | 开盘时间戳（毫秒），主键之一 |
| symbol | str | 合约名（主键之一） |
| open / high / low / close | float | 开高低收 |
| volume | float | 成交量（基础币数量） |
| quote_volume | float | USDT 成交额（精确） |

---

## 5. `data/interim/funding_raw.csv` — funding 原始合并（4 列，单文件）

由 `build_processed_single.py` 把 raw/funding 的 901 个每币文件合成一张。共 2,844,048 行 × 901 币。字段同 §3（calc_time / funding_interval_hours / last_funding_rate / symbol）。

---

## 6. `data/processed/funding_daily.csv` — funding 日频聚合（7 列）

由 `build_funding_daily.py` 从 raw funding 按 UTC 日界聚合。一行 = 一个 symbol × 一天。共 646,587 行 × 901 币，覆盖 2020-01-01 ~ 2026-10-31（82 个月）。

| 字段 | 类型 | 含义 |
|---|---|---|
| ts | int | 日期（UTC 日界时间戳，毫秒） |
| symbol | str | 合约名 |
| funding_sum_1d | float | 当日 funding_rate 求和 |
| funding_count | int | 当日 funding 条数 |
| funding_interval_mode | int | 当日众数结算周期（8 / 4 / 1） |
| funding_missing_flag | int | 1 = 当日应结算次数没凑齐（如 8h 币应 3 次只 2 次）；首末日不误判 |
| funding_z_30d | float | 30 日滚动 z-score（样本 < 30 天或波动为 0 时留 NaN） |

---

## 7. `artifacts/stage0_data/universe/monthly_universe.csv` — 月度动态交易池（14 列）

point-in-time，一行 = 一个候选币 × 一个观察月。共 20344 条（含不合格留痕记录）。

| 字段 | 类型 | 含义 |
|---|---|---|
| month | str | 生效月（YYYY-MM，实际交易月） |
| asof_date | str | 构造日（上月月末，如 2020-08-31） |
| symbol | str | 合约名 |
| base_asset | str | 基础币 |
| days_since_start | int | 截至 asof_date 已上市日历天数 |
| avg_quote_volume_30d | float | 近 30 日 USDT 成交额均值（排名依据） |
| volume_rank_30d | int | 按 30 日成交额排名（1 = 最活跃） |
| missing_rate_30d | float | 近 30 日 K 线缺失率（1 − 实际根数/30） |
| funding_missing_rate_30d | float | 近 30 日 funding 缺失率 |
| eligible_flag | int | 1 = 合格候选，0 = 不合格 |
| universe_flag | int | 1 = 纳入当月交易池，0 = 不纳入 |
| exclude_reason | str | 剔除原因：`too_short` / `high_missing` / `zero_volume`（合格为空） |
| data_start | str | K 线首日 |
| onboard_date | str | 官方上线日（全空，同 metadata） |

**两层判定**（合格 ≠ 进池）：
- `eligible_flag = 0`：不合格，但仍留一行 + `exclude_reason`（方便事后查「这币为什么没进池」）。
- `universe_flag = 1`：合格且成交额排名进 Top30（或 M_t < 30 时全部纳入）。

**成熟期口径（off-by-one 说明）**：准入用「180 根日 K」（K 线根数）；`days_since_start` 是「日历天数」= 根数 − 1（无缺 K 时，因为首根算第 1 根）。故 180 根 = `days_since_start ≥ 179`。两者差 1 是「根数 vs 日期差」的固有差异，非 bug。

---

## 8. funding 缺失处理规则（固定口径，阶段 1 因子必须遵守）

| 情况 | 处理 |
|---|---|
| 有 K 线但无 funding | funding 因子记缺失，**不填 0**（0 会被当成「真实 0 费率」） |
| 单日无 funding 记录 | 该日 funding 收益不计，不虚构 |
| funding 因子使用时序 | **至少滞后一日**（第 t 日收盘后生成信号，只用 t 日收盘前已结算 funding，t+1 开盘成交） |
| funding 缺失率高 | 该币不进入 funding 因子计算，或直接剔除 |
| 16 个 settled 无 funding | 15 个 K 线 < 180 根（too_short）进不了成熟池；仅 TLM（265 根）达成熟但已 delisted（data_end 距今 > 30 天），point-in-time 自然截止，不影响主回测 |

---

## 9. 无未来函数（防前视）声明

- universe 用 `data_start` 截断：只在「K 线首日」之后才可能入池。
- 成交额排名只用 asof_date 前 30 日 quote_volume。
- 上市天数 days_since_start 截至 asof_date。
- data_end 之后不入池（point-in-time 收缩）。
- 自动验证：`scripts/verify_no_lookahead.py`（抽查元数据一致性 + 重算 30 日均额 vs 表内值）。
