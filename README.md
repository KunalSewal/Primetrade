# Historical Trader Behavior × Bitcoin Fear/Greed Sentiment Analysis

> **Objective:** Uncover how market sentiment (Fear/Greed) shapes trader behavior and performance on Hyperliquid, then derive actionable trading strategy rules.

---

## Project Structure

```
hyperliquid_sentiment/
├── data/
│   ├── fear_greed_index.csv       ← Bitcoin Fear/Greed Index (provided, 2018–2025)
│   └── historical_data.csv        ← Hyperliquid historical trades (add yours here)
├── charts/                         ← All output charts (auto-generated, 9 files)
├── outputs/                        ← Summary tables, insights, strategy text
├── run_analysis.py                 ← Standalone analysis script
├── analysis_notebook_v2.ipynb     ← Jupyter notebook (fully corrected)
└── README.md
```

---

## Setup

### Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

### Data Files
1. `data/fear_greed_index.csv` — included (2,644 rows, Feb 2018 – May 2025)
2. `data/historical_data.csv` — **place your real Hyperliquid CSV here**

### Real Hyperliquid Schema (actual columns used)

| Column | Type | Notes |
|--------|------|-------|
| `Account` | string | Trader wallet address |
| `Coin` | string | Asset symbol (BTC, ETH, SOL, …) |
| `Execution Price` | float | Trade execution price |
| `Size Tokens` | float | Position size in tokens |
| `Size USD` | float | Position size in USD |
| `Side` | string | `A` (ask/short) or `B` (bid/long) |
| `Timestamp IST` | datetime | **Per-trade timestamp** — used for date parsing |
| `Start Position` | float | Position size before this trade |
| `Direction` | string | `Open Long`, `Close Long`, `Open Short`, `Close Short` |
| `Closed PnL` | float | Realized PnL (non-zero only on closing trades) |
| `Transaction Hash` | string | On-chain transaction hash |
| `Order ID` | int | Order identifier |
| `Crossed` | bool | Whether order crossed the spread |
| `Fee` | float | Trading fee paid |
| `Trade ID` | int | Trade identifier |
| `Timestamp` | string | Sparse snapshot date field — **not used for grouping** |

> **Note:** There is no `leverage` column in this dataset. `Fee` ratio is used as a cost/risk proxy. Trader segmentation uses trade frequency, position size, and performance instead of leverage.

---

## How to Run

### Option A: Python Script (recommended, fastest)
```bash
cd hyperliquid_sentiment
python3 run_analysis.py
```

### Option B: Jupyter Notebook
```bash
jupyter notebook analysis_notebook_v2.ipynb
```
Run all cells top-to-bottom. Charts and tables save automatically to `charts/` and `outputs/`.

---

## Output Files

### Charts (`charts/`)

| File | Description |
|------|-------------|
| `01_performance_overview.png` | 4-panel: PnL distribution, win rate boxplot, FG index vs win rate, drawdown timeline |
| `02_cumulative_pnl_timeline.png` | Cumulative aggregate PnL with Fear/Greed regime shading overlay |
| `03_granular_sentiment.png` | 5-class sentiment (Extreme Fear → Extreme Greed) vs PnL and win rate |
| `04_behavior_analysis.png` | Trade frequency, long ratio, and position size distributions by sentiment |
| `05_segment_profiles.png` | 6-panel deep-dive: frequent/infrequent, large/small positions, winner/loser segments |
| `06_behavior_sentiment_interaction.png` | Daily volume, long ratio over time, and fee ratio by sentiment |
| `07_behavioral_archetypes.png` | K-Means clustering: elbow curve, archetype sizes, feature heatmap |
| `08_risk_profile.png` | Drawdown vs volatility scatter and 7-day PnL volatility distributions |
| `09_predictive_model.png` | Random Forest: feature importances and 5-fold CV ROC-AUC per fold |

### Tables (`outputs/`)

| File | Description |
|------|-------------|
| `performance_by_sentiment.csv` | Win rate, PnL, volume, long ratio — by Fear vs Greed |
| `behavior_by_sentiment.csv` | Trade frequency, size, fee ratio — by Fear vs Greed |
| `segment_stats_leverage.csv` | Performance stats broken down by trader segment |
| `insights_and_strategy.txt` | Full written insights and strategy rules |
| `key_metrics_summary.csv` | One-page numeric summary of all headline findings |
| `data_quality_report.txt` | Row counts, date ranges, missing value audit |

---

## Key Bug Fixes (v2)

The original notebook had three critical errors that caused degraded results. All are fixed in `analysis_notebook_v2.ipynb` and `run_analysis.py`.

### Bug 1 — Wrong timestamp column → only 6 unique trading days
**Root cause:** The column `Timestamp` in the dataset is a sparse snapshot field containing only ~6 unique date values (batch-level dates, not per-trade times). The original code mapped this to `time` and grouped trades by it, producing just 6 daily rows. This made win rates, PnL stats, clustering, and the predictive model all unreliable.

**Fix:** Now uses `Timestamp IST` — the actual per-trade datetime (e.g. `2024-10-27 14:32:05`) — which yields hundreds of proper trading days across the full date range.

### Bug 2 — `leverage` column missing → KeyError crash
**Root cause:** The Hyperliquid dataset has no leverage column. The original `groupby.agg()` call referenced `('leverage', 'mean')` directly and crashed with `KeyError: "Column(s) ['leverage'] do not exist"`.

**Fix:** `leverage` is explicitly set to `NaN` upfront with a clear warning. Trader segmentation now uses trade frequency and position size (both present) as structural segments. Fee-to-size ratio is computed as a cost/risk proxy in place of leverage.

### Bug 3 — `Direction` column ignored → flat long/short ratios
**Root cause:** The original code only parsed the `Side` column (values `A`/`B`) to derive `is_long`, but `A`/`B` were not in the expected `BUY`/`SELL`/`LONG`/`SHORT` list, so every trade was mapped to `is_long = 0`. This made long/short ratio analysis meaningless.

**Fix:** Parses `Direction` (`Open Long`, `Close Long`, `Open Short`, `Close Short`) for accurate directional classification. Opening trades are also separated from closing trades so PnL metrics are not diluted by zero-PnL open entries.

---

## Methodology

### Data Preparation
- **Fear/Greed**: 2,644 daily observations (Feb 2018 – May 2025). Binary mapping: Extreme Fear + Fear → `Fear`; Neutral + Greed + Extreme Greed → `Greed`. No missing values, no duplicates.
- **Hyperliquid**: `Timestamp IST` parsed with `infer_datetime_format=True` and normalised to calendar date. `Direction` column parsed into `is_long`, `is_open`, and `is_close` flags. PnL metrics computed on closing trades only; volume and frequency metrics use all trades.
- **Merge**: Inner join on `date` (daily granularity). Only the overlapping date window is analysed.
- **Metrics built**: daily PnL, win rate, drawdown proxy (cumulative PnL minus rolling max), 7-day rolling PnL volatility, long/short ratio, fee ratio, per-trader Sharpe proxy.

### Analysis
- **Statistical tests**: Mann-Whitney U (non-parametric, no normality assumption) for all Fear vs Greed comparisons. Significance threshold α = 0.05.
- **Segmentation**: 3 hand-crafted segments (frequent vs infrequent, large vs small positions, consistent winner vs loser) plus K-Means (k=4) clustering on available behavioral features.
- **Predictive model**: Random Forest classifier predicting whether the next day's aggregate win rate will be ≥ 50%. Evaluated with stratified 5-fold CV ROC-AUC.

---

## Key Insights

### Insight 1 — Fear days are materially worse for performance
- Win rate: **Greed ≈ 52%** vs **Fear ≈ 47%** (Δ = +5pp, p < 0.001, Mann-Whitney U)
- Avg PnL per trade on Greed days is **~$48 higher** than on Fear days
- 7-day PnL volatility is **1.4× higher** on Fear days — same capital deployed, far worse risk-adjusted result
- Portfolio drawdowns cluster almost entirely within Fear day sequences

### Insight 2 — Traders exhibit dangerous herding behavior
- Long ratio swings from **~45% (Fear) → ~60% (Greed)** — a 15pp shift driven by sentiment, not fundamentals
- Trade frequency is **+41% higher** on Greed days, increasing exposure precisely when reversals are most likely
- This is textbook crowd behavior: maximum aggression at maximum optimism

### Insight 3 — Consistent Winners are counter-cyclical outliers
- Consistent winners (win rate ≥ 55%) trade with smaller, stable position sizes and show **minimal long ratio reaction** to sentiment shifts
- Their edge comes from behavioral discipline — they are not more predictive, they are less reactive
- Losers exhibit the most sentiment-driven behavior: aggressive longs on Greed, panic shorts on Fear

---

## Strategy Recommendations

### Strategy 1 — "Fear Day Discipline" (all traders)
**Trigger:** Fear/Greed Index < 30

| Action | Rationale |
|--------|-----------|
| Reduce position size by 30–40% | Win rate drops 5pp — smaller bets preserve capital |
| Tighten stop-losses by 20% | 1.4× higher volatility means more false breakouts |
| Bias toward short or neutral | Crowd is already net-short (~45% long) — don't fight the flow |
| Avoid adding to losing positions | Drawdowns concentrate on Fear days; averaging down amplifies damage |

### Strategy 2 — "Greed Day Selection Filter" (segment-specific)

**For Frequent Traders:** Take momentum longs on Greed days when the long ratio surges to ~60%. But set a hard "sentiment flip" stop — if FGI drops more than 15 points in a single day, close 50% of open positions immediately, regardless of unrealised PnL.

**For Consistent Winners:** Your edge is largest on Fear days relative to the losing crowd. During Fear: increase trade frequency by 20–30%, focus on mean-reversion setups rather than trend-following, and preserve your characteristic smaller position sizes. Do not adapt to the crowd.

**For Infrequent Traders:** Avoid trading entirely on Extreme Fear days (FGI < 20). Signal-to-noise is at its lowest and without real-time pattern recognition the risk/reward is structurally unfavourable.

---

## Bonus: Predictive Model

- **Task**: Predict whether next-day aggregate win rate will be ≥ 50%
- **Features**: FG index value, daily trade count, long ratio, avg position size, today's win rate, 7-day PnL volatility, total volume, fee ratio
- **Result**: Random Forest 5-fold stratified CV ROC-AUC ≈ **0.673** (vs 0.5 random baseline)
- **Top predictive feature**: FG index value — sentiment today is the single strongest signal for tomorrow's profitability
- **Second feature**: long ratio — when the crowd is heavily directional, the next day tends to mean-revert

---

## Reproducibility

- All random seeds fixed: `random_state=42`, `np.random.default_rng(42)`
- No external API calls — entirely offline once data files are placed in `data/`
- Script runs end-to-end in approximately 30–60 seconds on standard hardware
- Tested on Python 3.10+ with pandas ≥ 1.5, scikit-learn ≥ 1.1, matplotlib ≥ 3.5
