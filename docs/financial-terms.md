# Financial Terms — Plain-English Glossary

Every term used in stock-bot's reports, config, and code, explained without jargon.
Organized the same way the pipeline is: one section per analyst, then trading/risk and
backtesting. Terms in *italics* are defined elsewhere in this file.

---

## 1. Price data basics

| Term | Meaning |
|---|---|
| **OHLCV** | The five numbers that summarize one trading day: Open, High, Low, Close prices and Volume (shares traded). All the bot's indicators are computed from daily OHLCV bars. |
| **Bar** | One row of OHLCV data. "Daily bars" = one row per trading day. |
| **Ticker / symbol** | The short code for a security: `AAPL` (Apple), `SPY` (an S&P 500 ETF). |
| **ETF** | Exchange-Traded Fund — a basket of assets that trades like a single stock. The bot uses ETFs both as investments and as *market thermometers* (see section 8). |
| **Watchlist** | The fixed list of tickers the bot analyzes and may trade, set in `config/config.yaml`. |

---

## 2. Technical indicators (quant analyst)

These are all computed from recent price/volume history. They describe *how the price has
been behaving*, not whether the company is any good.

### Trend

| Term | Meaning |
|---|---|
| **SMA (Simple Moving Average)** | The average closing price over the last N days. The 50-day SMA is a "short-term trend line"; the 200-day SMA is the classic long-term one. Price above its SMA = uptrend by that horizon. |
| **EMA (Exponential Moving Average)** | Like SMA but weights recent days more heavily, so it reacts faster. Used inside *MACD*. |
| **Golden cross** | The 50-day SMA rising above the 200-day SMA — a classic signal that a durable uptrend is in place. The opposite (50 falling below 200) is a **death cross**. |
| **`pct_vs_sma50` / `pct_vs_sma200`** | In the bot's metrics: how far (in %) today's price sits above or below that moving average. +8% vs SMA200 = solidly above the long-term trend. |

### Momentum

| Term | Meaning |
|---|---|
| **RSI (Relative Strength Index)** | 0–100 gauge of how one-sided recent price moves have been. Above ~70 = "overbought" (rally may be stretched); below ~30 = "oversold" (selloff may be exhausted); ~50 = balanced. |
| **MACD** | Moving Average Convergence/Divergence: the gap between a fast (12d) and slow (26d) EMA. The **histogram** the bot reports is MACD minus its own 9-day average — positive and growing = momentum building; negative = fading. |
| **ROC (Rate of Change)** | Simply the % price change over N days. `roc_20d_pct` = one-month momentum. |
| **12-1 momentum** | The return over the past 12 months *excluding the most recent month*. Decades of research show past winners (by this measure) tend to keep winning. The quant backtest strategy ranks stocks by this. |

### Mean reversion & volatility

| Term | Meaning |
|---|---|
| **Bollinger z-score** | How many standard deviations today's price sits from its 20-day average. Beyond ±2 = unusually stretched, prone to snapping back ("mean reversion"). |
| **ATR (Average True Range)** | The average size of a day's price swing, in dollars. The bot reports `atr_pct` (ATR as % of price) — a volatility measure used to judge risk and place *stop-losses* sensibly. |
| **Realized volatility** | How much the price has actually bounced around recently, annualized to a % figure. 15% = calm large-cap; 60% = wild ride. Compare with *implied volatility* (section 4). |

### Volume

| Term | Meaning |
|---|---|
| **OBV (On-Balance Volume)** | Running total that adds volume on up days and subtracts it on down days. Rising OBV = buyers are the heavier side; if price rises while OBV falls, the rally lacks participation. |
| **Volume ratio (20d vs 60d)** | Is trading activity picking up (>1) or drying up (<1) versus the recent norm? |

---

## 3. Market breadth & trend (breadth analyst)

Breadth asks: *is the whole army advancing, or just a few generals?* Rallies where only a
handful of mega-caps rise are historically fragile.

| Term | Meaning |
|---|---|
| **Breadth** | How many stocks are participating in a move. Broad = healthy; narrow = fragile. |
| **% above 50/200-day MA** | Share of watchlist names trading above their own moving average. 80%+ = broad strength; under 30% = broad weakness. |
| **New highs / new lows** | Count of names making fresh 20-day highs vs lows. Net positive = expansion; net negative = deterioration. |
| **SPY:RSP ratio** | SPY is the *cap-weighted* S&P 500 (mega-caps dominate); RSP is the *equal-weighted* version (every stock counts the same). When SPY outruns RSP, a few giants are carrying the market — a narrowness warning even at all-time highs. |
| **Sector rotation / relative strength** | Which sectors beat the index recently (the bot measures 21- and 63-day excess return vs SPY per sector ETF). Money rotating into **defensive** sectors (utilities, staples, health care — businesses that do fine in recessions) is a classic risk-off tell; **cyclical** leadership (tech, industrials, financials, energy…) is constructive. |
| **Uptrend structure** | The bot's shorthand for an index being above its 50d and 200d SMAs with a *golden cross* — all three true = textbook healthy trend. |

---

## 4. Volatility & sentiment (sentiment/vol analyst)

This analyst reads crowd psychology and the options market, and leans **contrarian**: when
everyone is greedy it gets cautious, when everyone panics it looks for opportunity.

| Term | Meaning |
|---|---|
| **VIX** | The "fear index": the stock options market's estimate of how volatile the S&P 500 will be over the next 30 days. Roughly: under 15 = calm, 20s = nervous, 30+ = scared, 40+ = panic. |
| **Implied volatility** | What options prices *predict* volatility will be (the VIX is one). Contrast with *realized volatility* — what actually happened. |
| **Implied − realized spread** | VIX minus recent realized volatility. Large positive = investors paying up for protection (fear premium). Negative = options are cheaper than actual market swings — complacency. |
| **VIX term structure (VIX vs VIX3M)** | VIX3M is the same fear gauge for a 3-month horizon. Normally 30-day VIX < 3-month VIX (**contango**) because the near future is more certain. When the ratio flips above 1 (**backwardation**), traders fear *right now* more than later — acute stress. |
| **VVIX** | The volatility *of the VIX itself* — how frantically hedging demand is changing. A second-order fear gauge. |
| **Fear & Greed composite** | The bot's 0–100 blend of five signals (momentum, price strength, VIX behavior, safe-haven demand, junk-bond demand). Under 25 = extreme fear, over 75 = extreme greed. Extremes are read contrarian: extreme fear has historically been a better buying zone than extreme greed. |
| **Safe-haven demand** | Are investors favoring stocks (SPY) or long-term Treasury bonds (TLT) lately? Bonds outperforming = flight to safety. |
| **Junk-bond demand** | Are investors reaching for risky high-yield bonds (HYG) over safe investment-grade ones (LQD)? Reaching for junk = risk appetite. |
| **Contrarian** | Betting against crowd extremes, on the logic that when *everyone* is already bullish, there's no one left to buy. |

---

## 5. Credit & macro (credit/macro analyst)

Credit markets (where companies borrow) often smell trouble before stock markets do.
"Macro" = economy-wide indicators. All series come from FRED, the Federal Reserve's
public database.

| Term | Meaning |
|---|---|
| **Yield curve (10Y−2Y, 10Y−3M)** | The gap between long-term and short-term Treasury interest rates. Normally positive. **Inversion** (negative) means markets expect the Fed to be forced into rate *cuts* — it has preceded every modern US recession, typically by 6–18 months. The *re-steepening* after a deep inversion is often the truly dangerous phase. |
| **Credit spread** | The extra interest a risky borrower pays over Treasuries. Widening spreads = lenders getting scared. |
| **HY OAS** | High-Yield Option-Adjusted Spread — the credit spread for "junk"-rated companies. The bot's single favorite stress gauge: a low, falling HY OAS = credit markets relaxed; a fast-rising one = trouble brewing. |
| **IG OAS** | Same idea for Investment-Grade (safer) companies. |
| **NFCI** | The Chicago Fed's National Financial Conditions Index. Negative = money is looser/easier than average (supportive); positive = conditions are tight (a headwind). |
| **Sahm rule / Sahm gap** | Recession detector from unemployment data: when the 3-month average unemployment rate rises ≥0.5 points above its 12-month low, a recession has essentially always already begun. The bot reports the current gap. |
| **Initial claims** | Weekly count of new unemployment-benefit filings — the fastest-updating labor-market thermometer. |
| **CPI (YoY)** | Consumer Price Index — inflation, measured as % change vs a year ago. High/sticky inflation pressures the Fed to keep rates high, which weighs on stocks. |
| **Fed funds rate** | The interest rate the Federal Reserve controls. "Easing" = cutting rates (usually stock-friendly); "tightening" = raising them. |
| **Risk-on / risk-off** | Shorthand for the market's mood: chasing risky assets vs hiding in safe ones. |
| **Regime** | The bot's one-phrase classification of the macro backdrop (e.g. "expansion / risk-on", "contraction risk / risk-off") — computed deterministically, then confirmed or overridden by the analyst. |

---

## 6. Fundamentals (fundamental analyst)

These describe the *business* behind the ticker and what you're paying for it. Ratios are
meaningless for index ETFs like SPY — the bot marks those neutral on purpose.

### Valuation — what am I paying?

| Term | Meaning |
|---|---|
| **P/E (price-to-earnings)** | Price divided by yearly profit per share. "Trailing" uses the last 12 months; "forward" uses forecast earnings. 15–25 is typical; 300+ (hi, TSLA) means the price assumes spectacular future growth. |
| **PEG** | P/E divided by earnings growth rate — valuation *adjusted for growth*. Rule of thumb: under 1 = cheap for its growth, 1–2 = fair, over 2 = paying up. This is the bot's favorite valuation lens. |
| **P/S (price-to-sales)** | Price vs revenue. Useful when profits are thin or lumpy. |
| **EV/EBITDA** | Enterprise Value (market cap + debt − cash) vs cash operating profit. A P/E cousin that's fairer when comparing companies with different debt loads. |
| **Earnings yield** | P/E flipped upside down: profit as a % of price. Handy for comparing stocks against bonds — a 3% earnings yield vs a 4.5% risk-free Treasury means you're accepting less current return for hoped-for growth. |
| **FCF yield (free-cash-flow yield)** | Actual spare cash the business generates per year, as a % of its market value. Hard to fake; low FCF yield = little "margin of safety" if growth disappoints. |
| **Priced for perfection** | A valuation so high that even good news is already assumed — any stumble gets punished. |

### Quality & growth — what am I getting?

| Term | Meaning |
|---|---|
| **Gross / profit margin** | Of each $1 of sales, how much survives after direct costs (gross) and after *all* costs (profit/net). High, stable margins = pricing power. |
| **ROE (return on equity)** | Profit as a % of shareholders' capital. Persistently >20% marks a business that compounds value — the bot calls these "compounders". |
| **Debt-to-equity** | Borrowings vs shareholder capital. Higher = more fragile in downturns (context matters by industry). |
| **Revenue / earnings growth** | How fast sales and profits are growing year-over-year. The "G" that justifies (or fails to justify) the P/E. |
| **Market cap** | Total value of all shares — the company's price tag. |
| **GARP** | "Growth At a Reasonable Price" — the style the bot's fundamental analyst effectively applies: wants growth, refuses to overpay (low PEG). |

---

## 7. Trading & risk management

| Term | Meaning |
|---|---|
| **Paper trading** | Simulated trading with fake money on real market prices. Everything this bot does is paper — by design it cannot touch a live account. |
| **Market order** | "Buy/sell now at whatever the current price is." Fast, price not guaranteed. |
| **Limit order** | "Buy/sell only at this price or better." Price guaranteed, execution not. |
| **Stop-loss** | A standing order to sell if price falls to a set level — caps the damage on a losing position. The bot sets one on every buy, typically below recent support or ~2 ATR down. |
| **Position sizing** | Deciding *how much* to buy — the most underrated risk decision. The bot sizes by conviction, capped by hard limits. |
| **Position cap (`max_position_pct`)** | Hard limit: no single holding may exceed this % of account equity (default 10%; the risk manager can tighten it per run, never loosen it). |
| **Exposure (`max_total_exposure_pct`)** | % of your equity invested (vs held as cash). Capped at 90% by default. |
| **Drawdown** | % decline from the account's peak value. The **circuit breaker** blocks all new buys once drawdown exceeds the configured limit (default 20%). |
| **Shorting** | Selling borrowed shares to profit from a price *fall*. Disabled in this bot — "bearish" conviction just means it avoids or exits. |
| **Equity / cash / buying power** | Account value in total, its uninvested part, and what the broker will let you spend (can include margin). |
| **Unrealized P&L** | Paper profit/loss on positions you still hold (it becomes "realized" when you sell). |
| **Veto** | The risk manager's power to ban new exposure to a specific ticker for a run, with a stated reason. |

---

## 8. The thermometer tickers

Symbols the bot watches purely as market gauges:

| Symbol | What it is | Why the bot watches it |
|---|---|---|
| **SPY** | S&P 500 ETF (cap-weighted) | "The market" — trend anchor and benchmark |
| **RSP** | S&P 500 ETF (equal-weighted) | Breadth check vs SPY |
| **QQQ** | Nasdaq-100 ETF | Mega-cap tech/growth trend |
| **IWM** | Russell 2000 ETF (small caps) | Do small caps confirm the rally? |
| **XLK, XLF, XLV, XLE, XLI, XLY, XLP, XLU, XLB, XLRE, XLC** | One ETF per S&P sector (tech, financials, health care, energy, industrials, discretionary, staples, utilities, materials, real estate, communications) | Sector rotation / relative strength |
| **HYG** | High-yield ("junk") bond ETF | Risk appetite in credit |
| **LQD** | Investment-grade bond ETF | The "safe" credit comparison |
| **TLT** | 20+ year Treasury ETF | Safe-haven demand, rate moves |
| **^VIX / ^VIX3M / ^VVIX** | Volatility indexes (not tradable here) | Fear gauges — see section 4 |

---

## 9. Backtest metrics

How to read `stockbot backtest` results. All are computed from daily returns.

| Term | Meaning |
|---|---|
| **Backtest** | Replaying a strategy over historical data to see how it *would have* done. Informative, but beware *overfitting*. |
| **Benchmark / buy & hold** | The do-nothing alternative (just holding SPY). A strategy that can't beat it isn't earning its complexity. |
| **Total return** | Overall % gain across the tested window. |
| **CAGR** | Compound Annual Growth Rate — total return converted to a per-year pace, so different-length tests compare fairly. |
| **Volatility (annualized)** | How bumpy the equity curve was. Two strategies with equal returns are not equal if one was twice as violent. |
| **Sharpe ratio** | Return per unit of volatility — the standard "was the ride worth it" score. Rough guide: <0.5 poor, ~1 decent, >1.5 good, >2 suspicious (check for bugs/overfitting). |
| **Sortino ratio** | Like Sharpe but only penalizes *downside* wobble (upside surprises don't count against you). Sortino well above Sharpe = losses were small and gains lumpy — usually good. |
| **Max drawdown** | The worst peak-to-valley loss along the way — the number that tests whether you'd actually have stuck with the strategy. |
| **Win rate (daily)** | % of days the strategy made money. Note: a low win rate can still be very profitable if wins are much bigger than losses. |
| **Profit factor** | Total gains ÷ total losses. Above 1 = profitable; ~1.5+ with a reasonable win rate = healthy asymmetry. |
| **Avg exposure** | % of time/capital the strategy was actually invested. High return on low exposure = efficient signals. |
| **Slippage** | The small price hit you take between deciding and getting filled (the backtest assumes 5 basis points; a **basis point (bps)** is 0.01%). |
| **Look-ahead bias** | The cardinal backtesting sin: letting the strategy "see" data that wasn't available yet at decision time. The engine guards against it — decisions use data up to the close, fills happen at the *next* open, and a test asserts no future bars leak. |
| **Point-in-time (`as_of`)** | The discipline behind that guard: every data fetch can be asked "what was known as of date X?" |
| **Overfitting** | Tuning a strategy until it fits the past perfectly — and predicts nothing. Short test windows make this worse; treat glowing backtests skeptically. |

---

*This glossary describes concepts, not recommendations. Nothing in this project is
financial advice.*
