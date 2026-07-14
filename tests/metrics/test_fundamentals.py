from stock_bot.metrics.fundamentals import summarize_fundamentals


def test_summarize_full_record():
    info = {
        "trailingPE": 25.0,
        "forwardPE": 22.0,
        "priceToSalesTrailing12Months": 6.0,
        "enterpriseToEbitda": 18.0,
        "trailingPegRatio": 1.8,
        "profitMargins": 0.24,
        "grossMargins": 0.45,
        "returnOnEquity": 0.35,
        "debtToEquity": 120.0,
        "revenueGrowth": 0.08,
        "earningsGrowth": 0.12,
        "freeCashflow": 80e9,
        "marketCap": 2.0e12,
        "dividendYield": 0.55,
    }
    out = summarize_fundamentals(info)
    assert out["valuation"]["earnings_yield_pct"] == 4.0
    assert out["valuation"]["fcf_yield_pct"] == 4.0
    assert out["quality"]["profit_margin_pct"] == 24.0
    assert out["growth"]["revenue_growth_pct"] == 8.0
    assert out["market_cap_billions"] == 2000.0


def test_summarize_handles_missing_fields():
    out = summarize_fundamentals({})
    assert out["valuation"]["trailing_pe"] is None
    assert out["valuation"]["earnings_yield_pct"] is None
    assert out["market_cap_billions"] is None
