"""Shape raw fundamental fields into the summary the fundamental analyst reads."""


def _pct(value: float | None) -> float | None:
    return round(value * 100, 1) if value is not None else None


def summarize_fundamentals(info: dict) -> dict:
    """Normalize a data/fundamentals.py record into readable valuation/quality metrics."""
    market_cap = info.get("marketCap")
    fcf = info.get("freeCashflow")
    fcf_yield = (
        round(fcf / market_cap * 100, 2) if fcf is not None and market_cap else None
    )
    trailing_pe = info.get("trailingPE")
    return {
        "valuation": {
            "trailing_pe": trailing_pe,
            "forward_pe": info.get("forwardPE"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
            "peg_ratio": info.get("trailingPegRatio"),
            "fcf_yield_pct": fcf_yield,
            "earnings_yield_pct": round(100 / trailing_pe, 2) if trailing_pe else None,
        },
        "quality": {
            "profit_margin_pct": _pct(info.get("profitMargins")),
            "gross_margin_pct": _pct(info.get("grossMargins")),
            "return_on_equity_pct": _pct(info.get("returnOnEquity")),
            "debt_to_equity": info.get("debtToEquity"),
        },
        "growth": {
            "revenue_growth_pct": _pct(info.get("revenueGrowth")),
            "earnings_growth_pct": _pct(info.get("earningsGrowth")),
        },
        "market_cap_billions": round(market_cap / 1e9, 1) if market_cap else None,
        "dividend_yield_pct": info.get("dividendYield"),
    }
