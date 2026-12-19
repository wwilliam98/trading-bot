"""Fundamentals fetcher: a past as_of must never return today's numbers."""

from datetime import date, timedelta

from stock_bot.data import fundamentals


def test_past_as_of_returns_nothing_and_fetches_nothing(monkeypatch):
    def no_fetch(*args, **kwargs):
        raise AssertionError("must not fetch current fundamentals for a past date")

    monkeypatch.setattr(fundamentals.cache, "cached_frame", no_fetch)
    yesterday = date.today() - timedelta(days=1)
    assert fundamentals.get_fundamentals(["AAPL"], as_of=yesterday) == {}


def test_availability_is_today_only():
    today = date.today()
    assert fundamentals.available_as_of(None)
    assert fundamentals.available_as_of(today)
    assert not fundamentals.available_as_of(today - timedelta(days=1))
