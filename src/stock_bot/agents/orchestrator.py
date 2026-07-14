"""Graph wiring: market_context → 5 parallel analysts → debate → risk → portfolio manager."""

import logging
from datetime import date

from langgraph.graph import END, START, StateGraph

from stock_bot.agents.analysts import ANALYSTS
from stock_bot.agents.market_context import market_context
from stock_bot.agents.portfolio_manager import portfolio_manager
from stock_bot.agents.research import research_debate
from stock_bot.agents.risk_manager import risk_manager
from stock_bot.agents.state import HedgeFundState
from stock_bot.config import get_config

logger = logging.getLogger(__name__)


def build_graph():
    """Compile the hedge-fund graph."""
    graph = StateGraph(HedgeFundState)
    graph.add_node("market_context", market_context)
    for name, node in ANALYSTS.items():
        graph.add_node(name, node)
    graph.add_node("research_debate", research_debate)
    graph.add_node("risk_manager", risk_manager)
    graph.add_node("portfolio_manager", portfolio_manager)

    graph.add_edge(START, "market_context")
    for name in ANALYSTS:
        graph.add_edge("market_context", name)  # parallel fan-out
        graph.add_edge(name, "research_debate")  # fan-in: waits for all analysts
    graph.add_edge("research_debate", "risk_manager")
    graph.add_edge("risk_manager", "portfolio_manager")
    graph.add_edge("portfolio_manager", END)
    return graph.compile()


def run_pipeline(
    tickers: list[str] | None = None,
    as_of: date | None = None,
    portfolio: dict | None = None,
) -> HedgeFundState:
    """Run the full pipeline; returns the final state with signals and decisions."""
    tickers = tickers or get_config().watchlist
    initial: HedgeFundState = {
        "tickers": tickers,
        "as_of": as_of,
        "portfolio": portfolio or {},
        "analyst_signals": {},
    }
    logger.info("Running hedge-fund pipeline for %s (as_of=%s)", tickers, as_of or "today")
    return build_graph().invoke(initial)
