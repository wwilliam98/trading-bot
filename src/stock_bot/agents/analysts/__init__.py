"""The five specialist analyst nodes."""

from stock_bot.agents.analysts.breadth_trend import breadth_trend_analyst
from stock_bot.agents.analysts.credit_macro import credit_macro_analyst
from stock_bot.agents.analysts.fundamental import fundamental_analyst
from stock_bot.agents.analysts.quant import quant_analyst
from stock_bot.agents.analysts.sentiment_vol import sentiment_vol_analyst

ANALYSTS = {
    "quant_analyst": quant_analyst,
    "breadth_trend_analyst": breadth_trend_analyst,
    "sentiment_vol_analyst": sentiment_vol_analyst,
    "credit_macro_analyst": credit_macro_analyst,
    "fundamental_analyst": fundamental_analyst,
}
