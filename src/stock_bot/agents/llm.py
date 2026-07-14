"""Single factory for Claude LLM instances. Per-agent models come from config.yaml."""

from langchain_anthropic import ChatAnthropic

from stock_bot.config import get_config, get_secrets


def get_llm(agent_name: str) -> ChatAnthropic:
    """ChatAnthropic for `agent_name`, using its configured model (default: sonnet)."""
    secrets = get_secrets()
    if not secrets.has_anthropic:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set — copy .env.example to .env and add your key"
        )
    models = get_config().models
    return ChatAnthropic(
        model=models.model_for(agent_name),
        max_tokens=models.max_tokens,
        api_key=secrets.anthropic_api_key,
        timeout=120,
        max_retries=2,
    )
