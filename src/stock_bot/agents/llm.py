"""Single factory for Claude LLM instances. Per-agent models come from config.yaml."""

import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ValidationError

from stock_bot.config import get_config, get_secrets

logger = logging.getLogger(__name__)

STRUCTURED_OUTPUT_RETRIES = 2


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


def invoke_structured[T: BaseModel](
    agent_name: str, schema: type[T], messages: list[tuple[str, str]]
) -> T:
    """Invoke an agent LLM with a structured-output schema, retrying invalid outputs.

    LLM output is nondeterministic: a malformed tool call (missing field, string-encoded
    object) usually succeeds on a fresh sample, so retry before failing the whole graph.
    """
    llm = get_llm(agent_name).with_structured_output(schema)
    last_error: Exception | None = None
    for attempt in range(1 + STRUCTURED_OUTPUT_RETRIES):
        try:
            return llm.invoke(messages)
        except (ValidationError, OutputParserException) as exc:
            last_error = exc
            detail = " ".join(str(exc).split())[:300]
            logger.warning(
                "%s produced invalid structured output (attempt %d/%d) — retrying: %s",
                agent_name,
                attempt + 1,
                1 + STRUCTURED_OUTPUT_RETRIES,
                detail,
            )
    raise last_error  # type: ignore[misc]  # loop always sets it before falling through
