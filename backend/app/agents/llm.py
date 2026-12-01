"""LLM factory — All models via OpenRouter (single provider).

Models are configurable at runtime via the /api/config endpoint.
"""

import time
import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.services.observability import llm_callbacks
from app.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    LLM_MAX_TOKENS,
    get_llm_config,
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 5
BASE_DELAY = 15  # seconds


def _retry_generate(cls):
    """Wrap _generate with retry on rate-limit errors."""
    original = cls._generate

    def _generate_with_retry(self, messages, *args, **kwargs):
        for attempt in range(MAX_RETRIES):
            try:
                return original(self, messages, *args, **kwargs)
            except Exception as e:
                err = str(e).lower()
                if "rate_limit" in err or "429" in err or "rate limit" in err:
                    if attempt == MAX_RETRIES - 1:
                        raise
                    wait = BASE_DELAY * (attempt + 1)
                    logger.warning(f"Rate limited (attempt {attempt + 1}/{MAX_RETRIES}), waiting {wait}s...")
                    time.sleep(wait)
                else:
                    raise

    cls._generate = _generate_with_retry
    return cls


RetryableChatOpenAI = _retry_generate(type("RetryableChatOpenAI", (ChatOpenAI,), {}))


def get_main_llm() -> BaseChatModel:
    """Lightweight model on OpenRouter — for Sprint Planner, Reviewer, Doc Agent."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Export it: export OPENROUTER_API_KEY='sk-or-...'")
    cfg = get_llm_config()
    return RetryableChatOpenAI(
        model=cfg["main_model"],
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
        temperature=cfg["temperature"],
        max_tokens=LLM_MAX_TOKENS,
        callbacks=llm_callbacks(),
    )


def get_code_llm() -> BaseChatModel:
    """Code-focused model on OpenRouter — for Backend Dev, Frontend Dev, Architect."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Export it: export OPENROUTER_API_KEY='sk-or-...'")
    cfg = get_llm_config()
    return RetryableChatOpenAI(
        model=cfg["code_model"],
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
        temperature=cfg["temperature"],
        max_tokens=LLM_MAX_TOKENS,
        callbacks=llm_callbacks(),
    )
