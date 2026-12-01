"""AgentTrace instrumentation — opt-in, no extra dependency.

Enabled only when AGENTTRACE_URL and AGENTTRACE_TOKEN are both set. Otherwise every helper here is a no-op, so the
pipeline behaves exactly as before. The token is never logged or put in an attribute.

Prompt/response text is NOT sent (GenAI "NO_CONTENT" default): spans carry names, timings, model, token counts and
error types only.
"""

from __future__ import annotations

import functools
import logging
from contextlib import contextmanager

from app.services.agenttrace_client import AgentTraceClient

logger = logging.getLogger(__name__)

SERVICE_NAME = "ai-app-generator"
PROVIDER_NAME = "openrouter"  # every model is reached through OpenRouter (see agents/llm.py)

_client: AgentTraceClient | None = None


class _NoSpan:
    """Stand-in handle when tracing is off."""

    def set_output(self, text) -> None: ...
    def set_attribute(self, key, value) -> None: ...
    def set_tokens(self, input=0, output=0) -> None: ...  # noqa: A002


class _ToolFailed(Exception):
    """Internal: lets a tool that reports failure through its return value mark its span as error."""

    def __init__(self, summary: str):
        super().__init__(summary)
        self.summary = summary


# ---- lifecycle -------------------------------------------------------------------------------------------------
def init(url: str, token: str, client_factory=AgentTraceClient) -> AgentTraceClient | None:
    """Create the shared client. Empty url/token → tracing stays off."""
    global _client
    if _client is not None:
        return _client
    if not url or not token:
        logger.info("AgentTrace tracing disabled (AGENTTRACE_URL / AGENTTRACE_TOKEN not set)")
        return None
    _client = client_factory(url, token, service_name=SERVICE_NAME)
    logger.info("AgentTrace tracing enabled")  # never log the url token pair
    return _client


def init_from_config() -> AgentTraceClient | None:
    from app.config import AGENTTRACE_TOKEN, AGENTTRACE_URL

    return init(AGENTTRACE_URL, AGENTTRACE_TOKEN)


def close() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None


def enabled() -> bool:
    return _client is not None


def flush() -> None:
    if _client is not None:
        _client.flush()


# ---- spans -----------------------------------------------------------------------------------------------------
@contextmanager
def trace_session(session_id: str):
    """One AgentTrace trace per generation session: trace_id = tr_<session_id>."""
    if _client is None:
        yield None
        return
    with _client.trace(trace_id="tr_" + session_id) as tid:
        yield tid


@contextmanager
def span(name: str, kind: str = "agent", attributes: dict | None = None):
    if _client is None:
        yield _NoSpan()
        return
    with _client.span(name, kind=kind, attributes=attributes) as handle:
        yield handle


def traced(name: str, kind: str = "agent", fail_if=None):
    """Decorator: run the function inside a span.

    fail_if(result) -> str | None: for helpers that report failure via their return value (compile checks, git) —
    a returned summary marks the span as error without changing what the caller receives.
    """

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if _client is None:
                return fn(*args, **kwargs)
            attrs = {"gen_ai.agent.name": name} if kind == "agent" else {"gen_ai.tool.name": name}
            result = None
            try:
                with span(name, kind=kind, attributes=attrs) as handle:
                    result = fn(*args, **kwargs)
                    failure = fail_if(result) if fail_if else None
                    if failure:
                        raise _ToolFailed(failure)
            except _ToolFailed:
                pass  # span already recorded as error; hand the original result back
            return result

        return wrapper

    return decorate


# ---- LLM spans via LangChain callbacks ---------------------------------------------------------------------------
def _usage(response) -> tuple[int | None, int | None]:
    """Real token counts or (None, None). usage_metadata first, then provider llm_output; never invents 0."""
    for gens in getattr(response, "generations", None) or []:
        for gen in gens:
            usage = getattr(getattr(gen, "message", None), "usage_metadata", None)
            if usage and usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
                return int(usage["input_tokens"]), int(usage["output_tokens"])
    usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
    if usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
        return int(usage["prompt_tokens"]), int(usage["completion_tokens"])
    return None, None


def _finish_reason(response) -> str | None:
    for gens in getattr(response, "generations", None) or []:
        for gen in gens:
            reason = (getattr(gen, "generation_info", None) or {}).get("finish_reason")
            if reason:
                return str(reason)
    return None


def llm_callbacks() -> list:
    """Callbacks to hand to a chat model; empty when tracing is off."""
    return [AgentTraceLLMHandler()] if _client is not None else []


try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError:  # pragma: no cover - langchain is a hard dependency of the generator
    BaseCallbackHandler = object  # type: ignore[assignment,misc]


class AgentTraceLLMHandler(BaseCallbackHandler):
    """One span (kind=llm) per model call; attributes follow the OTel GenAI conventions."""

    raise_error = False  # telemetry must never break the pipeline

    def __init__(self) -> None:
        self._open: dict = {}  # run_id -> (context manager, span handle)

    def _start(self, run_id, kwargs) -> None:
        params = kwargs.get("invocation_params") or {}
        model = params.get("model") or params.get("model_name") or "unknown"
        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": PROVIDER_NAME,
            "gen_ai.request.model": model,
        }
        if params.get("temperature") is not None:
            attrs["gen_ai.request.temperature"] = params["temperature"]
        if params.get("max_tokens") is not None:
            attrs["gen_ai.request.max_tokens"] = params["max_tokens"]
        try:
            cm = span(f"chat {model}", kind="llm", attributes=attrs)
            self._open[run_id] = (cm, cm.__enter__())
        except Exception:  # noqa: BLE001
            logger.debug("AgentTrace: could not open llm span", exc_info=True)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._start(run_id, kwargs)

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._start(run_id, kwargs)

    def on_llm_end(self, response, *, run_id, **kwargs):
        entry = self._open.pop(run_id, None)
        if not entry:
            return
        cm, handle = entry
        try:
            tokens_in, tokens_out = _usage(response)
            if tokens_in is not None:
                handle.set_attribute("gen_ai.usage.input_tokens", tokens_in)
                handle.set_attribute("gen_ai.usage.output_tokens", tokens_out)
            model = (getattr(response, "llm_output", None) or {}).get("model_name")
            if model:
                handle.set_attribute("gen_ai.response.model", model)
            reason = _finish_reason(response)
            if reason:
                handle.set_attribute("gen_ai.response.finish_reasons", [reason])
        finally:
            self._close(cm, None)

    def on_llm_error(self, error, *, run_id, **kwargs):
        entry = self._open.pop(run_id, None)
        if not entry:
            return
        cm, handle = entry
        handle.set_attribute("error.type", type(error).__name__)
        self._close(cm, error)

    @staticmethod
    def _close(cm, error) -> None:
        try:
            if error is None:
                cm.__exit__(None, None, None)
            else:
                cm.__exit__(type(error), error, None)
        except Exception:  # noqa: BLE001 - the SDK re-raises the error it was given; we only record it
            pass
