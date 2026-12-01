"""AgentTrace realtime client: stream spans from your own agents to AgentTrace. Standard library only.

    from agenttrace_client import AgentTraceClient

    ops = AgentTraceClient("https://your-agenttrace", "aop_...", service_name="my-agents")
    with ops.trace():                                  # one trace per run
        with ops.span("Planner", kind="agent"):        # nested spans link to their parent automatically
            with ops.span("Writer", kind="llm", input=prompt) as llm:
                llm.set_tokens(input=120, output=40)
                llm.set_output(answer)

Spans are sent as soon as they start and updated when they end, so the Traces page shows the run while it is still
working. Telemetry never breaks your agent: network errors are swallowed (spans are retried), and a rejected token
only drops the data. Exceptions raised inside a span are re-raised untouched after the span is marked as error.
"""

import atexit
import contextvars
import json
import logging
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import uuid4

logger = logging.getLogger("agenttrace_client")

_OPERATION = {"agent": "invoke_agent", "llm": "chat", "tool": "execute_tool"}
_MAX_TEXT = 100000
_trace_id: contextvars.ContextVar = contextvars.ContextVar("agenttrace_trace_id", default=None)
_parent_id: contextvars.ContextVar = contextvars.ContextVar("agenttrace_parent_id", default=None)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _default_post(url: str, headers: dict, body: bytes, timeout: float = 5.0) -> int:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


class SpanHandle:
    """Returned by span(); lets the agent attach results while the span is open."""

    def __init__(self, data: dict, update):
        self._data, self._update = data, update

    def set_output(self, text) -> None:
        self._data["output"] = str(text)[:_MAX_TEXT]
        self._update(self._data)

    def set_attribute(self, key: str, value) -> None:
        self._data["attributes"][key] = value
        self._update(self._data)

    def set_tokens(self, input: int = 0, output: int = 0) -> None:  # noqa: A002 -- matches gen_ai.usage naming
        self._data["attributes"]["gen_ai.usage.input_tokens"] = int(input)
        self._data["attributes"]["gen_ai.usage.output_tokens"] = int(output)
        self._update(self._data)


class AgentTraceClient:
    def __init__(
        self,
        url: str,
        token: str,
        service_name: str = "agent",
        flush_interval: float = 1.0,
        batch_size: int = 200,
        max_buffer: int = 5000,
        post=None,
        background: bool = True,
    ):
        if not url or not token:
            raise ValueError("AgentTraceClient needs the AgentTrace URL and an ingest token (aop_...)")
        self._endpoint = url.rstrip("/") + "/api/v1/ingest/spans"
        self._headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self._service, self._batch, self._max_buffer = service_name, min(batch_size, 500), max_buffer
        self._post = post or _default_post
        self._buffer: OrderedDict = OrderedDict()  # span_id -> (version, payload); the newest copy wins
        self._version = 0
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._closed = False
        if background:
            self._thread = threading.Thread(
                target=self._loop, args=(flush_interval,), daemon=True, name="agenttrace-flush"
            )
            self._thread.start()
            atexit.register(self.close)

    # ---- API for agents -------------------------------------------------------------------------------------
    @contextmanager
    def trace(self, trace_id: str | None = None):
        tid = trace_id or "tr_" + uuid4().hex[:16]
        trace_token, parent_token = _trace_id.set(tid), _parent_id.set(None)
        try:
            yield tid
        finally:
            _trace_id.reset(trace_token)
            _parent_id.reset(parent_token)

    @contextmanager
    def span(self, name: str, kind: str = "agent", input=None, attributes: dict | None = None):  # noqa: A002
        implicit = _trace_id.get() is None
        trace_token = _trace_id.set("tr_" + uuid4().hex[:16]) if implicit else None
        span_id = uuid4().hex[:16]
        started = _now()
        data = {
            "span_id": span_id, "trace_id": _trace_id.get(), "parent_span_id": _parent_id.get(), "name": name,
            "service.name": self._service, "start_time": started, "end_time": started, "status": "unset",
            "attributes": {"gen_ai.operation.name": _OPERATION.get(kind, kind), **(attributes or {})},
        }  # fmt: skip
        if input is not None:
            data["input"] = str(input)[:_MAX_TEXT]
        self._update(data)  # visible in AgentTrace while the span is still running
        parent_token = _parent_id.set(span_id)
        try:
            yield SpanHandle(data, self._update)
            data["status"] = "ok"
        except BaseException as exc:
            data["status"] = "error"
            data["attributes"]["exception.type"] = type(exc).__name__
            data.setdefault("output", f"{type(exc).__name__}: {exc}"[:2000])
            raise
        finally:
            data["end_time"] = _now()
            _parent_id.reset(parent_token)
            if trace_token is not None:
                _trace_id.reset(trace_token)
            self._update(data)

    def emit(self, span: dict) -> None:
        """Queue a span you built yourself (e.g. converted from another system's trace). Same span_id = update in place."""
        missing = [
            k for k in ("span_id", "trace_id", "name", "service.name", "start_time", "end_time") if not span.get(k)
        ]
        if missing:
            raise ValueError("span is missing " + ", ".join(missing))
        self._update(span)

    def flush(self) -> bool:
        """Send everything buffered. True when nothing is left; False when some spans are waiting for a retry."""
        while True:
            with self._lock:
                batch = list(self._buffer.items())[: self._batch]
            if not batch:
                return True
            try:
                body = json.dumps({"spans": [payload for _, (_, payload) in batch]}).encode()
                status = self._post(self._endpoint, self._headers, body)
            except Exception as exc:  # noqa: BLE001 -- telemetry must never break the agent
                logger.warning("AgentTrace unreachable (%s); will retry", type(exc).__name__)
                return False
            if 200 <= status < 300:
                self._forget(batch)
            elif status in (429, 500, 502, 503, 504):
                logger.warning("AgentTrace answered %s; will retry", status)
                return False
            else:  # 400/401/403/422: retrying cannot help, drop this batch so the buffer does not clog
                logger.error("AgentTrace rejected spans (HTTP %s); dropped %d", status, len(batch))
                self._forget(batch)
                return False

    def pending(self) -> int:
        with self._lock:
            return len(self._buffer)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._wake.set()
        self.flush()

    # ---- internals ------------------------------------------------------------------------------------------
    def _update(self, data: dict) -> None:
        with self._lock:
            self._version += 1
            self._buffer[data["span_id"]] = (self._version, json.loads(json.dumps(data)))
            while len(self._buffer) > self._max_buffer:  # offline for a long time: drop the oldest, keep the agent fast
                self._buffer.popitem(last=False)
        self._wake.set()

    def _forget(self, batch) -> None:
        with self._lock:
            for span_id, (version, _) in batch:
                current = self._buffer.get(span_id)
                if current and current[0] == version:  # keep spans that changed while the batch was in flight
                    del self._buffer[span_id]

    def _loop(self, interval: float) -> None:
        while not self._closed:
            self._wake.wait(interval)
            self._wake.clear()
            if self.pending():
                self.flush()
