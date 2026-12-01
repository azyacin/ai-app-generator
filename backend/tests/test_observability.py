"""AgentTrace instrumentation: fake transport, no network, no real LLM."""

import json
import uuid

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.services import observability as obs
from app.services.agenttrace_client import AgentTraceClient


class Sink:
    def __init__(self):
        self.bodies = []

    def __call__(self, url, headers, body):
        self.url, self.headers = url, headers
        self.bodies.append(json.loads(body))
        return 202

    def spans(self):
        latest = {}
        for body in self.bodies:
            for s in body["spans"]:
                latest[s["span_id"]] = s  # newest copy wins, like the server
        return list(latest.values())


@pytest.fixture
def sink():
    sink = Sink()
    obs.close()
    obs.init(
        "https://agenttrace.example",
        "aop_fake_test_token",
        client_factory=lambda url, token, service_name: AgentTraceClient(
            url, token, service_name=service_name, post=sink, background=False
        ),
    )
    yield sink
    obs.close()


def by_name(sink, name):
    return next(s for s in sink.spans() if s["name"] == name)


def test_disabled_is_noop():
    obs.close()
    assert obs.init("", "") is None
    assert not obs.enabled()
    assert obs.llm_callbacks() == []

    @obs.traced("x", "agent")
    def fn(a):
        return a + 1

    with obs.trace_session("s1") as tid, obs.span("root") as handle:
        handle.set_attribute("k", "v")  # no-op handle must accept calls
        assert tid is None
        assert fn(1) == 2


def test_trace_id_and_parent_links(sink):
    @obs.traced("architect", "agent")
    def architect():
        with obs.span("child", kind="tool"):
            pass

    with obs.trace_session("sess-1"), obs.span("pipeline.invoke", "agent", {"gen_ai.conversation.id": "sess-1"}):
        architect()
    obs.flush()
    spans = sink.spans()
    assert {s["trace_id"] for s in spans} == {"tr_sess-1"}
    assert {s["service.name"] for s in spans} == {"ai-app-generator"}
    root, agent, child = by_name(sink, "pipeline.invoke"), by_name(sink, "architect"), by_name(sink, "child")
    assert root["parent_span_id"] is None
    assert agent["parent_span_id"] == root["span_id"]
    assert child["parent_span_id"] == agent["span_id"]
    assert agent["attributes"]["gen_ai.agent.name"] == "architect"
    assert all(s["status"] == "ok" for s in spans)
    assert sink.url.endswith("/api/v1/ingest/spans")
    assert sink.headers["Authorization"] == "Bearer aop_fake_test_token"


def test_exception_marks_error_and_propagates(sink):
    @obs.traced("boom", "agent")
    def boom():
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError):
        with obs.trace_session("s2"), obs.span("pipeline.invoke"):
            boom()
    obs.flush()
    assert by_name(sink, "boom")["status"] == "error"
    assert by_name(sink, "pipeline.invoke")["status"] == "error"
    assert by_name(sink, "boom")["attributes"]["exception.type"] == "RuntimeError"


def test_tool_failure_via_return_value(sink):
    @obs.traced("compile_backend", "tool", fail_if=lambda r: "compile error" if r else None)
    def compile_backend():
        return "SyntaxError ..."

    @obs.traced("ok_tool", "tool", fail_if=lambda r: "x" if r else None)
    def ok_tool():
        return None

    with obs.trace_session("s3"):
        assert compile_backend() == "SyntaxError ..."  # caller still gets the original value
        assert ok_tool() is None
    obs.flush()
    assert by_name(sink, "compile_backend")["status"] == "error"
    assert by_name(sink, "ok_tool")["status"] == "ok"
    assert by_name(sink, "compile_backend")["attributes"]["gen_ai.tool.name"] == "compile_backend"


def _result(usage=None, llm_output=None, finish="stop"):
    msg = AIMessage(content="hello", usage_metadata=usage)
    gen = ChatGeneration(message=msg, generation_info={"finish_reason": finish})
    return LLMResult(generations=[[gen]], llm_output=llm_output)


def test_llm_span_uses_real_usage_only(sink):
    handler = obs.AgentTraceLLMHandler()
    params = {"invocation_params": {"model": "deepseek/test-model", "temperature": 0.1}}
    with obs.trace_session("s4"), obs.span("parent"):
        run = uuid.uuid4()
        handler.on_chat_model_start({}, [[]], run_id=run, **params)
        handler.on_llm_end(
            _result({"input_tokens": 120, "output_tokens": 40, "total_tokens": 160}, {"model_name": "deepseek/real"}),
            run_id=run,
        )
        run2 = uuid.uuid4()
        handler.on_chat_model_start({}, [[]], run_id=run2, **params)
        handler.on_llm_end(_result(), run_id=run2)  # provider gave no usage
    obs.flush()
    llm = [s for s in sink.spans() if s["name"] == "chat deepseek/test-model"]
    assert len(llm) == 2
    with_usage = next(s for s in llm if "gen_ai.usage.input_tokens" in s["attributes"])
    without = next(s for s in llm if "gen_ai.usage.input_tokens" not in s["attributes"])
    a = with_usage["attributes"]
    assert (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"]) == (120, 40)
    assert a["gen_ai.operation.name"] == "chat" and a["gen_ai.provider.name"] == "openrouter"
    assert a["gen_ai.request.model"] == "deepseek/test-model"
    assert a["gen_ai.response.model"] == "deepseek/real"
    assert a["gen_ai.response.finish_reasons"] == ["stop"]
    assert "gen_ai.usage.output_tokens" not in without["attributes"]  # no fake zeros
    assert with_usage["parent_span_id"] == by_name(sink, "parent")["span_id"]
    assert "input" not in with_usage and "output" not in with_usage  # NO_CONTENT by default


def test_llm_token_usage_fallback_from_llm_output(sink):
    handler = obs.AgentTraceLLMHandler()
    run = uuid.uuid4()
    handler.on_chat_model_start({}, [[]], run_id=run, invocation_params={"model": "m"})
    handler.on_llm_end(_result(None, {"token_usage": {"prompt_tokens": 7, "completion_tokens": 3}}), run_id=run)
    obs.flush()
    a = by_name(sink, "chat m")["attributes"]
    assert (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"]) == (7, 3)


def test_llm_error_marks_span_error(sink):
    handler = obs.AgentTraceLLMHandler()
    run = uuid.uuid4()
    with obs.trace_session("s5"), obs.span("parent"):
        handler.on_chat_model_start({}, [[]], run_id=run, invocation_params={"model": "m"})
        handler.on_llm_error(TimeoutError("slow"), run_id=run)
        with obs.span("after"):  # parent context must be restored after the failed call
            pass
    obs.flush()
    llm = by_name(sink, "chat m")
    assert llm["status"] == "error" and llm["attributes"]["error.type"] == "TimeoutError"
    assert by_name(sink, "after")["parent_span_id"] == by_name(sink, "parent")["span_id"]


def test_handler_through_real_langchain_model(sink):
    model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]), callbacks=obs.llm_callbacks())
    with obs.trace_session("s6"), obs.span("agent"):
        model.invoke("hello")
    obs.flush()
    llm = [s for s in sink.spans() if s["attributes"].get("gen_ai.operation.name") == "chat"]
    assert len(llm) == 1 and llm[0]["status"] == "ok"
    assert llm[0]["parent_span_id"] == by_name(sink, "agent")["span_id"]


def test_runner_wraps_pipeline(sink, monkeypatch):
    from app.graph import runner

    class FakeApp:
        def invoke(self, state):
            with obs.span("inner", kind="tool"):
                return {**state, "generated_code": {"a.py": "x"}, "errors": []}

    monkeypatch.setattr(runner, "compile_graph", lambda: FakeApp())
    monkeypatch.setattr(runner, "get_session", lambda sid: {"specs": "s"})
    monkeypatch.setattr(runner, "update_session", lambda sid, st: None)
    runner.run_pipeline_async("abc123", "specs")
    spans = sink.spans()
    root = by_name(sink, "pipeline.invoke")
    assert {s["trace_id"] for s in spans} == {"tr_abc123"}
    assert root["attributes"]["gen_ai.operation.name"] == "invoke_workflow"
    assert root["attributes"]["gen_ai.workflow.name"] == "app_generation_pipeline"
    assert root["attributes"]["gen_ai.conversation.id"] == "abc123"
    assert by_name(sink, "inner")["parent_span_id"] == root["span_id"]
    assert sink.bodies, "runner must flush so the trace shows up right away"


def test_pipeline_nodes_are_wrapped_with_expected_kinds(sink, monkeypatch):
    from app.graph import pipeline

    seen = {}
    real_traced = pipeline.traced
    monkeypatch.setattr(pipeline, "traced", lambda name, kind="agent", **kw: (seen.__setitem__(name, kind), real_traced(name, kind, **kw))[1])
    pipeline.build_graph()
    assert seen["architect"] == "agent" and seen["reviewer"] == "agent" and seen["test_agent"] == "agent"
    assert seen["api_coherence"] == "tool" and seen["next_sprint"] == "tool"
    assert len(seen) == 27
