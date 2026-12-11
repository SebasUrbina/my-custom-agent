"""Unit tests for context trimming and agent/app wiring (no LLM calls)."""

from google.genai import types

from investment_agent.plugins.trimming import trim_contents


def _user(text):
    return types.Content(role="user", parts=[types.Part(text=text)])


def _model(text):
    return types.Content(role="model", parts=[types.Part(text=text)])


def _call(i):
    return types.Content(
        role="model",
        parts=[types.Part(function_call=types.FunctionCall(id=f"c{i}", name="t", args={}))],
    )


def _resp(i):
    return types.Content(
        role="user",
        parts=[
            types.Part(function_response=types.FunctionResponse(id=f"c{i}", name="t", response={}))
        ],
    )


def test_short_history_untouched():
    contents = [_user("a"), _model("b")]
    assert trim_contents(contents, 15) == contents


def test_trims_to_last_n_and_starts_with_user():
    contents = []
    for i in range(20):
        contents += [_user(f"u{i}"), _model(f"m{i}")]
    out = trim_contents(contents, 15)
    assert len(out) <= 15
    assert out[0].role == "user"
    assert out[-1] == contents[-1]


def test_never_orphans_function_response():
    contents = []
    for i in range(10):
        contents += [_user(f"u{i}"), _call(i), _resp(i), _model(f"m{i}")]
    for n in range(1, 16):
        out = trim_contents(contents, n)
        first = out[0]
        assert first.role == "user" and not first.parts[0].function_response


def test_app_wiring():
    from investment_agent.agent import app, root_agent

    assert app.name == "investment_agent"
    assert root_agent.name == "investment_advisor"
    tool_names = {getattr(t, "name", getattr(t, "__name__", "")) for t in root_agent.tools}
    assert {
        "portfolio_analyst",
        "apv_specialist",
        "fund_researcher",
        "get_customer_profile",
        "request_apv_contribution_change",
        "preload_memory",
    } <= tool_names
    plugin_names = [p.name for p in app.plugins]
    # PII is redacted in place first, then the guard screens the clean text.
    assert plugin_names[:2] == ["pii_redaction", "prompt_injection_guard"]
    assert {"message_trimming", "observability", "memory_consolidation"} <= set(plugin_names)
