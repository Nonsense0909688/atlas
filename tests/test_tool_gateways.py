import json

import pytest
import requests

from atlas.atlas_cli.app import main
from atlas.atlas_cli.parser import build_parser
from atlas.atlas_runner.providers import make_provider
from atlas.exceptions import ConfigError, ProviderError
from atlas.models import ModelConfig, ToolDefinition


@pytest.fixture(params=[
    ("cheaper-inference", "CHEAPER_INFERENCE_API_KEY", "https://api.cheaperinference.com/v1", "gpt-4.1-mini"),
    ("freeai", "FREEAI_API_KEY", "https://www.freeai.com/api/v1", "auto/coding:free"),
])
def gateway(request, monkeypatch):
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "CHEAPER_INFERENCE_API_KEY", "FREEAI_API_KEY"):
        monkeypatch.setenv(key, "unrelated")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.invalid/v1")
    monkeypatch.setenv(request.param[1], "dedicated")
    return request.param


def test_gateway_tool_call_and_discovery(gateway, monkeypatch, capsys):
    name, _, url, model = gateway
    # Requests should honor network settings without consulting .netrc.
    for variable in ("https_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/example/ca.pem")
    monkeypatch.setattr(requests.sessions, "get_netrc_auth", lambda *a, **kw: pytest.fail("read netrc"))
    messages = [{"role": "user", "content": "Weather in Paris?"}]
    tool = ToolDefinition("weather", "Check weather", {"type": "object"})
    calls = []

    def send(session, request, **kwargs):
        calls.append(request.method)
        assert not kwargs["allow_redirects"]
        assert kwargs["proxies"]["https"] == "http://proxy.invalid:3128"
        assert kwargs["verify"] == "/example/ca.pem"
        assert request.headers["Authorization"] == "Bearer dedicated"
        if request.method == "GET":
            assert "x-ci-model-lock" not in request.headers
            assert request.url.split("?")[0] == url + "/models"
            entry = {"id": model, "name": "Display label"}
            if name == "cheaper-inference":
                assert "type=text" in request.url and "feature=tool-use" in request.url
                entry["supported_endpoints"] = ["/v1/chat/completions"]
            result = {"data": [entry, None, {"id": "audio", "supported_endpoints": ["/v1/audio/speech"]}]}
        else:
            assert request.url == url + "/chat/completions"
            payload = json.loads(request.body)
            assert payload["model"] == model and payload["messages"] == messages
            assert payload["tools"][0]["function"]["name"] == "weather"
            if name == "cheaper-inference":
                assert request.headers["x-ci-model-lock"] == "1"
                assert request.headers["x-ci-techniques"] == "off"
            else:
                assert not any(k.lower().startswith("x-ci-") for k in request.headers)
            function = {"name": "weather", "arguments": '{"city":"Paris"}'}
            result = {"choices": [{"message": {"tool_calls": [{"function": function}]}}]}
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(result).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    assert main(["models", "--provider", name]) == 0
    output = capsys.readouterr().out
    assert model in output and "audio" not in output and "Display label" not in output
    provider = make_provider(name)
    answer = provider.chat_messages(ModelConfig(model, name), messages, [tool])
    assert answer.tool_calls[0]["arguments"] == {"city": "Paris"}
    assert calls == ["GET", "POST"]


def test_gateway_requires_own_credentials_and_fixed_base(gateway, monkeypatch):
    name, env_key, _, _ = gateway
    for value in (None, "  ", "invalid\nkey"):
        if value is None:
            monkeypatch.delenv(env_key)
        else:
            monkeypatch.setenv(env_key, value)
        with pytest.raises(ConfigError, match=env_key):
            make_provider(name)
    assert make_provider(name, api_key="explicit").api_key == "explicit"
    with pytest.raises(ConfigError, match="--api-base"):
        make_provider(name, api_key="explicit", api_base="https://other.invalid/v1")


def test_gateway_rejects_redirects(gateway, monkeypatch):
    name, _, _, model = gateway

    def redirect(session, request, **kwargs):
        assert not kwargs["allow_redirects"]
        response = requests.Response()
        response.status_code = 307
        response.headers["Location"] = "https://other.invalid/"
        return response

    monkeypatch.setattr(requests.Session, "send", redirect)
    provider = make_provider(name)
    with pytest.raises(ProviderError, match="307"):
        provider.list_models()
    with pytest.raises(ProviderError, match="307"):
        provider.chat(ModelConfig(model, name), "hi")


def test_gateway_errors_do_not_count_as_abstentions(gateway, monkeypatch):
    name, _, _, model = gateway
    response = requests.Response()
    response.status_code = 200
    monkeypatch.setattr(requests.Session, "send", lambda *a, **kw: response)
    provider = make_provider(name)
    for data in [
        {"error": {"message": "upstream unavailable"}},
        {"choices": []},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"tool_calls": [None]}}]},
    ]:
        response._content = json.dumps(data).encode()
        with pytest.raises(ProviderError):
            provider.chat(ModelConfig(model, name), "hi")
    response._content = b'{"choices":[{"message":{"content":"No tool needed"}}]}'
    assert provider.chat(ModelConfig(model, name), "hi").text == "No tool needed"


def test_gateway_preserves_refusal_only_answers(gateway):
    provider = make_provider(gateway[0])
    message = {"content": None, "refusal": "I cannot do that."}
    data = {"choices": [{"message": message}], "usage": None}
    reply = provider._normalize(data, 5)
    assert reply.text == message["refusal"]
    assert not reply.tool_calls and reply.prompt_tokens is None
    assert message["content"] is None
    for refusal in ("  ", 1, None):
        message["refusal"] = refusal
        with pytest.raises(ProviderError):
            provider._normalize(data, 5)


def test_gateway_validates_usage_before_scoring(gateway):
    provider = make_provider(gateway[0])
    data = {"choices": [{"message": {"content": "ok"}}]}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        for valid in (None, 0, 13):
            data["usage"] = {field: valid}
            assert getattr(provider._normalize(data, 5), field) == valid
        for invalid in ("10", False, 1.5, -1):
            data["usage"] = {field: invalid}
            with pytest.raises(ProviderError, match="token"):
                provider._normalize(data, 5)


def test_gateway_keys_do_not_change_default_or_openai(monkeypatch):
    monkeypatch.setenv("FREEAI_API_KEY", "first")
    monkeypatch.setenv("CHEAPER_INFERENCE_API_KEY", "second")
    monkeypatch.setenv("OPENAI_API_KEY", "original")
    assert build_parser().parse_args(["run", "-m", "test"]).provider == "ollama"
    assert make_provider("openai").api_key == "original"
