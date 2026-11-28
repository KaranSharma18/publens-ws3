"""The OpenAI-compatible client against a local fake server (no internet needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from publens_ws3.llm import CachedLLM, LLMError, OpenAICompatibleClient, get_llm
from publens_ws3.config import load_config


class FakeAPI(BaseHTTPRequestHandler):
    state = {"calls": 0, "fail_first": 0, "auth": [], "bodies": []}

    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, code, obj, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/models"):
            self._send(200, {"data": [{"id": "gemini-3.5-flash"}, {"id": "other-model"}]})
        else:
            self._send(404, {"error": "nope"})

    def do_POST(self):
        st = self.state
        st["calls"] += 1
        st["auth"].append(self.headers.get("Authorization"))
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        st["bodies"].append(body)
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": "bad path"})
        if st["fail_first"] > 0:
            st["fail_first"] -= 1
            return self._send(429, {"error": "slow down"}, {"Retry-After": "0"})
        if body["model"] == "empty-model":
            return self._send(200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})
        if body["model"] == "bad-model":
            return self._send(400, {"error": "unknown model"})
        content = [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}] \
            if body["model"] == "parts-model" else "OK"
        self._send(200, {"model": body["model"], "choices": [{"message": {"content": content}}],
                         "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})


@pytest.fixture
def server():
    FakeAPI.state = {"calls": 0, "fail_first": 0, "auth": [], "bodies": []}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/openai", FakeAPI.state
    httpd.shutdown()


def test_chat_completion_and_auth(server):
    url, state = server
    client = OpenAICompatibleClient(url, "gemini-3.5-flash", api_key="sk-test",
                                    extra_body={"reasoning_effort": "low"})
    resp = client.complete([{"role": "user", "content": "hi"}])
    assert resp.text == "OK" and resp.usage["total_tokens"] == 6
    assert state["auth"][0] == "Bearer sk-test"
    assert state["bodies"][0]["reasoning_effort"] == "low"
    assert state["bodies"][0]["temperature"] == 0.0


def test_retries_on_429(server):
    url, state = server
    state["fail_first"] = 2
    client = OpenAICompatibleClient(url, "gemini-3.5-flash", max_retries=3)
    assert client.complete([{"role": "user", "content": "hi"}]).text == "OK"
    assert state["calls"] == 3


def test_content_parts_and_full_endpoint_url(server):
    url, _ = server
    client = OpenAICompatibleClient(url + "/chat/completions", "parts-model")
    assert client.complete([{"role": "user", "content": "hi"}]).text == "hello world"


def test_errors_are_explained(server):
    url, _ = server
    with pytest.raises(LLMError, match="max_tokens"):
        OpenAICompatibleClient(url, "empty-model").complete([{"role": "user", "content": "x"}])
    with pytest.raises(LLMError, match="HTTP 400"):
        OpenAICompatibleClient(url, "bad-model").complete([{"role": "user", "content": "x"}])


def test_list_models(server):
    url, _ = server
    assert OpenAICompatibleClient(url, "m").list_models() == ["gemini-3.5-flash", "other-model"]


def test_cache_avoids_second_call(server, tmp_path):
    url, state = server
    llm = CachedLLM(OpenAICompatibleClient(url, "gemini-3.5-flash"), tmp_path / "llm")
    msgs = [{"role": "user", "content": "same prompt"}]
    first, second = llm.complete(msgs), llm.complete(msgs)
    assert state["calls"] == 1 and second.cached and second.text == first.text
    llm.complete([{"role": "user", "content": "different"}])
    assert state["calls"] == 2


def test_get_llm_reads_key_from_env(server, monkeypatch, tmp_path):
    url, state = server
    monkeypatch.setenv("LLM_API_KEY", "sk-env")
    cfg = load_config(overrides={"llm.base_url": url, "llm.cache_dir": str(tmp_path)}, use_env=False)
    get_llm(cfg).complete([{"role": "user", "content": "hi"}])
    assert state["auth"][-1] == "Bearer sk-env"
