from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from llm_eval_gate.models import Case
from llm_eval_gate.providers import OpenAICompatibleProvider


class _Handler(BaseHTTPRequestHandler):
    response_code = 200
    received: dict = {}

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        type(self).received = json.loads(raw)
        payload = {
            "choices": [{"message": {"content": "local answer"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(type(self).response_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture()
def local_server():
    _Handler.response_code = 200
    _Handler.received = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_openai_compatible_provider_sends_request_and_parses_usage(local_server: str) -> None:
    provider = OpenAICompatibleProvider(base_url=local_server, model="local-model", api_key="secret", timeout_s=2)
    completion = provider.complete(Case(id="a", input="hello"))
    assert completion.text == "local answer"
    assert completion.input_tokens == 7
    assert completion.output_tokens == 3
    assert _Handler.received["model"] == "local-model"
    assert _Handler.received["messages"][0]["content"] == "hello"


def test_openai_compatible_provider_raises_on_http_error(local_server: str) -> None:
    _Handler.response_code = 500
    provider = OpenAICompatibleProvider(base_url=local_server, model="local-model", timeout_s=2)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        provider.complete(Case(id="a", input="hello"))
