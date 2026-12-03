import http.server
import json
import threading
import time

import pytest

from nacre import cost

METRICS = """# HELP vllm:generation_tokens_total Number of generation tokens processed.
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{{engine="0",model_name="base"}} {generation_tokens}
vllm:prefix_cache_queries_total{{engine="0",model_name="base"}} {requests}0.0
vllm:kv_cache_usage_perc{{engine="0",model_name="base"}} 0.25
vllm:num_requests_running{{engine="0",model_name="base"}} {in_flight}
vllm:cache_config_info{{block_size="64",enable_prefix_caching="True",odd="[a, b] {{}}"}} 1.0
vllm:time_to_first_token_seconds_bucket{{engine="0",le="0.1",model_name="base"}} {requests}
vllm:time_to_first_token_seconds_bucket{{engine="0",le="+Inf",model_name="base"}} {requests}
"""


class FakeVllm(http.server.ThreadingHTTPServer):
    """Answers like the vLLM server; replies[seed] sets the texts a request's samples get."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self.server_port}"
        self.bodies = []
        self.replies = {}
        self.default_text = "text"
        self.fail_with = None
        self.delay_seconds = 0.0
        self.in_flight = 0
        self.most_in_flight = 0
        self.generation_tokens = 0
        self.lock = threading.Lock()


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *arguments):
        pass

    def _send(self, status: int, text: str) -> None:
        self.send_response(status)
        self.end_headers()
        self.wfile.write(text.encode())

    def do_GET(self):
        fake = self.server
        if self.path == "/metrics":
            text = METRICS.format(
                generation_tokens=fake.generation_tokens,
                requests=len(fake.bodies),
                in_flight=fake.in_flight,
            )
            self._send(200, text)
        else:
            self._send(200, "")

    def do_POST(self):
        fake = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if fake.fail_with is not None:
            self._send(fake.fail_with, "no such model")
            return
        with fake.lock:
            fake.bodies.append(body)
            fake.in_flight += 1
            fake.most_in_flight = max(fake.most_in_flight, fake.in_flight)
        time.sleep(fake.delay_seconds)
        texts = fake.replies.get(body["seed"], [fake.default_text] * body["n"])
        # Sample i is given i + 1 tokens, and the choices leave out of order.
        choices = [
            {
                "index": index,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
                "token_ids": list(range(index + 1)),
            }
            for index, text in enumerate(texts)
        ]
        payload = {
            "choices": choices[::-1],
            "usage": {"prompt_tokens": 7},
            "prompt_text": f"rendered {body['messages'][-1]['content']}",
        }
        with fake.lock:
            fake.in_flight -= 1
            fake.generation_tokens += sum(len(choice["token_ids"]) for choice in choices)
        self._send(200, json.dumps(payload))


@pytest.fixture
def fake_vllm():
    server = FakeVllm()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def quiet_gpu(monkeypatch):
    readings = dict(gpu_utilization_percent=1.0, gpu_memory_mebibytes=2.0, gpu_power_watts=3.0)
    monkeypatch.setattr(cost, "read_gpu", lambda: dict(readings))
