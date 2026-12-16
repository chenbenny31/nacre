"""Evaluate an already running local OpenAI-compatible model, optionally with a served adapter."""
import argparse
import json
import http.client
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def request(port, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"local model returned {response.status}: {response.read(500)!r}")
        item = json.load(response)
        choice = item["choices"][0]
        return dict(text=choice["message"].get("content") or "",
                    tokens=item.get("usage", {}).get("completion_tokens"),
                    at_limit=choice["finish_reason"] == "length")
    finally:
        conn.close()


def evaluate(options):
    if not re.fullmatch("[a-zA-Z0-9_-]+", options.label):
        raise ValueError("use a fresh label of letters, digits, _ or -")
    if options.tokens < 1:
        raise ValueError("invalid reply limit")
    folder = ROOT / options.label
    folder.mkdir(exist_ok=False)
    (folder / "settings.json").write_text(json.dumps(vars(options), indent=2))
    tasks = json.loads((ROOT / "eval.json").read_text())
    rows = []
    for variant, model in (("base", options.model), ("trained", options.adapter)):
        if not model:
            continue
        for context in ("plain", "rag"):
            start = time.monotonic()
            answers = []
            for i, task in enumerate(tasks):
                prompt = task[context]
                replies = []
                for j in range(3):
                    body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                                temperature=0.6 if j else 0, top_p=0.95 if j else 1.0,
                                max_tokens=options.tokens, seed=44 + 3*i + j, stream=False)
                    if options.effort:
                        body["reasoning_effort"] = options.effort
                    replies.append(request(options.port, body))
                answers.append(replies)
            rows.append(dict(model=model, variant=variant, context=context,
                             seconds=time.monotonic() - start, peak_mib=None, answers=answers))
    (folder / "predictions.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="served model ID")
    parser.add_argument("--adapter", help="optional served ID for an adapter trained on train.jsonl")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tokens", type=int, default=384)
    parser.add_argument("--effort")
    evaluate(parser.parse_args())
