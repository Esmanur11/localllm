"""FAKE OpenAI-compatible server, ONLY for testing run_benchmark.py / generate() without a real model.
Numbers produced against this server are meaningless and must never go into the report.

    python tests/mock_openai_server.py --port 9999
    OLLAMA_BASE_URL=http://127.0.0.1:9999/v1 python -m src.eval.run_benchmark --models qwen2.5-7b-q4_k_m --limit 5 --output /tmp/mock.csv
It answers correctly for even-numbered calls and wrongly for odd ones, with an artificial
0.2 s "prefill" delay and 0.01 s per streamed token, so TTFT/tokens-per-second can be checked.
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ITEMS = [json.loads(l)
         for l in (Path(__file__).parents[1] / "src/eval/test_set.jsonl").read_text(encoding="utf-8").splitlines() if l]
COUNTER = {"n": 0}


def answer_for(q):
    it = next((i for i in ITEMS if q.startswith(i["question"])), None)
    COUNTER["n"] += 1
    if it is None or it["scoring"] == "none":
        return "lorem ipsum " * 60
    good = COUNTER["n"] % 2 == 0
    gold = it.get("gold_display", it["reference_answer"])
    if isinstance(gold, list):
        gold = json.dumps(gold) if it["scoring"] == "json_set" else " ".join(gold)
    if isinstance(gold, dict):
        gold = json.dumps(gold)
    if not good:
        gold = "wrong 999"
    return f"Let me think.\nFinal answer: {gold}" if it.get("wrap", True) else str(gold)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        q = body["messages"][-1]["content"]
        text = answer_for(q)
        tokens = text.split(" ")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.2)
        for i, t in enumerate(tokens):
            chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": body["model"],
                     "choices": [{"index": 0, "delta": {"content": t + (" " if i < len(tokens) - 1 else "")},
                                  "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        usage = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": body["model"], "choices": [],
                 "usage": {"prompt_tokens": 30, "completion_tokens": len(tokens), "total_tokens": 30 + len(tokens)}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9999)
    ThreadingHTTPServer(("127.0.0.1", ap.parse_args().port), H).serve_forever()
