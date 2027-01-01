#!/usr/bin/env python3
"""Local-only OpenAI/Azure-compatible embeddings shim for supplemental CI evaluation.

Uses FastEmbed's ONNX CPU model. It requires no API key and makes no paid
embedding API calls. Results are approximate and are NOT the Microsoft
ToolDescriptionEvaluator's official Azure OpenAI validation.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"
HOST = "127.0.0.1"
PORT = 8765
API_KEY = "local-only"

print(f"Loading local CPU embedding model: {MODEL_NAME}", flush=True)
MODEL = TextEmbedding(model_name=MODEL_NAME, threads=4)
print("Local embedding model ready.", flush=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalFastEmbed/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        print(format % args, flush=True)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "model": MODEL_NAME})
        else:
            self._send_json(404, {"error": {"type": "not_found", "message": "Not found"}})

    def do_POST(self) -> None:
        if self.path != "/embeddings":
            self._send_json(404, {"error": {"type": "not_found", "message": "Not found"}})
            return

        if self.headers.get("api-key") != API_KEY:
            self._send_json(401, {"error": {"type": "unauthorized", "message": "Invalid local key"}})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 1_000_000:
                raise ValueError("Invalid request size")
            request = json.loads(self.rfile.read(content_length))
            inputs = request.get("input")
            if isinstance(inputs, str):
                inputs = [inputs]
            if not isinstance(inputs, list) or not inputs or not all(isinstance(x, str) for x in inputs):
                raise ValueError("input must be a non-empty string or array of strings")

            vectors = list(MODEL.embed(inputs, batch_size=16))
            data = [
                {"embedding": [float(value) for value in vector], "index": index, "object": "embedding"}
                for index, vector in enumerate(vectors)
            ]
            self._send_json(200, {"object": "list", "model": MODEL_NAME, "data": data})
        except Exception as exc:
            self._send_json(400, {"error": {"type": "invalid_request", "message": str(exc)}})


if __name__ == "__main__":
    print(f"Serving local embeddings at http://{HOST}:{PORT}/embeddings", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
