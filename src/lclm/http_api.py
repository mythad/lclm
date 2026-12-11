"""Minimal stdlib HTTP adapter for TorchModelAPI."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Type

from .torch_lclm import TorchModelAPI


def make_server(host: str, port: int, checkpoint_path: str, device: str = "cpu") -> ThreadingHTTPServer:
    api = TorchModelAPI.load(checkpoint_path, device=device)

    class Handler(BaseHTTPRequestHandler):
        server_version = "LCLM/0.1"

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/generate":
                self._send(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 1_000_000:
                    self._send(413 if length > 1_000_000 else 400, {"error": "invalid_content_length"})
                    return
                payload = json.loads(self.rfile.read(length))
                result = api.generate(payload)
                self._send(200, result)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send(400, {"error": "invalid_request", "message": str(exc)})
            except Exception:
                self._send(500, {"error": "inference_failed"})

        def log_message(self, format: str, *args) -> None:
            # Avoid logging prompt or potentially sensitive request bodies.
            return

    return ThreadingHTTPServer((host, port), Handler)
