"""Local web console for chat, checkpoint loading and background training."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
import heapq
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse
import uuid

from .data import load_jsonl_corpus, split_corpus
from .torch_lclm import TorchLCLM

MAX_REQUEST_BYTES = 1_000_000
MAX_STEPS = 1_000_000


class WebConsole:
    def __init__(self, models_dir: str | Path = "models", corpus_dir: str | Path = "corpus", device: str = "cpu") -> None:
        self.models_dir = Path(models_dir).resolve()
        self.corpus_dir = Path(corpus_dir).resolve()
        self.device = device
        self.model: TorchLCLM | None = None
        self.model_name: str | None = None
        self.lock = threading.RLock()
        self.job_lock = threading.Lock()
        self.job: dict[str, Any] = {"status": "idle"}
        self.job_thread: threading.Thread | None = None

    @staticmethod
    def _safe_child(root: Path, name: str) -> Path:
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("expected a filename without directory components")
        path = (root / name).resolve()
        if path.parent != root:
            raise ValueError("path escapes the configured directory")
        return path

    def load_model(self, name: str) -> dict[str, Any]:
        if not isinstance(name, str):
            raise ValueError("model must be a filename")
        path = self._safe_child(self.models_dir, name)
        if not path.is_file() or path.suffix != ".pt":
            raise ValueError("model must be an existing .pt checkpoint in the models directory")
        candidate = TorchLCLM.load(path, device=self.device)
        with self.lock:
            self.model = candidate
            self.model_name = name
        return {"loaded": name, "step": candidate.trainer.step, "parameters": candidate.model.num_parameters()}

    def start_training(self, payload: dict[str, Any]) -> dict[str, Any]:
        corpus_name = payload.get("corpus")
        corpus_path = self._safe_child(self.corpus_dir, corpus_name)
        if not corpus_path.is_file() or corpus_path.suffix.lower() not in (".jsonl", ".json"):
            raise ValueError("corpus must be an existing .jsonl or .json file in the corpus directory")
        steps = int(payload.get("steps", 1000))
        hidden_size = int(payload.get("hidden_size", 32))
        n_heads = int(payload.get("n_heads", 4))
        n_layers = int(payload.get("n_layers", 1))
        context = int(payload.get("context", 128))
        validation_fraction = float(payload.get("validation_fraction", 0.05))
        seed = int(payload.get("seed", 42))
        max_records = int(payload.get("max_records", 20000))
        if not 1 <= steps <= MAX_STEPS:
            raise ValueError(f"steps must be between 1 and {MAX_STEPS}")
        if hidden_size < 4 or n_heads < 1 or hidden_size % n_heads or n_layers < 1 or context < 2:
            raise ValueError("invalid model dimensions")
        if not 0 <= validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1)")
        if not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed is out of range")
        if not 2 <= max_records <= 100000:
            raise ValueError("max_records must be between 2 and 100000")
        requested_name = payload.get("checkpoint") or f"web-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}.pt"
        checkpoint_path = self._safe_child(self.models_dir, requested_name)
        if checkpoint_path.suffix != ".pt":
            raise ValueError("checkpoint filename must end with .pt")
        with self.job_lock:
            if self.job.get("status") in ("queued", "running"):
                raise RuntimeError("a training job is already running")
            if checkpoint_path.exists():
                raise ValueError("refusing to overwrite an existing checkpoint")
            job_id = uuid.uuid4().hex
            self.job = {"job_id": job_id, "status": "queued", "step": 0, "total_steps": steps,
                        "loss": None, "validation_loss": None, "checkpoint": requested_name,
                        "error": None, "started_at": None, "finished_at": None}
            self.job_thread = threading.Thread(
                target=self._train_worker,
                args=(job_id, corpus_path, checkpoint_path, steps, hidden_size, n_heads, n_layers,
                      context, validation_fraction, seed, max_records),
                daemon=True,
            )
            self.job_thread.start()
        return {"job_id": job_id, "status": "queued", "checkpoint": requested_name}

    @staticmethod
    def _conversation_text(item: Any, index: int) -> str | None:
        messages = item.get("messages") if isinstance(item, dict) else None
        if not isinstance(messages, list):
            raise ValueError(f"conversation {index} must contain a messages array")
        turns = []
        for message in messages:
            if isinstance(message, dict) and message.get("role") in ("user", "assistant") and isinstance(message.get("content"), str):
                content = message["content"].strip()
                if content:
                    turns.append(f"<{message['role']}> {content}")
        return "\n".join(turns) if len(turns) >= 2 else None

    @staticmethod
    def _iter_json_array(path: Path):
        """Decode a top-level JSON array incrementally to avoid loading a 900 MB file."""
        decoder = json.JSONDecoder()
        with path.open("r", encoding="utf-8") as handle:
            buffer = ""
            eof = False
            started = False
            while True:
                while not buffer and not eof:
                    buffer = handle.read(65536)
                    eof = not buffer
                if not buffer:
                    raise ValueError("JSON corpus ended before its closing array")
                if not started:
                    buffer = buffer.lstrip()
                    if not buffer:
                        continue
                    if buffer[0] != "[":
                        raise ValueError("JSON corpus must be a top-level array")
                    buffer = buffer[1:]
                    started = True
                buffer = buffer.lstrip(" \t\r\n,")
                if buffer.startswith("]"):
                    return
                if not buffer and not eof:
                    buffer = handle.read(65536)
                    eof = not buffer
                    continue
                while True:
                    try:
                        item, end = decoder.raw_decode(buffer)
                        buffer = buffer[end:]
                        yield item
                        break
                    except json.JSONDecodeError:
                        if eof:
                            raise ValueError("invalid or truncated JSON conversation array")
                        chunk = handle.read(65536)
                        eof = not chunk
                        buffer += chunk

    def _read_corpus(self, path: Path, max_records: int, seed: int) -> list[str]:
        if path.suffix.lower() == ".jsonl":
            candidates = ((text, hashlib.sha256(f"web-corpus-v1:{seed}:{text}".encode()).digest())
                          for text in load_jsonl_corpus(path))
        else:
            candidates = ((text, hashlib.sha256(f"web-corpus-v1:{seed}:{item.get('id', index)}".encode()).digest())
                          for index, item in enumerate(self._iter_json_array(path))
                          if (text := self._conversation_text(item, index)) is not None)
        selected = heapq.nsmallest(max_records, candidates, key=lambda pair: pair[1])
        return [text for text, _ in sorted(selected, key=lambda pair: pair[1])]

    def _train_worker(self, job_id: str, corpus_path: Path, checkpoint_path: Path, steps: int,
                      hidden_size: int, n_heads: int, n_layers: int, context: int,
                      validation_fraction: float, seed: int, max_records: int) -> None:
        try:
            with self.job_lock:
                self.job.update(status="running", started_at=time.time())
            texts = self._read_corpus(corpus_path, max_records, seed)
            train, validation = split_corpus(texts, validation_fraction, seed)
            if not train:
                raise ValueError("training corpus is empty after validation split")
            model = TorchLCLM.create(
                hidden_size=hidden_size, n_heads=n_heads, n_layers=n_layers, max_seq_len=context,
                dimension=hidden_size, device=self.device, seed=seed,
            )
            def on_progress(event: dict[str, Any]) -> None:
                with self.job_lock:
                    if self.job.get("job_id") == job_id:
                        self.job.update(step=event["step"], loss=event["loss"])
            model.train_text("\n\n".join(train), steps=steps, progress_callback=on_progress)
            validation_loss = model.evaluate_text("\n\n".join(validation)) if validation else None
            model.save(checkpoint_path)
            with self.job_lock:
                if self.job.get("job_id") == job_id:
                    self.job.update(status="completed", validation_loss=validation_loss,
                                    source_records=len(texts), sample_limit=max_records,
                                    train_records=len(train), validation_records=len(validation),
                                    parameters=model.model.num_parameters(), finished_at=time.time())
        except Exception as exc:
            with self.job_lock:
                if self.job.get("job_id") == job_id:
                    self.job.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=time.time())

    def status(self) -> dict[str, Any]:
        with self.job_lock:
            return dict(self.job)

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        history = payload.get("history", [])
        if not isinstance(history, list):
            raise ValueError("history must be an array")
        with self.lock:
            model = self.model
            name = self.model_name
        if model is None:
            raise RuntimeError("load a checkpoint before chatting")
        turns = []
        for turn in history[-20:]:
            if isinstance(turn, dict) and turn.get("role") in ("user", "assistant") and isinstance(turn.get("content"), str):
                turns.append(f"<{turn['role']}> {turn['content']}")
        turns.append(f"<user> {message.strip()}\n<assistant>")
        prompt = "\n".join(turns)
        prompt_bytes = prompt.encode("utf-8")
        max_context = model.model.config.max_seq_len
        if len(prompt_bytes) > max_context:
            start = len(prompt_bytes) - max_context
            while start < len(prompt_bytes):
                try:
                    prompt_bytes[start:].decode("utf-8", errors="strict")
                    break
                except UnicodeDecodeError:
                    start += 1
            prompt = prompt_bytes[start:].decode("utf-8")
        answer = model.generate(prompt, max_new_tokens=int(payload.get("max_new_tokens", 128)),
                                temperature=float(payload.get("temperature", 0.7)), top_k=40)
        if answer.startswith(prompt):
            answer = answer[len(prompt):].strip()
        return {"answer": answer, "model": name}

    def list_models(self) -> list[str]:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        return sorted(path.name for path in self.models_dir.glob("*.pt") if path.is_file())

    def list_corpora(self) -> list[str]:
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        return sorted(path.name for path in self.corpus_dir.iterdir() if path.is_file() and path.suffix.lower() in (".jsonl", ".json"))


def make_server(host: str = "127.0.0.1", port: int = 8000, models_dir: str | Path = "models",
                corpus_dir: str | Path = "corpus", device: str = "cpu") -> ThreadingHTTPServer:
    console = WebConsole(models_dir=models_dir, corpus_dir=corpus_dir, device=device)

    class Handler(BaseHTTPRequestHandler):
        server_version = "LCLMWeb/0.1"

        def _send(self, status: int, payload: Any, content_type: str = "application/json; charset=utf-8") -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json_body(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValueError("request body must be between 1 byte and 1 MB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("request JSON must be an object")
            return payload

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/":
                asset = Path(__file__).with_name("web") / "index.html"
                self._send(200, asset.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/models":
                with console.lock:
                    loaded = console.model_name
                self._send(200, {"models": console.list_models(), "loaded": loaded})
            elif path == "/api/corpora":
                self._send(200, {"corpora": console.list_corpora()})
            elif path == "/api/train/status":
                self._send(200, console.status())
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                payload = self._json_body()
                if path == "/api/load":
                    model_name = payload.get("model")
                    if not isinstance(model_name, str):
                        raise ValueError("model must be a filename")
                    result = console.load_model(model_name)
                elif path == "/api/train":
                    result = console.start_training(payload)
                elif path == "/api/chat":
                    result = console.chat(payload)
                else:
                    self._send(404, {"error": "not_found"})
                    return
                self._send(202 if path == "/api/train" else 200, result)
            except RuntimeError as exc:
                self._send(409, {"error": "conflict", "message": str(exc)})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send(400, {"error": "invalid_request", "message": str(exc)})
            except Exception:
                self._send(500, {"error": "operation_failed"})

        def log_message(self, format: str, *args) -> None:
            return

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Start the local LCLM web console")
    parser.add_argument("--host", default=os.getenv("LCLM_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("LCLM_PORT", "8001")))
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--device", default=os.getenv("LCLM_DEVICE", "cpu"))
    args = parser.parse_args()
    server = make_server(args.host, args.port, args.models_dir, args.corpus_dir, args.device)
    print(f"LCLM web console: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
