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
from .retrieval import ChatRetriever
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
        self.retriever: ChatRetriever | None = None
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
        index_path = path.with_suffix(".retrieval.json")
        retriever = None
        if index_path.is_file():
            retriever = ChatRetriever.from_json(json.loads(index_path.read_text(encoding="utf-8")))
        with self.lock:
            self.model = candidate
            self.model_name = name
            self.retriever = retriever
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
        objective = payload.get("objective", "sft")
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
        if objective not in ("sft", "lm"):
            raise ValueError("objective must be 'sft' or 'lm'")
        requested_name = payload.get("checkpoint") or f"web-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}.pt"
        checkpoint_path = self._safe_child(self.models_dir, requested_name)
        if checkpoint_path.suffix != ".pt":
            raise ValueError("checkpoint filename must end with .pt")
        with self.job_lock:
            if self.job.get("status") in ("queued", "running"):
                raise RuntimeError("a training job is already running")
            if checkpoint_path.exists() or checkpoint_path.with_suffix(".retrieval.json").exists():
                raise ValueError("refusing to overwrite an existing checkpoint or retrieval index")
            job_id = uuid.uuid4().hex
            self.job = {"job_id": job_id, "status": "queued", "step": 0, "total_steps": steps,
                        "loss": None, "validation_loss": None, "checkpoint": requested_name,
                        "objective": objective, "error": None, "started_at": None, "finished_at": None}
            self.job_thread = threading.Thread(
                target=self._train_worker,
                args=(job_id, corpus_path, checkpoint_path, steps, hidden_size, n_heads, n_layers,
                      context, validation_fraction, seed, max_records, objective),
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
    def _conversation_pairs(texts: list[str]) -> list[tuple[str, str]]:
        pairs = []
        for text in texts:
            user_lines: list[str] = []
            assistant_lines: list[str] = []
            state = ""
            for line in text.splitlines():
                if line.startswith("<user>"):
                    if state == "assistant" and user_lines and assistant_lines:
                        pairs.append(("<user> " + "\n".join(user_lines) + "\n<assistant>", "\n".join(assistant_lines)))
                    user_lines = [line[len("<user>"):].strip()]
                    assistant_lines = []
                    state = "user"
                elif line.startswith("<assistant>") and state == "user":
                    state = "assistant"
                    assistant_lines.append(line[len("<assistant>"):].strip())
                elif state == "user":
                    user_lines.append(line)
                elif state == "assistant":
                    assistant_lines.append(line)
            if state == "assistant" and user_lines and assistant_lines:
                pairs.append(("<user> " + "\n".join(user_lines) + "\n<assistant>", "\n".join(assistant_lines)))
        return [(prompt, response) for prompt, response in pairs if prompt.strip() and response.strip()]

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

    def _sample_corpus(self, path: Path, max_records: int, seed: int) -> tuple[list[str], dict[str, str]]:
        selected: list[tuple[int, str, str | None, bytes]] = []
        if path.suffix.lower() == ".jsonl":
            source = ((str(record.get("text", "")).strip(),
                       hashlib.sha256(f"web-corpus-v1:{seed}:{record.get('text', '')}".encode()).digest(),
                       str(record["conversation_id"]) if isinstance(record.get("conversation_id"), (str, int)) else None)
                      for record in self._iter_jsonl_records(path))
        else:
            source = ((text, hashlib.sha256(f"web-corpus-v1:{seed}:{item.get('id', index)}".encode()).digest(),
                       str(item["id"]) if isinstance(item, dict) and isinstance(item.get("id"), (str, int)) else None)
                      for index, item in enumerate(self._iter_json_array(path))
                      if (text := self._conversation_text(item, index)) is not None)
        for text, digest, source_id in source:
            if text:
                score = -int.from_bytes(digest, "big")
                item = (score, text, source_id, digest)
                if len(selected) < max_records:
                    heapq.heappush(selected, item)
                elif score > selected[0][0]:
                    heapq.heapreplace(selected, item)
        selected.sort(key=lambda row: row[3])
        return [row[1] for row in selected], {row[1]: row[2] for row in selected if row[2] is not None}

    @staticmethod
    def _iter_jsonl_records(path: Path):
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line.strip():
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError(f"JSONL row {line_number} must be an object")
                    yield record

    def _train_worker(self, job_id: str, corpus_path: Path, checkpoint_path: Path, steps: int,
                      hidden_size: int, n_heads: int, n_layers: int, context: int,
                      validation_fraction: float, seed: int, max_records: int, objective: str) -> None:
        try:
            with self.job_lock:
                self.job.update(status="running", started_at=time.time())
            texts, source_ids = self._sample_corpus(corpus_path, max_records, seed)
            train, validation = split_corpus(texts, validation_fraction, seed)
            if not train:
                raise ValueError("training corpus is empty after validation split")
            train_pairs = self._conversation_pairs(train) if objective == "sft" else []
            validation_pairs = self._conversation_pairs(validation) if objective == "sft" else []
            if objective == "sft" and not train_pairs:
                raise ValueError("SFT objective needs conversations with <user>/<assistant> turns")
            retriever = ChatRetriever.from_conversations(
                (text, source_ids.get(text)) for text in train
            ) if train_pairs else None
            model = TorchLCLM.create(
                hidden_size=hidden_size, n_heads=n_heads, n_layers=n_layers, max_seq_len=context,
                dimension=hidden_size, device=self.device, seed=seed,
            )
            def on_progress(event: dict[str, Any]) -> None:
                with self.job_lock:
                    if self.job.get("job_id") == job_id:
                        self.job.update(step=event["step"], loss=event["loss"])
            if objective == "sft":
                model.trainer.train_pairs(train_pairs, steps=steps, progress_callback=on_progress)
                validation_loss = model.trainer.evaluate_supervised_pairs(validation_pairs[:256]) if validation_pairs else None
            else:
                model.train_text("\n\n".join(train), steps=steps, progress_callback=on_progress)
                validation_loss = model.evaluate_text("\n\n".join(validation)) if validation else None
            index_path = checkpoint_path.with_suffix(".retrieval.json")
            if retriever is not None:
                temp_index = index_path.with_suffix(index_path.suffix + ".tmp")
                temp_index.write_text(json.dumps(retriever.to_json(), ensure_ascii=False), encoding="utf-8")
                temp_index.replace(index_path)
            model.save(checkpoint_path)
            with self.job_lock:
                if self.job.get("job_id") == job_id:
                    self.job.update(status="completed", validation_loss=validation_loss,
                                    source_records=len(texts), sample_limit=max_records,
                                    train_pairs=len(train_pairs), validation_pairs=len(validation_pairs),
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
            retriever = self.retriever
        if model is None:
            raise RuntimeError("load a checkpoint before chatting")
        turns = []
        for turn in history[-20:]:
            if isinstance(turn, dict) and turn.get("role") in ("user", "assistant") and isinstance(turn.get("content"), str):
                turns.append(f"<{turn['role']}> {turn['content']}")
        turns.append(f"<user> {message.strip()}\n<assistant>")
        retrieval_hit = retriever.search(message.strip()) if retriever is not None else None
        if retrieval_hit is not None and retrieval_hit.get("exact"):
            return {"answer": retrieval_hit["response"], "model": name, "mode": "retrieval_example",
                    "retrieval": {"matched_query": retrieval_hit["query"], "score": retrieval_hit["score"],
                                  "source_id": retrieval_hit["source_id"]}}
        max_context = model.model.config.max_seq_len
        prompt = "\n".join(turns)
        if retrieval_hit is not None and retrieval_hit["score"] >= 0.85 and retrieval_hit["margin"] >= 0.15:
            example = (f"<related_example>\n<user> {retrieval_hit['query']}\n"
                       f"<assistant> {retrieval_hit['response']}\n</related_example>\n")
            example_bytes = example.encode("utf-8")
            if len(example_bytes) >= max_context // 2:
                example = example_bytes[: max_context // 2].decode("utf-8", errors="ignore")
                example_bytes = example.encode("utf-8")
            prompt_bytes = prompt.encode("utf-8")
            prompt_budget = max(1, max_context - len(example_bytes))
            start = max(0, len(prompt_bytes) - prompt_budget)
            recent_prompt = ""
            while start < len(prompt_bytes):
                try:
                    recent_prompt = prompt_bytes[start:].decode("utf-8", errors="strict")
                    break
                except UnicodeDecodeError:
                    start += 1
            prompt = example + recent_prompt
        else:
            prompt_bytes = prompt.encode("utf-8")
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
        return {"answer": answer, "model": name,
                "mode": "generation_with_retrieval" if retrieval_hit is not None else "generation",
                "retrieval": ({"matched_query": retrieval_hit["query"], "score": retrieval_hit["score"],
                               "source_id": retrieval_hit["source_id"]} if retrieval_hit else None)}

    def retrieval_status(self) -> dict[str, Any]:
        with self.lock:
            retriever = self.retriever
            model_name = self.model_name
        return {"model": model_name, "count": len(retriever.documents) if retriever is not None else 0,
                "enabled": retriever is not None}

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
            elif path == "/api/retrieval":
                self._send(200, console.retrieval_status())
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
