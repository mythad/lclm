"""Tiny character-level Transformer LM for architecture experiments.

This module is a trainable language-model baseline, not a general-purpose LLM.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


class CharacterLanguageModel:
    """Single-layer causal self-attention LM with NumPy backpropagation."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        vocabulary: list[str],
        hidden_size: int,
        max_context: int = 64,
        seed: int = 0,
    ) -> None:
        if len(vocabulary) < 2 or hidden_size < 2 or max_context < 2:
            raise ValueError("vocabulary, hidden_size and max_context are too small")
        self.vocabulary = vocabulary
        self.to_id = {token: i for i, token in enumerate(vocabulary)}
        if len(self.to_id) != len(vocabulary):
            raise ValueError("vocabulary tokens must be unique")
        self.hidden_size = hidden_size
        self.max_context = max_context
        self.rng = np.random.default_rng(seed)
        scale = 1 / math.sqrt(hidden_size)
        v, h = len(vocabulary), hidden_size
        self.params = {
            "embedding": self.rng.normal(0, scale, (v, h)),
            "position": self.rng.normal(0, scale, (max_context, h)),
            "wq": self.rng.normal(0, scale, (h, h)),
            "wk": self.rng.normal(0, scale, (h, h)),
            "wv": self.rng.normal(0, scale, (h, h)),
            "wo": self.rng.normal(0, scale, (h, h)),
            "ff1": self.rng.normal(0, scale, (h, h * 2)),
            "ff2": self.rng.normal(0, scale, (h * 2, h)),
            "lm": self.rng.normal(0, scale, (h, v)),
            "bias": np.zeros(v),
        }

    @classmethod
    def create(
        cls, corpus: str, seed: int = 0, hidden_size: int = 48, max_context: int = 64
    ) -> "CharacterLanguageModel":
        if not corpus:
            raise ValueError("corpus must not be empty")
        vocabulary = sorted(set(corpus))
        if len(vocabulary) < 2:
            raise ValueError("corpus must contain at least two distinct characters")
        return cls(vocabulary, hidden_size, max_context, seed)

    def _ids(self, text: str) -> np.ndarray:
        try:
            return np.asarray([self.to_id[c] for c in text], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"character not in vocabulary: {exc.args[0]!r}") from exc

    def _forward(self, token_ids: np.ndarray) -> tuple[np.ndarray, tuple]:
        n = len(token_ids)
        if n < 1 or n > self.max_context:
            raise ValueError(f"sequence length must be in [1, {self.max_context}]")
        p = self.params
        x0 = p["embedding"][token_ids] + p["position"][:n]
        q, k, v = x0 @ p["wq"], x0 @ p["wk"], x0 @ p["wv"]
        scores = (q @ k.T) / math.sqrt(self.hidden_size)
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
        attn = _softmax_rows(scores)
        context = attn @ v
        projected = context @ p["wo"]
        residual = x0 + projected
        ff_pre = residual @ p["ff1"]
        ff_act = np.maximum(ff_pre, 0)
        hidden = residual + ff_act @ p["ff2"]
        logits = hidden @ p["lm"] + p["bias"]
        cache = (token_ids, x0, q, k, v, attn, context, residual, ff_pre, ff_act, hidden)
        return logits, cache

    def loss(self, text: str) -> float:
        ids = self._ids(text)
        if len(ids) < 2:
            raise ValueError("text must contain at least two characters")
        total = 0.0
        count = 0
        for start in range(0, len(ids) - 1, self.max_context):
            chunk = ids[start : min(len(ids), start + self.max_context + 1)]
            logits, _ = self._forward(chunk[:-1])
            probs = _softmax_rows(logits)
            rows = np.arange(len(chunk) - 1)
            total -= float(np.sum(np.log(np.maximum(probs[rows, chunk[1:]], 1e-15))))
            count += len(chunk) - 1
        return total / count

    def train(
        self,
        text: str,
        epochs: int = 1,
        learning_rate: float = 0.02,
        batch_size: int = 16,
        clip_norm: float = 1.0,
    ) -> list[float]:
        if not text or any(char not in self.to_id for char in text):
            raise ValueError("training text must be non-empty and within vocabulary")
        if epochs < 1 or batch_size < 1 or learning_rate <= 0 or clip_norm <= 0:
            raise ValueError("invalid training hyperparameters")
        ids = self._ids(text)
        if len(ids) < 2:
            raise ValueError("training text must contain at least two characters")
        losses: list[float] = []
        # Each target is an independent next-token example with its causal prefix.
        examples = [(max(0, i - self.max_context), i) for i in range(1, len(ids))]
        for _ in range(epochs):
            self.rng.shuffle(examples)
            epoch_loss = 0.0
            seen = 0
            for batch_start in range(0, len(examples), batch_size):
                batch = examples[batch_start : batch_start + batch_size]
                grads = {name: np.zeros_like(value) for name, value in self.params.items()}
                for start, end in batch:
                    target = ids[end]
                    logits, cache = self._forward(ids[start:end])
                    probs = _softmax_rows(logits)
                    p = probs[-1].copy()
                    epoch_loss -= math.log(max(float(p[target]), 1e-15))
                    p[target] -= 1.0
                    p /= len(batch)
                    self._backward_last(p, cache, grads)
                    seen += 1
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
                scale = min(1.0, clip_norm / max(norm, 1e-12))
                for name in self.params:
                    self.params[name] -= learning_rate * scale * grads[name]
            losses.append(epoch_loss / max(seen, 1))
        return losses

    def _backward_last(self, dlogits: np.ndarray, cache: tuple, grads: dict) -> None:
        (token_ids, x0, q, k, v, attn, _context, residual, ff_pre, ff_act, hidden) = cache
        p = self.params
        dh = dlogits @ p["lm"].T
        grads["lm"] += np.outer(hidden[-1], dlogits)
        grads["bias"] += dlogits
        # Only the final position contributes to next-token loss.
        dff2 = np.outer(ff_act[-1], dh)
        dff_act = dh @ p["ff2"].T
        dff_pre = dff_act * (ff_pre[-1] > 0)
        grads["ff2"] += dff2
        grads["ff1"] += np.outer(residual[-1], dff_pre)
        dresidual = dh + dff_pre @ p["ff1"].T
        grads["wo"] += np.outer(attn[-1] @ v, dresidual)
        dcontext_last = dresidual @ p["wo"].T
        # Causal attention at the final position depends on all prefix values.
        d_attn = v @ dcontext_last
        d_scores = attn[-1] * (d_attn - np.dot(attn[-1], d_attn))
        scale = 1 / math.sqrt(self.hidden_size)
        dq_last = (d_scores @ k) * scale
        dk = np.outer(d_scores, q[-1]) * scale
        dv = np.outer(attn[-1], dcontext_last)
        d_x0 = np.zeros_like(x0)
        d_x0[-1] += dresidual
        d_x0[-1] += dq_last @ p["wq"].T
        d_x0 += dk @ p["wk"].T + dv @ p["wv"].T
        grads["wq"] += np.outer(x0[-1], dq_last)
        grads["wk"] += x0.T @ dk
        grads["wv"] += x0.T @ dv
        grads["position"][: len(token_ids)] += d_x0
        np.add.at(grads["embedding"], token_ids, d_x0)

    def generate(self, prompt: str, max_new_tokens: int = 64, temperature: float = 0.8) -> str:
        if max_new_tokens < 0 or temperature <= 0:
            raise ValueError("max_new_tokens must be non-negative and temperature positive")
        if any(char not in self.to_id for char in prompt):
            raise ValueError("prompt contains characters outside vocabulary")
        output = prompt
        if not output:
            output = self.vocabulary[0]
        for _ in range(max_new_tokens):
            context = output[-self.max_context :]
            logits, _ = self._forward(self._ids(context))
            probs = _softmax_rows(logits[-1] / temperature)
            next_id = int(self.rng.choice(len(self.vocabulary), p=probs))
            output += self.vocabulary[next_id]
        return output

    def save(self, path: str | Path) -> None:
        target = Path(path)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "vocabulary": self.vocabulary,
            "hidden_size": self.hidden_size,
            "max_context": self.max_context,
            "params": {name: value.tolist() for name, value in self.params.items()},
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharacterLanguageModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported model format version")
        model = cls(payload["vocabulary"], int(payload["hidden_size"]), int(payload["max_context"]))
        expected = model.params
        parsed = {name: np.asarray(value, dtype=np.float64) for name, value in payload["params"].items()}
        if parsed.keys() != expected.keys() or any(parsed[k].shape != expected[k].shape for k in expected):
            raise ValueError("invalid parameter shapes")
        model.params = parsed
        return model


def _softmax_rows(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)
