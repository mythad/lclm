"""Native PyTorch LCLM baseline: byte tokenizer and decoder-only causal LM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import codecs
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class ByteTokenizer:
    """Reversible UTF-8 byte tokenizer; vocabulary is fixed and multilingual-safe."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int] | torch.Tensor) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        return bytes(int(t) for t in token_ids).decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return {"type": "utf8-byte", "vocab_size": self.vocab_size, "version": 1}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ByteTokenizer":
        if payload != {"type": "utf8-byte", "vocab_size": 256, "version": 1}:
            raise ValueError("unsupported tokenizer metadata")
        return cls()


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    max_seq_len: int = 256
    dropout: float = 0.1
    ff_multiplier: int = 4

    def __post_init__(self) -> None:
        if self.vocab_size < 2 or self.d_model < 4 or self.n_heads < 1:
            raise ValueError("invalid model dimensions")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_layers < 1 or self.max_seq_len < 2 or self.ff_multiplier < 1:
            raise ValueError("invalid layer/context configuration")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        # PyTorch SDPA uses fused attention kernels when the selected device supports them.
        result = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=self.causal_mask[:length, :length],
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        result = result.transpose(1, 2).contiguous().view(batch, length, width)
        return self.output(result)


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.d_model, config.d_model * config.ff_multiplier),
            nn.GELU(),
            nn.Linear(config.d_model * config.ff_multiplier, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attention(self.norm1(x)))
        return x + self.dropout(self.feed_forward(self.norm2(x)))


class CausalLanguageModel(nn.Module):
    """Decoder-only Transformer trained from scratch; no HF/transformers dependency."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        if token_ids.shape[1] < 1 or token_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("sequence length outside configured context")
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


class LCLMTrainer:
    CHECKPOINT_VERSION = 1

    def __init__(
        self,
        model: CausalLanguageModel,
        tokenizer: ByteTokenizer,
        learning_rate: float = 3e-4,
        batch_size: int = 8,
        device: str | torch.device | None = None,
        seed: int = 0,
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
    ) -> None:
        if learning_rate <= 0 or batch_size < 1 or grad_clip <= 0:
            raise ValueError("invalid trainer hyperparameters")
        requested_device = str(device) if device is not None else os.getenv("LCLM_DEVICE", "cpu")
        self.device = torch.device(requested_device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but not available")
        self.seed = seed
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.step = 0
        self._tokens: torch.Tensor | None = None
        self._amp_enabled = self.device.type == "cuda"
        self._scaler = torch.amp.GradScaler("cuda", enabled=self._amp_enabled)

    def set_corpus(self, text: str) -> None:
        raw = text.encode("utf-8")
        if len(raw) < 2:
            raise ValueError("training corpus must contain at least two bytes")
        # Byte IDs fit in uint8; materialize long indices only for each batch.
        self._tokens = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()

    def _batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._tokens is None:
            raise RuntimeError("call set_corpus(text) before training")
        context = min(self.model.config.max_seq_len, len(self._tokens) - 1)
        max_start = len(self._tokens) - context - 1
        if max_start <= 0:
            starts = torch.zeros(self.batch_size, dtype=torch.long)
        else:
            starts = torch.randint(0, max_start + 1, (self.batch_size,))
        offsets = torch.arange(context + 1)
        batch = self._tokens[starts[:, None] + offsets[None, :]].to(device=self.device, dtype=torch.long)
        return batch[:, :-1], batch[:, 1:]

    def supervised_batch(self, pairs: list[tuple[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
        if not pairs:
            raise ValueError("supervised pairs must not be empty")
        sequences, prompt_lengths = [], []
        for prompt, response in pairs:
            if not prompt or not response:
                raise ValueError("prompt and response must not be empty")
            p = self.tokenizer.encode(prompt)
            r = self.tokenizer.encode(response)
            context_size = self.model.config.max_seq_len
            # Preserve response supervision by retaining only the prompt suffix
            # that fits before the complete response (trim long responses last).
            if len(r) > context_size - 1:
                r = r[: context_size - 1]
                p = [10]  # newline sentinel keeps a trainable next-byte target
            else:
                prompt_budget = context_size - len(r)
                p = p[-prompt_budget:] if prompt_budget else []
                if not p:
                    p = [10]
            sequence = p + r
            if not r:
                raise ValueError("response has no trainable tokens within context limit")
            sequences.append(sequence)
            prompt_lengths.append(len(p))
        max_length = max(map(len, sequences))
        inputs = torch.zeros((len(pairs), max_length - 1), dtype=torch.long)
        targets = torch.full((len(pairs), max_length - 1), -100, dtype=torch.long)
        for index, (sequence, prompt_length) in enumerate(zip(sequences, prompt_lengths)):
            ids = torch.tensor(sequence, dtype=torch.long)
            length = min(len(sequence) - 1, self.model.config.max_seq_len)
            inputs[index, :length] = ids[:-1]
            targets[index, :length] = ids[1:]
            # Target at index prompt_length-1 is the first response byte.
            mask_until = max(0, prompt_length - 1)
            targets[index, :mask_until] = -100
        return inputs.to(self.device), targets.to(self.device)

    def train_pairs(self, pairs: list[tuple[str, str]], steps: int = 100, batch_size: int | None = None,
                    progress_callback=None) -> list[float]:
        if steps < 1:
            raise ValueError("steps must be positive")
        if not pairs:
            raise ValueError("supervised pairs must not be empty")
        effective_batch_size = batch_size or self.batch_size
        if effective_batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model.train()
        losses = []
        for step_index in range(steps):
            indices = torch.randint(0, len(pairs), (min(effective_batch_size, len(pairs)),)).tolist()
            inputs, targets = self.supervised_batch([pairs[index] for index in indices])
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self._amp_enabled):
                logits = self.model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            self._scaler.scale(loss).backward()
            self._scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self._scaler.step(self.optimizer)
            self._scaler.update()
            self.step += 1
            losses.append(float(loss.detach().cpu()))
            if progress_callback is not None:
                progress_callback({"step": step_index + 1, "total_steps": steps, "global_step": self.step, "loss": losses[-1]})
        return losses

    @torch.no_grad()
    def evaluate_supervised_pairs(self, pairs: list[tuple[str, str]]) -> float:
        inputs, targets = self.supervised_batch(pairs)
        self.model.eval()
        logits = self.model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return float(loss.detach().cpu())

    def train_text(self, text: str, steps: int = 100, log_every: int = 0, progress_callback=None) -> list[float]:
        if steps < 1:
            raise ValueError("steps must be positive")
        self.set_corpus(text)
        self.model.train()
        losses: list[float] = []
        for _ in range(steps):
            inputs, targets = self._batch()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self._amp_enabled):
                logits = self.model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            self._scaler.scale(loss).backward()
            self._scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self._scaler.step(self.optimizer)
            self._scaler.update()
            self.step += 1
            losses.append(float(loss.detach().cpu()))
            if progress_callback is not None:
                progress_callback({"step": len(losses), "total_steps": steps, "global_step": self.step, "loss": losses[-1]})
            if log_every and self.step % log_every == 0:
                print(f"step={self.step} loss={losses[-1]:.4f}")
        return losses

    @torch.no_grad()
    def evaluate_text(self, text: str, batch_size: int = 8) -> float:
        ids = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        if ids.numel() < 2:
            raise ValueError("evaluation text must contain at least two bytes")
        context = self.model.config.max_seq_len
        total_loss, total_tokens = 0.0, 0
        self.model.eval()
        for start in range(0, ids.numel() - 1, context):
            chunk = ids[start : start + context + 1]
            if chunk.numel() < 2:
                continue
            inputs, targets = chunk[:-1].unsqueeze(0).to(self.device), chunk[1:].unsqueeze(0).to(self.device)
            logits = self.model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            total_loss += float(loss.cpu())
            total_tokens += targets.numel()
        return total_loss / total_tokens

    @torch.no_grad()
    def generate(
        self,
        prompt: str = "",
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int | None = None,
    ) -> str:
        if max_new_tokens < 0 or temperature <= 0 or (top_k is not None and top_k < 1):
            raise ValueError("invalid generation parameters")
        ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([ids or [10]], dtype=torch.long, device=self.device)
        utf8_decoder = codecs.getincrementaldecoder("utf-8")("strict")
        for token_id in ids:
            utf8_decoder.decode(bytes((token_id,)), final=False)
        self.model.eval()
        for step in range(max_new_tokens):
            context = input_ids[:, -self.model.config.max_seq_len :]
            logits = self.model(context)[:, -1, :] / temperature
            # A byte-level model can otherwise emit malformed UTF-8. Mask only
            # bytes that make the current prefix invalid; incomplete final
            # code points remain allowed while generation is in progress.
            valid_ids = []
            decoder_state = utf8_decoder.getstate()
            for token_id in range(self.tokenizer.vocab_size):
                candidate_decoder = codecs.getincrementaldecoder("utf-8")("strict")
                candidate_decoder.setstate(decoder_state)
                try:
                    candidate_decoder.decode(bytes((token_id,)), final=False)
                except UnicodeDecodeError:
                    continue
                except UnicodeError:
                    continue
                pending_bytes = candidate_decoder.getstate()[0]
                if pending_bytes:
                    lead = pending_bytes[0]
                    total_bytes = 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4
                    remaining_steps = max_new_tokens - step - 1
                    if total_bytes - len(pending_bytes) > remaining_steps:
                        continue
                valid_ids.append(token_id)
            if not valid_ids:
                raise RuntimeError("no valid UTF-8 byte can complete generation")
            invalid_mask = torch.ones_like(logits, dtype=torch.bool)
            invalid_mask[:, valid_ids] = False
            logits = logits.masked_fill(invalid_mask, float("-inf"))
            if top_k is not None and top_k < logits.size(-1):
                threshold = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probabilities = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            utf8_decoder.decode(bytes((int(next_id.item()),)), final=False)
            input_ids = torch.cat((input_ids, next_id), dim=1)
        generated = input_ids[0].tolist()
        return self.tokenizer.decode(generated)

    def save_checkpoint(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.CHECKPOINT_VERSION,
            "config": asdict(self.model.config),
            "tokenizer": self.tokenizer.to_dict(),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "seed": self.seed,
            "rng_python": random.getstate(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        os.close(fd)
        try:
            torch.save(payload, temporary_name)
            os.replace(temporary_name, target)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "LCLMTrainer":
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # compatibility with older supported PyTorch
            payload = torch.load(path, map_location="cpu")
        if payload.get("version") != cls.CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        config = ModelConfig(**payload["config"])
        model = CausalLanguageModel(config)
        model.load_state_dict(payload["model"], strict=True)
        trainer = cls(model, ByteTokenizer.from_dict(payload["tokenizer"]), device=device, seed=int(payload["seed"]))
        trainer.optimizer.load_state_dict(payload["optimizer"])
        trainer.step = int(payload["step"])
        return trainer
