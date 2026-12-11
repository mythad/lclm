"""Core logical-region model using NumPy only."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from .torch_backend import CausalLanguageModel, ModelConfig

Encoder = Callable[[str], np.ndarray]


def default_encoder(dimension: int = 128) -> Encoder:
    """Return a deterministic signed feature-hashing encoder (no runtime model)."""
    if dimension < 4:
        raise ValueError("dimension must be >= 4")

    def encode(text: str) -> np.ndarray:
        vector = np.zeros(dimension, dtype=np.float64)
        normalized = text.casefold().strip()
        if not normalized:
            return vector
        # Character n-grams support Chinese text as well as Latin tokens.
        padded = f"^{normalized}$"
        for n in (1, 2, 3):
            for start in range(max(0, len(padded) - n + 1)):
                gram = padded[start : start + n]
                digest = _stable_hash(gram)
                index = digest % dimension
                sign = 1.0 if ((digest >> 16) & 1) else -1.0
                vector[index] += sign
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector

    return encode


def _stable_hash(text: str) -> int:
    # FNV-1a 64-bit, deterministic across interpreter processes.
    value = 14695981039346656037
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def _unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    if value.ndim != 1 or not np.all(np.isfinite(value)):
        raise ValueError("vectors must be finite one-dimensional arrays")
    norm = float(np.linalg.norm(value))
    return value / norm if norm else value.copy()


@dataclass
class LogicRegion:
    region_id: str
    key_vector: np.ndarray
    value_vector: np.ndarray
    key_text: str
    content: str
    capacity: int = 1
    version: int = 1
    examples: list[str] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    geometry_vector: np.ndarray | None = None
    physical_vector: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.region_id:
            raise ValueError("region_id must not be empty")
        if self.capacity < 1 or self.version < 1:
            raise ValueError("capacity and version must be positive")
        self.key_vector = _unit(self.key_vector)
        self.value_vector = _unit(self.value_vector)
        if self.key_vector.shape != self.value_vector.shape:
            raise ValueError("key and value vectors must have the same dimension")
        if self.geometry_vector is not None:
            self.geometry_vector = _unit(self.geometry_vector)
        if self.physical_vector is not None:
            self.physical_vector = _unit(self.physical_vector)
        if not self.examples:
            self.examples = [self.key_text]

    def add_content(self, content: str, key_text: str | None = None) -> None:
        if not content.strip():
            raise ValueError("content must not be empty")
        if content not in self.content:
            self.content = f"{self.content}\n{content}" if self.content else content
        self.capacity = max(self.capacity + 1, int(math.ceil(self.capacity * 1.5)))
        self.version += 1
        if key_text and key_text not in self.examples:
            self.examples.append(key_text)
            self.key_text = f"{self.key_text} {key_text}".strip()


class LogicChainModel:
    """Prototype: full Key scoring, relevance-weighted Value collaboration."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        encoder: Encoder,
        dimension: int,
        seed: int = 0,
        topn_key: int = 50,
        topn_value: int = 8,
        topn_collab: int = 8,
        temperature: float = 1.0,
        merge_threshold: float = 0.72,
        learning_rate: float = 0.05,
    ) -> None:
        if dimension < 4 or topn_key < 1 or topn_value < 1 or topn_collab < 1:
            raise ValueError("dimension and TopN values must be positive (dimension >= 4)")
        if temperature <= 0 or not 0 <= merge_threshold <= 1 or learning_rate <= 0:
            raise ValueError("invalid temperature, merge_threshold, or learning_rate")
        self.encoder = encoder
        self.dimension = dimension
        self.topn_key = topn_key
        self.topn_value = topn_value
        self.topn_collab = topn_collab
        self.temperature = temperature
        self.merge_threshold = merge_threshold
        self.learning_rate = learning_rate
        self.rng = np.random.default_rng(seed)
        self.router_weights = self.rng.normal(0, 0.01, (dimension, dimension))
        self.regions: dict[str, LogicRegion] = {}
        self._key_ids: list[str] | None = None
        self._key_matrix: np.ndarray | None = None

    def _get_key_matrix(self) -> tuple[list[str], np.ndarray]:
        if self._key_ids is None or self._key_matrix is None:
            self._key_ids = list(self.regions)
            self._key_matrix = (
                np.stack([self.regions[rid].key_vector for rid in self._key_ids])
                if self._key_ids else np.empty((0, self.dimension), dtype=np.float64)
            )
        return self._key_ids, self._key_matrix

    @classmethod
    def create(cls, encoder: Encoder, seed: int = 0, **kwargs) -> "LogicChainModel":
        probe = _unit(encoder("dimension probe"))
        if probe.size < 4:
            raise ValueError("encoder output dimension must be >= 4")
        return cls(encoder, int(probe.size), seed=seed, **kwargs)

    def add_region(
        self,
        region_id: str,
        key_text: str,
        content: str,
        tag: str = "",
        key_vector: np.ndarray | None = None,
        value_vector: np.ndarray | None = None,
        claims: list[dict] | None = None,
        evidence: list[str] | None = None,
        geometry_vector: np.ndarray | None = None,
        physical_vector: np.ndarray | None = None,
    ) -> LogicRegion:
        if region_id in self.regions:
            raise ValueError(f"region already exists: {region_id}")
        if not key_text.strip() or not content.strip():
            raise ValueError("key_text and content must not be empty")
        key = self._validated_vector(key_vector if key_vector is not None else self.encoder(f"{tag} {key_text}"))
        value = self._validated_vector(value_vector if value_vector is not None else self.encoder(content))
        region = LogicRegion(
            region_id, key, value, key_text, content,
            claims=list(claims or []), evidence=list(evidence or []),
            geometry_vector=(self._validated_vector(geometry_vector) if geometry_vector is not None else None),
            physical_vector=(self._validated_vector(physical_vector) if physical_vector is not None else None),
        )
        self.regions[region_id] = region
        self._key_ids = None
        self._key_matrix = None
        return region

    def _validated_vector(self, vector: np.ndarray) -> np.ndarray:
        value = np.asarray(vector, dtype=np.float64)
        if value.shape != (self.dimension,):
            raise ValueError(f"expected vector dimension {self.dimension}, got {value.shape}")
        return _unit(value)

    def _query_vector(self, query: str) -> np.ndarray:
        return self._validated_vector(self.encoder(query))

    def route(
        self,
        query: str,
        geometry_vector: np.ndarray | None = None,
        physical_vector: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        ids, keys = self._get_key_matrix()
        if not ids:
            return []
        q = self._query_vector(query)
        query_geometry = self._validated_vector(geometry_vector) if geometry_vector is not None else None
        query_physical = self._validated_vector(physical_vector) if physical_vector is not None else None
        # Project the query once: O(d² + n·d), rather than projecting every key.
        projected_query = self.router_weights.T @ q
        scores = keys @ projected_query
        for index, rid in enumerate(ids):
            region = self.regions[rid]
            if geometry_vector is not None and region.geometry_vector is not None:
                scores[index] += float(np.dot(query_geometry, region.geometry_vector))
            if physical_vector is not None and region.physical_vector is not None:
                scores[index] += float(np.dot(query_physical, region.physical_vector))
        limit = min(self.topn_key, len(ids))
        if limit == len(ids):
            selected = np.argsort(-scores, kind="stable")
        else:
            # Partial selection then stable local ordering: O(n + k log k).
            partition = np.argpartition(-scores, limit - 1)[:limit]
            selected = partition[np.argsort(-scores[partition], kind="stable")]
        return [(ids[int(i)], float(scores[int(i)])) for i in selected]

    def _value_candidates(self, routed: list[tuple[str, float]]) -> list[tuple[str, float]]:
        candidates = routed[: self.topn_value]
        return candidates

    def _collaborate(self, candidates: list[tuple[str, float]]) -> tuple[str, list[dict]]:
        if not candidates:
            return "", []
        ids = [rid for rid, _ in candidates[: self.topn_collab]]
        scores = np.asarray([score for _, score in candidates[: self.topn_collab]], dtype=np.float64)
        weights = _softmax(scores / self.temperature)
        messages = []
        weighted_parts: list[tuple[float, str]] = []
        for rid, weight in zip(ids, weights):
            region = self.regions[rid]
            message = {
                "region_id": rid,
                "weight": float(weight),
                "content": region.content,
                "claims": region.claims,
                "evidence": region.evidence,
                "relation": "independent",
            }
            messages.append(message)
            weighted_parts.append((float(weight), region.content))
        for left_index, left in enumerate(messages):
            for right in messages[left_index + 1 :]:
                relation = _claim_relation(left["claims"], right["claims"])
                left.setdefault("relations", []).append({"region_id": right["region_id"], "type": relation})
                right.setdefault("relations", []).append({"region_id": left["region_id"], "type": relation})
                if relation == "conflict":
                    left["relation"] = right["relation"] = "conflict"
        weighted_parts.sort(key=lambda pair: pair[0], reverse=True)
        answer = "\n".join(text for _, text in weighted_parts)
        return answer, messages

    def _build_plan(self, messages: list[dict]) -> dict:
        claims, evidence = [], []
        for message in messages:
            claims.extend(message["claims"])
            evidence.extend(message["evidence"])
        unique_claims, seen = [], set()
        for claim in claims:
            key = json.dumps(claim, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                unique_claims.append(claim)
        conflicts = [m["region_id"] for m in messages if m["relation"] == "conflict"]
        return {
            "intent": "respond", "claims": unique_claims, "dependencies": [],
            "evidence": list(dict.fromkeys(evidence)),
            "uncertainty": ["conflicting region claims"] if conflicts else [],
            "response_style": "concise", "conflict_region_ids": conflicts,
        }

    def answer(
        self, query: str, debug: bool = False,
        geometry_vector: np.ndarray | None = None,
        physical_vector: np.ndarray | None = None,
    ) -> dict:
        if not query.strip():
            raise ValueError("query must not be empty")
        routed = self.route(query, geometry_vector, physical_vector)
        value_candidates = self._value_candidates(routed)
        text, messages = self._collaborate(value_candidates)
        if not text:
            text = "目前没有可用的逻辑区域信息。"
        plan = self._build_plan(messages)
        if plan["conflict_region_ids"]:
            text += "\n注意：激活的知识区域存在相互矛盾的信息，需结合来源或上下文核实。"
        verification = self._verify(text, plan)
        result = {"answer": text}
        if debug:
            result["trace"] = {
                "activated_keys": [{"region_id": rid, "score": score} for rid, score in routed],
                "value_messages": messages, "plan": plan, "verification": verification,
                "temperature": self.temperature, "topn_key": self.topn_key,
                "topn_value": self.topn_value, "topn_collab": self.topn_collab,
            }
        return result

    @staticmethod
    def _verify(answer: str, plan: dict) -> dict:
        conflicts = plan["conflict_region_ids"]
        return {"consistent": not conflicts, "conflicts": conflicts, "answer_nonempty": bool(answer.strip())}

    def router_loss(self, query: str, positive_region_id: str) -> float:
        if positive_region_id not in self.regions:
            raise KeyError(positive_region_id)
        if len(self.regions) < 2:
            raise ValueError("router loss requires at least two regions")
        q = self._query_vector(query)
        ids = list(self.regions)
        keys = np.stack([self.regions[rid].key_vector for rid in ids])
        scores = keys @ (self.router_weights.T @ q)
        probabilities = _softmax(scores)
        return -math.log(max(float(probabilities[ids.index(positive_region_id)]), 1e-15))

    def train_router(self, query: str, positive_region_id: str) -> float:
        """One supervised softmax step; answer-generation loss never calls this."""
        if positive_region_id not in self.regions:
            raise KeyError(positive_region_id)
        if len(self.regions) < 2:
            raise ValueError("router training requires at least two regions")
        q = self._query_vector(query)
        ids = list(self.regions)
        keys = np.stack([self.regions[rid].key_vector for rid in ids])
        scores = keys @ (self.router_weights.T @ q)
        probs = _softmax(scores)
        target = ids.index(positive_region_id)
        loss = -math.log(max(float(probs[target]), 1e-15))
        grad_scores = probs.copy()
        grad_scores[target] -= 1.0
        grad_w = q[:, None] @ (keys.T @ grad_scores)[None, :]
        self.router_weights -= self.learning_rate * grad_w
        return loss

    def train_answer_loss(self, query: str, target_answer: str) -> float:
        """Answer-model optimization is not implemented by the NumPy router prototype."""
        if not query.strip() or not target_answer.strip():
            raise ValueError("query and target_answer must not be empty")
        raise NotImplementedError(
            "train the language generator with CharacterLanguageModel.train; "
            "answer loss is intentionally disconnected from the router"
        )

    def ingest_text(self, text: str) -> list[str]:
        """Split corpus on blank lines, deduplicate exact semantic keys, then merge/add."""
        if not text.strip():
            raise ValueError("text must not be empty")
        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        seen: set[str] = set()
        region_ids: list[str] = []
        for paragraph in paragraphs:
            key = " ".join(paragraph.split()).casefold()
            if key in seen:
                continue
            seen.add(key)
            region_ids.append(self.ingest(paragraph, paragraph))
        return region_ids

    def ingest(self, key_text: str, content: str) -> str:
        if not key_text.strip() or not content.strip():
            raise ValueError("key_text and content must not be empty")
        key = self._query_vector(key_text)
        best_id: str | None = None
        best_similarity = -1.0
        for rid, region in self.regions.items():
            similarity = float(np.dot(key, region.key_vector))
            if similarity > best_similarity:
                best_id, best_similarity = rid, similarity
        if best_id is not None and best_similarity >= self.merge_threshold:
            region = self.regions[best_id]
            new_key = _unit(region.key_vector * region.capacity + key)
            new_value = _unit(region.value_vector * region.capacity + self._query_vector(content))
            region.add_content(content, key_text)
            region.key_vector = new_key
            region.value_vector = new_value
            self._key_ids = None
            self._key_matrix = None
            return best_id
        base = f"region_{len(self.regions) + 1:06d}"
        region_id = base
        suffix = 1
        while region_id in self.regions:
            suffix += 1
            region_id = f"{base}_{suffix}"
        self.add_region(region_id, key_text, content)
        return region_id

    def save(self, path: str | Path) -> None:
        target = Path(path)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "dimension": self.dimension,
            "topn_key": self.topn_key,
            "topn_value": self.topn_value,
            "topn_collab": self.topn_collab,
            "temperature": self.temperature,
            "merge_threshold": self.merge_threshold,
            "learning_rate": self.learning_rate,
            "router_weights": self.router_weights.tolist(),
            "regions": [
                {
                    "region_id": r.region_id,
                    "key_vector": r.key_vector.tolist(),
                    "value_vector": r.value_vector.tolist(),
                    "key_text": r.key_text,
                    "content": r.content,
                    "capacity": r.capacity,
                    "version": r.version,
                    "examples": r.examples,
                    "claims": r.claims,
                    "evidence": r.evidence,
                    "geometry_vector": r.geometry_vector.tolist() if r.geometry_vector is not None else None,
                    "physical_vector": r.physical_vector.tolist() if r.physical_vector is not None else None,
                }
                for r in self.regions.values()
            ],
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LogicChainModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported model format version")
        encoder = default_encoder(int(payload["dimension"]))
        model = cls(
            encoder=encoder,
            dimension=int(payload["dimension"]),
            topn_key=int(payload["topn_key"]),
            topn_value=int(payload["topn_value"]),
            topn_collab=int(payload["topn_collab"]),
            temperature=float(payload["temperature"]),
            merge_threshold=float(payload["merge_threshold"]),
            learning_rate=float(payload["learning_rate"]),
        )
        model.router_weights = np.asarray(payload["router_weights"], dtype=np.float64)
        if model.router_weights.shape != (model.dimension, model.dimension):
            raise ValueError("invalid router weight shape")
        for item in payload["regions"]:
            model.regions[item["region_id"]] = LogicRegion(
                region_id=item["region_id"],
                key_vector=np.asarray(item["key_vector"], dtype=np.float64),
                value_vector=np.asarray(item["value_vector"], dtype=np.float64),
                key_text=item["key_text"],
                content=item["content"],
                capacity=int(item["capacity"]),
                version=int(item["version"]),
                examples=list(item.get("examples", [])),
                claims=list(item.get("claims", [])),
                evidence=list(item.get("evidence", [])),
                geometry_vector=(np.asarray(item["geometry_vector"], dtype=np.float64) if item.get("geometry_vector") is not None else None),
                physical_vector=(np.asarray(item["physical_vector"], dtype=np.float64) if item.get("physical_vector") is not None else None),
            )
        return model


def _claim_relation(left_claims: list[dict], right_claims: list[dict]) -> str:
    """Classify explicit claim overlap without treating mere co-activation as contradiction."""
    left_index = {(c.get("subject"), c.get("predicate")): c.get("object") for c in left_claims}
    right_index = {(c.get("subject"), c.get("predicate")): c.get("object") for c in right_claims}
    shared = left_index.keys() & right_index.keys()
    if not shared:
        return "independent"
    if any(left_index[key] != right_index[key] for key in shared):
        return "conflict"
    return "support"


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)
