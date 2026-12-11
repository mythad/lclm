"""Integrated LCLM built on a from-scratch PyTorch causal LM."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import copy
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .torch_backend import ByteTokenizer, CausalLanguageModel, LCLMTrainer, ModelConfig


@dataclass
class TorchRegion:
    region_id: str
    key_text: str
    content: str
    key_vector: torch.Tensor
    value_vector: torch.Tensor | None = None
    claims: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    geometry_vector: torch.Tensor | None = None
    physical_vector: torch.Tensor | None = None
    capacity: int = 1
    version: int = 1

    def __post_init__(self) -> None:
        self.key_vector = F.normalize(torch.as_tensor(self.key_vector, dtype=torch.float32).flatten(), dim=0)
        if self.value_vector is None:
            self.value_vector = self.key_vector.detach().clone()
        else:
            self.value_vector = F.normalize(torch.as_tensor(self.value_vector, dtype=torch.float32).flatten(), dim=0)
        if self.key_vector.numel() != self.value_vector.numel():
            raise ValueError("region key/value dimensions differ")
        for name in ("geometry_vector", "physical_vector"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, F.normalize(torch.as_tensor(value, dtype=torch.float32).flatten(), dim=0))
                if getattr(self, name).numel() != self.key_vector.numel():
                    raise ValueError(f"{name} dimension differs from region key")
        if not self.region_id or not self.key_text.strip() or not self.content.strip():
            raise ValueError("region id, key text and content are required")
        if self.capacity < 1 or self.version < 1:
            raise ValueError("capacity and version must be positive")


class TorchModelAPI:
    def __init__(self, model: TorchLCLM) -> None:
        self.model = model

    @classmethod
    def load(cls, model_path: str | Path, device: str = "cpu") -> "TorchModelAPI":
        return cls(TorchLCLM.load(model_path, device=device))

    def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise TypeError("request must be a dictionary")
        query = request.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("request.query must be a non-empty string")
        return self.model.answer(
            query,
            debug=bool(request.get("debug", False)),
            geometry_vector=request.get("geometry_vector"),
            physical_vector=request.get("physical_vector"),
            max_new_tokens=int(request.get("max_new_tokens", 96)),
        )


class TorchLCLM:
    """From-scratch language model plus internal trainable Key/Value and collaboration."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        config: ModelConfig,
        dimension: int = 128,
        topn_key: int = 50,
        topn_value: int = 8,
        topn_collab: int = 8,
        temperature: float = 1.0,
        merge_threshold: float = 0.72,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if dimension < 4 or min(topn_key, topn_value, topn_collab) < 1 or temperature <= 0:
            raise ValueError("invalid region/routing configuration")
        if not 0 <= merge_threshold <= 1:
            raise ValueError("merge_threshold must be in [0,1]")
        self.device = torch.device(device)
        self.dimension = dimension
        self.key_dimension = config.d_model
        self.value_dimension = dimension
        self.topn_key, self.topn_value, self.topn_collab = topn_key, topn_value, topn_collab
        self.temperature, self.merge_threshold = temperature, merge_threshold
        self.tokenizer = ByteTokenizer()
        self.model = CausalLanguageModel(config)
        self.trainer = LCLMTrainer(self.model, self.tokenizer, device=self.device, seed=seed)
        self.router = nn.Sequential(nn.Linear(dimension + config.d_model, dimension), nn.Tanh(), nn.Linear(dimension, 1)).to(self.device)
        self.feature_projection = nn.Linear(dimension, config.d_model, bias=False).to(self.device)
        self.regions: dict[str, TorchRegion] = {}
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.router_optimizer = torch.optim.AdamW(
            list(self.router.parameters()) + list(self.feature_projection.parameters()), lr=1e-3
        )
        self.value_queries = nn.ParameterDict()
        self.value_optimizer = None
        self.collab_query_projection = nn.Linear(config.d_model, dimension, bias=False).to(self.device)
        self.collaboration = nn.Sequential(nn.Linear(dimension * 2, dimension), nn.Tanh(), nn.Linear(dimension, dimension)).to(self.device)
        self.relation_classifier = nn.Sequential(nn.Linear(dimension * 2, dimension), nn.Tanh(), nn.Linear(dimension, 5)).to(self.device)
        self.collaboration_optimizer = torch.optim.AdamW(
            list(self.collaboration.parameters()) + list(self.collab_query_projection.parameters()), lr=1e-3
        )
        self.relation_optimizer = torch.optim.AdamW(self.relation_classifier.parameters(), lr=1e-3)
        self.relation_labels = {"support": 0, "refine": 1, "depend": 2, "conflict": 3, "independent": 4}
        self.relation_training_steps = 0

    @classmethod
    def create(cls, **kwargs) -> "TorchLCLM":
        hidden = kwargs.pop("hidden_size", 128)
        n_heads = kwargs.pop("n_heads", 4)
        n_layers = kwargs.pop("n_layers", 2)
        max_seq_len = kwargs.pop("max_seq_len", 256)
        dropout = kwargs.pop("dropout", 0.1)
        seed = kwargs.get("seed", 0)
        torch.manual_seed(seed)
        config = ModelConfig(256, hidden, n_heads, n_layers, max_seq_len, dropout)
        return cls(config=config, **kwargs)

    def _encode_text(self, text: str) -> torch.Tensor:
        raw = torch.tensor(self.tokenizer.encode(text), dtype=torch.float32, device=self.device)
        # Deterministic signed feature hashing of byte uni/bi/trigrams into a dense Key query.
        output = torch.zeros(self.dimension, dtype=torch.float32, device=self.device)
        values = raw.to(torch.long).tolist()
        grams = [(v,) for v in values] + [(values[i], values[i + 1]) for i in range(len(values) - 1)]
        for gram in grams:
            h = 2166136261
            for byte in gram:
                h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
            output[h % self.dimension] += 1.0 if (h >> 8) & 1 else -1.0
        return F.normalize(output, dim=0)

    def add_region(self, region: TorchRegion) -> None:
        if region.region_id in self.regions:
            raise ValueError(f"region already exists: {region.region_id}")
        self.regions[region.region_id] = region
        key = nn.Parameter(region.key_vector.detach().clone().to(self.device))
        value = nn.Parameter(region.value_vector.detach().clone().to(self.device))
        self.key_parameters[region.region_id] = key
        self.value_parameters[region.region_id] = value
        self.value_optimizer = torch.optim.AdamW(self.value_parameters.parameters(), lr=1e-3)

    @property
    def key_parameters(self) -> nn.ParameterDict:
        if not hasattr(self, "_key_parameters"):
            self._key_parameters = nn.ParameterDict()
        return self._key_parameters

    @property
    def value_parameters(self) -> nn.ParameterDict:
        if not hasattr(self, "_value_parameters"):
            self._value_parameters = nn.ParameterDict()
        return self._value_parameters

    def _key_query(self, query: str, geometry_vector=None, physical_vector=None) -> torch.Tensor:
        text_vector = self._encode_text(query)
        projection = self.feature_projection
        q = F.normalize(projection(text_vector), dim=0)
        for feature in (geometry_vector, physical_vector):
            if feature is not None:
                v = F.normalize(torch.as_tensor(feature, dtype=torch.float32, device=self.device).flatten(), dim=0)
                if v.numel() != self.dimension:
                    raise ValueError("geometry/physical feature dimension mismatch")
                q = F.normalize(q + v, dim=0)
        return q

    def route(self, query: str, geometry_vector=None, physical_vector=None) -> list[tuple[str, float]]:
        if not self.regions:
            return []
        query_model = self._key_query(query, geometry_vector, physical_vector)
        ids = list(self.regions)
        keys = torch.stack([self.key_parameters[rid] for rid in ids])
        scores = self.router(torch.cat((keys, query_model.expand(len(ids), -1)), dim=-1)).squeeze(-1)
        count = min(self.topn_key, len(ids))
        order = torch.argsort(scores, descending=True, stable=True)[:count]
        return [(ids[int(i)], float(scores[i].detach().cpu())) for i in order]

    def train_router(self, query: str, positive_region_id: str, negative_region_ids: list[str] | None = None) -> float:
        if positive_region_id not in self.regions:
            raise KeyError(positive_region_id)
        negatives = negative_region_ids or [rid for rid in self.regions if rid != positive_region_id]
        ids = [positive_region_id] + [rid for rid in negatives if rid in self.regions and rid != positive_region_id]
        if len(ids) < 2:
            raise ValueError("router training requires a positive and at least one negative region")
        query_model = self._key_query(query)
        keys = torch.stack([self.key_parameters[rid] for rid in ids])
        scores = self.router(torch.cat((keys, query_model.expand(len(ids), -1)), dim=-1)).squeeze(-1)
        loss = F.cross_entropy(scores.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=self.device))
        self.router_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.router_optimizer.step()
        return float(loss.detach().cpu())

    @staticmethod
    def format_reader_example(example: dict[str, Any]) -> str:
        required = {"query", "context", "claims", "evidence"}
        if not required.issubset(example):
            raise ValueError(f"reader example missing fields: {sorted(required - set(example))}")
        request = {"query": example["query"], "context": example["context"]}
        target = {"claims": example["claims"], "evidence": example["evidence"]}
        return "\n".join((
            "### Reader task",
            json.dumps(request, ensure_ascii=False, sort_keys=True),
            "### Structured response",
            json.dumps(target, ensure_ascii=False, sort_keys=True),
        ))

    def train_value_reader(self, examples: list[dict[str, Any]], steps: int = 20) -> list[float]:
        if not examples:
            raise ValueError("reader training examples must not be empty")
        pairs = []
        for example in examples:
            prompt, response = self.format_reader_example(example).split("\n### Structured response\n", 1)
            pairs.append((prompt, response))
        return self.trainer.train_pairs(pairs, steps=steps)

    @staticmethod
    def parse_structured_response(text: str) -> dict[str, Any]:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise ValueError("no JSON object found")
        payload = json.loads(text[start : end + 1])
        if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list) or not isinstance(payload.get("evidence"), list):
            raise ValueError("structured response must contain claims and evidence arrays")
        for claim in payload["claims"]:
            if not isinstance(claim, dict) or not all(isinstance(claim.get(k), str) for k in ("subject", "predicate", "object")):
                raise ValueError("claim must contain string subject, predicate and object")
        if not all(isinstance(item, str) for item in payload["evidence"]):
            raise ValueError("evidence entries must be strings")
        return payload

    def train_text(self, text: str, steps: int = 100, progress_callback=None) -> list[float]:
        # LM optimizer owns only LM parameters; router/value/collaboration are isolated.
        return self.trainer.train_text(text, steps=steps, progress_callback=progress_callback)

    def evaluate_text(self, text: str) -> float:
        return self.trainer.evaluate_text(text)

    def generate(self, prompt: str = "", max_new_tokens: int = 100, temperature: float = 0.8, top_k: int | None = None) -> str:
        return self.trainer.generate(prompt, max_new_tokens, temperature, top_k)

    def train_value(self, region_id: str, target_vector: torch.Tensor, steps: int = 1) -> float:
        if region_id not in self.regions:
            raise KeyError(region_id)
        param = self.value_parameters[region_id]
        target = F.normalize(torch.as_tensor(target_vector, dtype=torch.float32, device=self.device), dim=0)
        if target.numel() != self.dimension:
            raise ValueError("target vector dimension mismatch")
        loss_value = 0.0
        for _ in range(steps):
            loss = 1.0 - F.cosine_similarity(param, target, dim=0)
            self.value_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.value_optimizer.step()
            loss_value = float(loss.detach().cpu())
        return loss_value

    def _relation_logits(self, left_id: str, right_id: str) -> torch.Tensor:
        left = self.value_parameters[left_id]
        right = self.value_parameters[right_id]
        return self.relation_classifier(torch.cat((left, right), dim=-1))

    def relation_loss(self, left_id: str, right_id: str, relation: str) -> float:
        if left_id not in self.regions or right_id not in self.regions:
            raise KeyError("unknown region id")
        if relation not in self.relation_labels:
            raise ValueError(f"unknown relation: {relation}")
        logits = self._relation_logits(left_id, right_id)
        target = torch.tensor([self.relation_labels[relation]], device=self.device)
        return float(F.cross_entropy(logits.unsqueeze(0), target).detach().cpu())

    def train_relation(self, left_id: str, right_id: str, relation: str) -> float:
        if left_id not in self.regions or right_id not in self.regions:
            raise KeyError("unknown region id")
        if relation not in self.relation_labels:
            raise ValueError(f"unknown relation: {relation}")
        logits = self._relation_logits(left_id, right_id)
        target = torch.tensor([self.relation_labels[relation]], device=self.device)
        loss = F.cross_entropy(logits.unsqueeze(0), target)
        self.relation_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.relation_optimizer.step()
        self.relation_training_steps += 1
        return float(loss.detach().cpu())

    @torch.no_grad()
    def _predict_relation(self, left_id: str, right_id: str) -> str:
        logits = self._relation_logits(left_id, right_id)
        label_id = int(torch.argmax(logits).item())
        return next(label for label, idx in self.relation_labels.items() if idx == label_id)

    def collaborate(self, region_ids: list[str], query: str) -> list[dict[str, Any]]:
        if not region_ids:
            return []
        query_state = self.collab_query_projection(self._encode_text(query))
        messages = []
        for rid in region_ids[: self.topn_collab]:
            region = self.regions[rid]
            value = self.value_parameters[rid]
            updated = self.collaboration(torch.cat((value, query_state), dim=-1))
            messages.append({"region_id": rid, "state": updated, "claims": region.claims, "evidence": region.evidence})
        for i, message in enumerate(messages):
            relations = []
            for other in messages:
                if other["region_id"] == message["region_id"]:
                    continue
                relation = self._predict_relation(message["region_id"], other["region_id"])
                relations.append({"region_id": other["region_id"], "type": relation})
            message["relations"] = relations
        return messages

    def _claims(self, region_ids: list[str], messages: list[dict[str, Any]] | None = None) -> tuple[list[dict], list[str], list[str]]:
        claims, evidence, conflicts = [], [], []
        for rid in region_ids:
            region = self.regions[rid]
            claims.extend(region.claims)
            evidence.extend(region.evidence)
        seen: set[str] = set()
        unique = []
        for claim in claims:
            key = json.dumps(claim, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            unique.append(claim)
        if messages:
            relation_by_pair = {
                (m["region_id"], rel["region_id"]): rel["type"]
                for m in messages for rel in m.get("relations", [])
            }
            for i, left in enumerate(unique):
                left_region = next((rid for rid in region_ids if left in self.regions[rid].claims), None)
                for right in unique[i + 1 :]:
                    right_region = next((rid for rid in region_ids if right in self.regions[rid].claims), None)
                    if left_region and right_region and relation_by_pair.get((left_region, right_region)) == "conflict":
                        conflicts.extend((left_region, right_region))
        else:
            # Conservative fallback: same slot with distinct values is only a candidate conflict.
            for i, left in enumerate(unique):
                for right in unique[i + 1 :]:
                    same_slot = (left.get("subject"), left.get("predicate")) == (right.get("subject"), right.get("predicate"))
                    if same_slot and left.get("object") != right.get("object"):
                        conflicts.append("unresolved_claim_pair")
        return unique, list(dict.fromkeys(evidence)), list(dict.fromkeys(conflicts))

    def answer(self, query: str, debug: bool = False, geometry_vector=None, physical_vector=None, max_new_tokens: int = 96) -> dict:
        routed = self.route(query, geometry_vector, physical_vector)
        region_ids = [rid for rid, _ in routed[: self.topn_value]]
        messages = self.collaborate(region_ids, query)
        claims, evidence, conflicts = self._claims(region_ids, messages)
        facts = " ".join(self.regions[rid].content for rid in region_ids)
        prompt = f"Question: {query}\nContext: {facts}\nReturn JSON with keys claims (subject,predicate,object) and evidence (source ids).\nStructured response:"
        raw = self.trainer.generate(prompt, max_new_tokens=max_new_tokens, top_k=40)
        try:
            structured = self.parse_structured_response(raw)
            claims.extend(structured["claims"])
            evidence.extend(structured["evidence"])
            parse_error = None
        except (ValueError, json.JSONDecodeError) as exc:
            structured = {"claims": [], "evidence": []}
            parse_error = str(exc)
        # Surface language answer is separately generated from question and supported facts.
        answer_prompt = f"Question: {query}\nSupported facts: {facts}\nAnswer:"
        answer = self.trainer.generate(answer_prompt, max_new_tokens=max_new_tokens, top_k=40)
        if conflicts:
            answer += "\n注意：相关知识区域存在冲突，需核对来源或条件。"
        result: dict[str, Any] = {"answer": answer}
        if debug:
            result["trace"] = {
                "activated_keys": [{"region_id": rid, "score": score} for rid, score in routed],
                "value_messages": [{"region_id": m["region_id"], "claims": m["claims"], "evidence": m["evidence"], "relations": m["relations"]} for m in messages],
                "plan": {"intent": "respond", "claims": claims, "dependencies": [], "evidence": evidence, "uncertainty": ["conflicting claims"] if conflicts else []},
                "verification": {"consistent": not conflicts, "answer_nonempty": bool(answer.strip()), "conflicts": conflicts},
                "topn_key": self.topn_key, "topn_value": self.topn_value, "topn_collab": self.topn_collab,
            }
        return result

    def ingest(self, key_text: str, content: str, claims=None, evidence=None) -> str:
        query = self._encode_text(key_text)
        best_id, best_similarity = None, -1.0
        for rid, key in self.key_parameters.items():
            similarity = float(F.cosine_similarity(query, key.detach(), dim=0).cpu())
            if similarity > best_similarity:
                best_id, best_similarity = rid, similarity
        if best_id is not None and best_similarity >= self.merge_threshold:
            region = self.regions[best_id]
            region.content += "\n" + content
            region.claims.extend(claims or [])
            region.evidence.extend(evidence or [])
            region.capacity = max(region.capacity + 1, math.ceil(region.capacity * 1.5))
            region.version += 1
            with torch.no_grad():
                self.key_parameters[best_id].copy_(F.normalize(self.key_parameters[best_id] * region.capacity + query, dim=0))
            return best_id
        base = f"region_{len(self.regions) + 1:06d}"
        self.add_region(TorchRegion(base, key_text, content, query.cpu(), claims=claims or [], evidence=evidence or []))
        return base

    def ingest_batch(self, items: list[dict[str, Any]], regression_gate=None) -> list[str]:
        if not items:
            return []
        seen_keys = set()
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("key_text"), str) or not item["key_text"].strip():
                raise ValueError("each ingest item requires non-empty key_text")
            if not isinstance(item.get("content"), str) or not item["content"].strip():
                raise ValueError("each ingest item requires non-empty content")
            normalized_key = " ".join(item["key_text"].split()).casefold()
            if normalized_key in seen_keys:
                raise ValueError("duplicate key_text within one incremental batch")
            seen_keys.add(normalized_key)
        snapshot = {
            "regions": copy.deepcopy(self.regions),
            "keys": {rid: parameter.detach().clone() for rid, parameter in self.key_parameters.items()},
            "values": {rid: parameter.detach().clone() for rid, parameter in self.value_parameters.items()},
        }
        added = []
        try:
            for item in items:
                added.append(self.ingest(
                    item["key_text"], item["content"],
                    claims=item.get("claims"), evidence=item.get("evidence"),
                ))
            if regression_gate is not None and not regression_gate(self):
                raise RuntimeError("incremental update rejected by regression gate")
            return added
        except Exception:
            self.regions = snapshot["regions"]
            for rid in list(self.key_parameters.keys()):
                del self.key_parameters[rid]
            for rid, value in snapshot["keys"].items():
                self.key_parameters[rid] = nn.Parameter(value.to(self.device))
            for rid in list(self.value_parameters.keys()):
                del self.value_parameters[rid]
            for rid, value in snapshot["values"].items():
                self.value_parameters[rid] = nn.Parameter(value.to(self.device))
            self.value_optimizer = torch.optim.AdamW(self.value_parameters.parameters(), lr=1e-3) if self.regions else None
            raise

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "config": asdict(self.model.config),
            "dimension": self.dimension,
            "topn": [self.topn_key, self.topn_value, self.topn_collab],
            "temperature": self.temperature,
            "merge_threshold": self.merge_threshold,
            "lm": self.model.state_dict(),
            "lm_optimizer": self.trainer.optimizer.state_dict(),
            "lm_step": self.trainer.step,
            "router": self.router.state_dict(),
            "feature_projection": self.feature_projection.state_dict(),
            "router_optimizer": self.router_optimizer.state_dict(),
            "collaboration": self.collaboration.state_dict(),
            "collab_query_projection": self.collab_query_projection.state_dict(),
            "collaboration_optimizer": self.collaboration_optimizer.state_dict(),
            "relation_classifier": self.relation_classifier.state_dict(),
            "relation_optimizer": self.relation_optimizer.state_dict(),
            "relation_training_steps": self.relation_training_steps,
            "value_optimizer": self.value_optimizer.state_dict() if self.value_optimizer is not None else None,
            "regions": [{
                "region_id": r.region_id, "key_text": r.key_text, "content": r.content,
                "key_vector": r.key_vector.cpu(), "value_vector": self.value_parameters[r.region_id].detach().cpu(),
                "claims": r.claims, "evidence": r.evidence, "capacity": r.capacity, "version": r.version,
                "geometry_vector": r.geometry_vector.cpu() if r.geometry_vector is not None else None,
                "physical_vector": r.physical_vector.cpu() if r.physical_vector is not None else None,
            } for r in self.regions.values()],
        }
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
            temp_path = Path(f.name)
        try:
            torch.save(payload, temp_path)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "TorchLCLM":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported model format version")
        model = cls(
            ModelConfig(**payload["config"]), dimension=int(payload["dimension"]),
            topn_key=int(payload["topn"][0]), topn_value=int(payload["topn"][1]),
            topn_collab=int(payload["topn"][2]), temperature=float(payload["temperature"]),
            merge_threshold=float(payload["merge_threshold"]), device=device,
        )
        model.model.load_state_dict(payload["lm"])
        model.trainer.optimizer.load_state_dict(payload["lm_optimizer"])
        model.trainer.step = int(payload["lm_step"])
        model.router.load_state_dict(payload["router"])
        model.feature_projection.load_state_dict(payload["feature_projection"])
        model.router_optimizer.load_state_dict(payload["router_optimizer"])
        model.collaboration.load_state_dict(payload["collaboration"])
        model.collab_query_projection.load_state_dict(payload["collab_query_projection"])
        model.collaboration_optimizer.load_state_dict(payload["collaboration_optimizer"])
        model.relation_classifier.load_state_dict(payload["relation_classifier"])
        model.relation_optimizer.load_state_dict(payload["relation_optimizer"])
        model.relation_training_steps = int(payload["relation_training_steps"])
        for item in payload["regions"]:
            region = TorchRegion(
                item["region_id"], item["key_text"], item["content"], item["key_vector"], item["value_vector"],
                item["claims"], item["evidence"], item["geometry_vector"], item["physical_vector"],
                int(item["capacity"]), int(item["version"]),
            )
            model.add_region(region)
        if payload.get("value_optimizer") is not None and model.value_optimizer is not None:
            model.value_optimizer.load_state_dict(payload["value_optimizer"])
        return model
