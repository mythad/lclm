"""Dependency-free BM25 retrieval for assistant turns in local chat corpora."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Iterable, Sequence

_TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[a-z0-9]+", re.IGNORECASE)
_STOPWORDS = set("我你他她它我们你们他们的了是有在和与及怎么如何怎样什么最近今天现在一个这个那个可以是否想请问总是感觉觉得不知道很都吗呢啊吧被把对就而但还也" )


def _tokens(text: str) -> list[str]:
    tokens = []
    for match in _TOKEN_RE.finditer(text):
        value = match.group(0).casefold()
        if all("\u3400" <= char <= "\u9fff" for char in value):
            tokens.extend(char for char in value if char not in _STOPWORDS)
            tokens.extend(value[index:index + 2] for index in range(len(value) - 1)
                          if value[index] not in _STOPWORDS and value[index + 1] not in _STOPWORDS)
        else:
            tokens.append(value)
    return tokens


def _normalize(text: str) -> str:
    return "".join(char.casefold() for char in text if char.isalnum())


def _overlap_score(query: Sequence[str], candidate: Sequence[str]) -> float:
    q_counts, c_counts = Counter(query), Counter(candidate)
    overlap = sum(min(count, c_counts[token]) for token, count in q_counts.items())
    return overlap / max(1, len(query))


@dataclass(frozen=True)
class _Document:
    query: str
    response: str
    tokens: tuple[str, ...]
    frequencies: Counter[str]
    source_id: str | None = None


class ChatRetriever:
    """BM25 top-k over user/assistant pairs with a conservative abstention score."""

    def __init__(self, documents: Iterable[tuple[str, str] | tuple[str, str, str | None]]) -> None:
        self.documents: list[_Document] = []
        self.exact_queries: dict[str, int] = {}
        for item in documents:
            query, response = item[:2]
            source_id = item[2] if len(item) > 2 else None
            q, r = query.strip(), response.strip()
            if q and r:
                tokens = tuple(_tokens(q))
                normalized_query = _normalize(q)
                if normalized_query:
                    self.exact_queries.setdefault(normalized_query, len(self.documents))
                self.documents.append(_Document(q, r, tokens, Counter(tokens), source_id))
        self.document_frequency: Counter[str] = Counter()
        self.postings: dict[str, list[int]] = {}
        self.lengths: list[int] = []
        self.average_length = 0.0
        if self.documents:
            self._rebuild_index()
            self.average_length = sum(len(document.tokens) for document in self.documents) / len(self.documents)

    def _rebuild_index(self) -> None:
        self.document_frequency = Counter()
        self.postings = {}
        self.lengths = [max(1, len(document.tokens)) for document in self.documents]
        for index, document in enumerate(self.documents):
            for token in set(document.tokens):
                self.document_frequency[token] += 1
                self.postings.setdefault(token, []).append(index)

    @classmethod
    def from_conversations(cls, conversations: Iterable[str | tuple[str, str | None]]) -> "ChatRetriever":
        pairs: list[tuple[str, str]] = []
        source_ids: list[str | None] = []
        for item in conversations:
            conversation, source_id = item if isinstance(item, tuple) else (item, None)
            current_user: list[str] = []
            for line in conversation.splitlines():
                if line.startswith("<user>"):
                    if current_user:
                        current_user = []
                    current_user.append(line[len("<user>"):].strip())
                elif line.startswith("<assistant>") and current_user:
                    response = line[len("<assistant>"):].strip()
                    if response:
                        pairs.append(("\n".join(current_user), response))
                        source_ids.append(source_id)
                    current_user = []
                elif current_user:
                    current_user.append(line)
        return cls((query, response, source_id) for (query, response), source_id in zip(pairs, source_ids))

    def search(self, query: str, limit: int = 3, min_score: float = 0.15) -> dict | None:
        terms = _tokens(query)
        if not terms or not self.documents:
            return None
        if limit < 1 or min_score < 0:
            raise ValueError("limit must be positive and min_score non-negative")
        exact_index = self.exact_queries.get(_normalize(query))
        if exact_index is not None:
            exact = self.documents[exact_index]
            return {"query": exact.query, "response": exact.response, "score": 1.0,
                    "margin": 1.0, "index": exact_index, "source_id": exact.source_id,
                    "exact": True, "alternatives": [{"query": exact.query, "score": 1.0}]}
        count = len(self.documents)
        average = max(1.0, self.average_length)
        query_counts = Counter(terms)
        candidate_terms = sorted(query_counts, key=lambda term: self.document_frequency.get(term, count))[:6]
        candidate_ids: set[int] = set()
        for term in candidate_terms:
            for index in self.postings.get(term, ()):
                candidate_ids.add(index)
                if len(candidate_ids) >= 1000:
                    break
            if len(candidate_ids) >= 1000:
                break
        lexical_scores: dict[int, float] = {}
        for index in candidate_ids:
            frequencies = self.documents[index].frequencies
            for term, query_frequency in query_counts.items():
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                inverse = math.log1p((count - self.document_frequency[term] + 0.5) / (self.document_frequency[term] + 0.5))
                query_weight = inverse * (1.0 + math.log1p(query_frequency - 1))
                length = self.lengths[index]
                denominator = frequency + 1.2 * (0.25 + 0.75 * length / average)
                lexical_scores[index] = lexical_scores.get(index, 0.0) + query_weight * frequency * 2.2 / denominator
        if not lexical_scores:
            return None
        scored = []
        query_idf = {term: math.log1p((count - self.document_frequency.get(term, 0) + 0.5) /
                                      (self.document_frequency.get(term, 0) + 0.5))
                     for term in query_counts}
        total_query_weight = sum(query_idf.values()) or 1.0
        for index, score in lexical_scores.items():
            document = self.documents[index]
            matched_weight = sum(weight for term, weight in query_idf.items() if document.frequencies.get(term, 0))
            normalized = matched_weight / total_query_weight
            scored.append((normalized, index, document))
        scored.sort(key=lambda row: row[0], reverse=True)
        best_score, best_index, best = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        if best_score < min_score or (len(scored) > 1 and best_score - second_score < 0.03):
            return None
        return {"query": best.query, "response": best.response, "score": best_score,
                "margin": best_score - second_score, "index": best_index, "source_id": best.source_id,
                "exact": False, "alternatives": [{"query": row[2].query, "score": row[0]} for row in scored[:limit]]}

    def to_json(self) -> dict:
        return {"version": 1, "documents": [{"query": d.query, "response": d.response, "source_id": d.source_id} for d in self.documents]}

    @classmethod
    def from_json(cls, payload: dict) -> "ChatRetriever":
        if payload.get("version") != 1 or not isinstance(payload.get("documents"), list):
            raise ValueError("unsupported retrieval index")
        return cls((item["query"], item["response"], item.get("source_id")) for item in payload["documents"])

    def add(self, query: str, response: str, source_id: str | None = None) -> None:
        """Append a reviewed, source-attributed pair and rebuild BM25 statistics."""
        if not query.strip() or not response.strip():
            raise ValueError("query and response are required")
        tokens = tuple(_tokens(query))
        normalized_query = _normalize(query)
        if normalized_query:
            self.exact_queries.setdefault(normalized_query, len(self.documents))
        self.documents.append(_Document(query.strip(), response.strip(), tokens, Counter(tokens), source_id))
        self._rebuild_index()
        self.average_length = sum(len(document.tokens) for document in self.documents) / len(self.documents)
