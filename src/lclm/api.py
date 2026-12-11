"""Small synchronous API facade matching the design document interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .model import LogicChainModel


class LogicChainAPI:
    def __init__(self, model: LogicChainModel) -> None:
        self.model = model

    @classmethod
    def load(cls, model_path: str | Path) -> "LogicChainAPI":
        return cls(LogicChainModel.load(model_path))

    def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise TypeError("request must be a dictionary")
        query = request.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("request.query must be a non-empty string")
        geometry = request.get("geometry_vector")
        physical = request.get("physical_vector")
        return self.model.answer(
            query=query,
            debug=bool(request.get("debug", False)),
            geometry_vector=geometry,
            physical_vector=physical,
        )
