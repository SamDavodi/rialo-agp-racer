"""Append-only local journal of everything the assistant does (JSON Lines)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .security import redact_obj

DEFAULT_PATH = Path(os.environ.get("AGP_JOURNAL", "agp-journal.jsonl"))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Journal:
    """Record asks / guesses / registrations so spend is auditable afterwards."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_PATH

    def write(self, kind: str, **fields: Any) -> None:
        entry = {"ts": _now(), "kind": kind}
        entry.update(redact_obj(fields))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    out.append(item)
        return out

    def summary(self) -> dict[str, Any]:
        asks = [e for e in self.entries() if e.get("kind") == "ask"]
        guesses = [e for e in self.entries() if e.get("kind") == "guess"]
        correct = [g for g in guesses if (g.get("result") or {}).get("correct") is True]
        spend = 0.0
        for e in asks:
            try:
                spend += float(e.get("costUsd") or 0)
            except (TypeError, ValueError):
                pass
        return {
            "asks": len(asks),
            "guesses": len(guesses),
            "correct_guesses": len(correct),
            "logged_spend_usd": round(spend, 6),
        }
