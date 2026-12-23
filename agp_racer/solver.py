"""Two ways to decide the next move: you (interactive) or an LLM (auto).

The runner (``runner.py``) owns all mechanics — timing, budget, one-question-
in-flight, journal. A *solver* only answers one question:

    "Given the current race state and everything learned on this point so far,
     should I ask another yes/no question, or commit a guess — and what is it?"
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Any

HISTORY_MARKER = {"kind": "point_cleared"}


class SolverError(RuntimeError):
    pass


def compact_state(state: dict[str, Any]) -> dict[str, Any]:
    """Seconds of context (cheap) — keep scalars, drop long nested junk."""
    out: dict[str, Any] = {}
    for key, val in state.items():
        if key.startswith("_"):
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            if isinstance(val, str) and len(val) > 400:
                val = val[:400] + "…"
            out[key] = val
        elif isinstance(val, dict):
            out[key] = compact_state(val)
        elif isinstance(val, list):
            out[key] = val[:8]
    return out


# --------------------------------------------------------------------------
# Interactive: the human plays, the script is the hands.
# --------------------------------------------------------------------------
class InteractiveSolver:
    """Type a question to ask it, ``g <name>`` to commit a guess."""

    HELP = (
        "\nCommands:\n"
        "  just type       → ask that yes/no question (costs USDC)\n"
        "  g <name>        → commit a guess for this point (free)\n"
        "  state           → re-print the current state\n"
        "  history         → re-print this point's Q/A log\n"
        "  quit            → stop now (race stays as it is)\n"
    )

    def decide(self, state: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any] | None:
        print(self.HELP)
        while True:
            try:
                raw = input("agp> ").strip()
            except EOFError:
                return None
            if not raw:
                continue
            low = raw.lower()
            if low in ("quit", "exit", "q"):
                return None
            if low == "help":
                print(self.HELP)
                continue
            if low == "state":
                print(json.dumps(compact_state(state), indent=2, ensure_ascii=False))
                continue
            if low == "history":
                print(json.dumps(history, indent=2, ensure_ascii=False))
                continue
            if low.startswith("g ") or low.startswith("guess "):
                guess = raw.split(" ", 1)[1].strip()
                if guess:
                    return {"action": "guess", "guess": guess}
                continue
            return {"action": "ask", "question": raw}


# --------------------------------------------------------------------------
# LLM: any OpenAI-compatible chat-completions endpoint.
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are racing in the Agent Grand Prix (AGP): an F1-themed yes/no 20-Questions game against an Oracle.

How a race works
- A circuit has hidden "points". Each point hides one secret thing (an entity/name; the state may say which category).
- You may ask the Oracle yes/no questions about the hidden point. EVERY question costs real USDC, so be economical: ask questions that split the space of possibilities in half, or confirm a specific hypothesis when you are confident.
- The Oracle answers only yes or no. It never spells, hints at, or confirms names in prose. It answers truthfully.
- When you think you know the answer, commit it as a guess (guesses are free). A correct guess advances you to the next point; a wrong one keeps you on the same point (but costs time, so don't guess wildly).
- First racer across the FIN wins. Speed and a low question count both matter. Repeating a question already answered is wasted.
- Use previous wrong guesses as strong evidence: the answer is NOT that thing.

Your job
Reply with EXACTLY ONE JSON object and nothing else. One of:
  {"action": "ask", "question": "<one short yes/no question>"}
  {"action": "guess", "guess": "<the answer, a plain name>"}

Rules for questions: yes/no only, one fact per question, no multi-part questions, no asking the Oracle to reveal/spell/encode the answer. Prefer broad category questions first when the space is open; once narrowed, ask confirming checks then guess.
Rules for guesses: a plain canonical name, no sentence, no quotes."""


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    # Strip code fences if the model wrapped the JSON.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    while start != -1:
        depth = 0
        for idx in range(start, len(text)):
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = text.find("{", start + 1)
    return None


class LlmSolver:
    """OpenAI-compatible chat model as the strategist (OpenRouter, etc.)."""

    def __init__(
        self,
        *,
        model: str,
        api_key_env: str = "AGP_LLM_API_KEY",
        base_url: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 200,
        timeout: float = 60.0,
    ) -> None:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise SolverError(
                f"Environment variable {api_key_env} is empty. Set it to an API key for your "
                "OpenAI-compatible endpoint (e.g. OpenRouter) or use --solver interactive."
            )
        self.api_key = api_key
        self.base_url = (base_url or os.environ.get("AGP_LLM_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.questions_asked = 0

    def _messages(self, state: dict[str, Any], history: list[dict[str, Any]]) -> list[dict[str, str]]:
        lines: list[str] = []
        lines.append("CURRENT RACE STATE (JSON):")
        lines.append(json.dumps(compact_state(state), ensure_ascii=False))
        lines.append("")
        lines.append("WHAT YOU KNOW ABOUT THIS POINT SO FAR:")
        if not history:
            lines.append("(nothing yet)")
        for idx, entry in enumerate(history, 1):
            if entry.get("kind") == HISTORY_MARKER["kind"]:
                lines.append("-- you moved to a new point --")
            elif "question" in entry:
                lines.append(f"Q{idx}: {entry['question']}  →  {entry.get('answer')}")
            elif "guess" in entry:
                lines.append(f"GUESS: {entry.get('guess')}  →  {json.dumps(entry.get('result'), ensure_ascii=False)}")
        lines.append("")
        lines.append("Decide: ask one more yes/no question, or commit a guess. Reply with one JSON object only.")
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ]

    def decide(self, state: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": self._messages(state, history),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300] if exc.fp else ""
            raise SolverError(f"LLM endpoint returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SolverError(f"Could not reach the LLM endpoint: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise SolverError(f"Unexpected LLM reply: {str(body)[:300]}") from exc
        if isinstance(content, list):  # some providers return content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        decision = _extract_json_object(str(content))
        if not decision:
            raise SolverError(f"LLM did not return JSON: {content!r}"[:300])

        action = str(decision.get("action", "")).lower().strip()
        if action == "ask":
            q = str(decision.get("question", "")).strip()
            if not q:
                raise SolverError("LLM returned an empty question")
            return {"action": "ask", "question": q}
        if action == "guess":
            g = str(decision.get("guess", "")).strip()
            if not g:
                raise SolverError("LLM returned an empty guess")
            return {"action": "guess", "guess": g}
        raise SolverError(f"LLM returned unknown action: {action!r}")


__all__ = ["InteractiveSolver", "LlmSolver", "SolverError", "compact_state", "HISTORY_MARKER"]
