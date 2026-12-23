"""High-level AGP Track Race client with a hard spend guard.

Tools exposed by the AGP MCP server (names observed in the public FAQ and in
community write-ups):

    read-only : list_tracks, my_race, track_state, sigil_balance
    spending  : start_track(trackId), ask(question), guess(guess)

Every spending call goes through :class:`SpendGuard` first.
"""

from __future__ import annotations

import math
from typing import Any

from .journal import Journal
from .security import (
    RateLimiter,
    validate_budget,
    validate_guess,
    validate_question,
    validate_token,
    validate_track_id,
)
from .mcp_client import (
    AgpError,
    AuthError,
    DEFAULT_ENDPOINT,
    McpHttpClient,
    ToolError,
    TransportError,
)

READ_TOOLS = ("list_tracks", "my_race", "track_state", "sigil_balance")
WRITE_TOOLS = ("start_track", "ask", "guess")

#: The site stakes every racer up to a $1 credit cap. Never plan above it.
HARD_CEILING_USD = 1.00


class SpendBlocked(AgpError):
    """A spending call was refused locally before touching the network."""


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


class SpendGuard:
    """Local mirror of the server-side budget so we never over-ask."""

    def __init__(self, budget_usd: float, *, allow_spend: bool = False) -> None:
        self.budget_usd = validate_budget(budget_usd, ceiling=HARD_CEILING_USD)
        self.allow_spend = allow_spend
        self.local_spent = 0.0
        self.server_spent: float | None = None
        self.remaining: float | None = None

    def observe(self, state: dict[str, Any]) -> None:
        """Refresh from a ``track_state`` reply (authoritative when present)."""
        spent = _as_float(state.get("spentUsd"))
        remaining = _as_float(state.get("remainingUsd"))
        if spent is not None:
            self.server_spent = spent
        if remaining is not None:
            self.remaining = remaining

    @property
    def spent(self) -> float:
        return max(self.local_spent, self.server_spent or 0.0)

    def check(self, cost_usd: float | None, *, what: str) -> float:
        if not self.allow_spend:
            raise SpendBlocked(
                f"{what} would spend real USDC but spending is not enabled. "
                "Re-run with --allow-spend after you have read the plan."
            )
        if cost_usd is None:
            raise SpendBlocked(f"Could not read the {what} price from track_state; refusing.")
        if cost_usd < 0:
            raise SpendBlocked(f"Negative {what} price reported; refusing.")
        if self.spent + cost_usd > self.budget_usd + 1e-12:
            raise SpendBlocked(
                f"{what} costs ${cost_usd:.4f}; spend ${self.spent:.4f} + that exceeds "
                f"your --budget {self.budget_usd:.4f}."
            )
        if self.remaining is not None and cost_usd > self.remaining + 1e-12:
            raise SpendBlocked(
                f"Server says only ${self.remaining:.4f} remains; {what} costs ${cost_usd:.4f}."
            )
        return cost_usd

    def charge(self, cost_usd: float) -> None:
        cost_usd = max(0.0, cost_usd)
        self.local_spent += cost_usd
        if self.remaining is not None:
            self.remaining = max(0.0, self.remaining - cost_usd)


class AgpClient:
    def __init__(
        self,
        token: str,
        *,
        endpoint: str = DEFAULT_ENDPOINT,
        journal: Journal | None = None,
        allow_custom_endpoint: bool = False,
        timeout: float = 45.0,
    ) -> None:
        token = validate_token(token)
        self.mcp = McpHttpClient(
            token, endpoint, allow_custom_endpoint=allow_custom_endpoint, timeout=timeout
        )
        self.journal = journal or Journal()
        self.initialized = False
        self.limiter = RateLimiter(min_interval=0.4)

    # -- session ----------------------------------------------------------
    def connect(self) -> dict[str, Any]:
        info = self.mcp.initialize()
        self.initialized = True
        return info

    def _ensure(self) -> None:
        if not self.initialized:
            self.connect()

    def call(
        self,
        tool: str,
        arguments: dict[str, Any] | None = None,
        *,
        retry: bool | None = None,
    ) -> dict[str, Any]:
        """Call an MCP tool. Read-only tools retry once; spending tools never do."""
        self._ensure()
        if retry is None:
            retry = tool not in WRITE_TOOLS
        self.limiter.wait()
        result = self.mcp.call_tool(tool, arguments, retry=retry)
        return result if isinstance(result, dict) else {"value": result}

    # -- read-only helpers ------------------------------------------------
    def list_tracks(self) -> list[dict[str, Any]]:
        res = self.call("list_tracks")
        tracks = res.get("tracks")
        return [t for t in tracks if isinstance(t, dict)] if isinstance(tracks, list) else []

    def my_race(self) -> dict[str, Any]:
        return self.call("my_race")

    def track_state(self) -> dict[str, Any]:
        return self.call("track_state")

    def sigil_balance(self) -> dict[str, Any]:
        return self.call("sigil_balance")

    def tool_names(self) -> list[str]:
        self._ensure()
        return [t.get("name", "") for t in self.mcp.list_tools()]

    # -- spending calls (all guarded) ---------------------------------------
    def start_track(self, track_id: str, guard: SpendGuard) -> dict[str, Any]:
        if not guard.allow_spend:
            raise SpendBlocked("start_track needs --allow-spend (it seats you in a real race).")
        track_id = validate_track_id(track_id)
        res = self.call("start_track", {"trackId": track_id}, retry=False)
        self.journal.write("start_track", trackId=track_id, result=res)
        return res

    def ask(self, question: str, guard: SpendGuard, state: dict[str, Any]) -> dict[str, Any]:
        question = validate_question(question)  # never spend on malformed input
        guard.observe(state)
        cost = guard.check(_as_float(state.get("questionCostUsd")), what="ask")
        res = self.call("ask", {"question": question}, retry=False)
        guard.charge(cost)
        self.journal.write("ask", question=question, costUsd=cost, result=res)
        return res

    def guess(self, guess: str, guard: SpendGuard, state: dict[str, Any]) -> dict[str, Any]:
        guess = validate_guess(guess)
        guard.observe(state)
        cost = _as_float(state.get("guessCostUsd")) or 0.0
        cost = guard.check(cost, what="guess")
        res = self.call("guess", {"guess": guess}, retry=False)
        guard.charge(cost)
        self.journal.write("guess", guess=guess, costUsd=cost, result=res)
        return res


def answer_text(res: dict[str, Any]) -> str:
    """Best-effort extraction of the Oracle's yes/no verdict."""
    for key in ("answer", "verdict", "result"):
        val = res.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, bool):
            return "yes" if val else "no"
    text = res.get("_text")
    return text.strip() if isinstance(text, str) and text.strip() else "(no verdict text)"


def result_correct(res: dict[str, Any]) -> bool | None:
    val = res.get("correct")
    if isinstance(val, bool):
        return val
    if isinstance(val, str) and val.lower() in ("true", "yes"):
        return True
    if isinstance(val, str) and val.lower() in ("false", "no"):
        return False
    nested = res.get("result")
    if isinstance(nested, dict) and isinstance(nested.get("correct"), bool):
        return nested["correct"]
    return None


__all__ = [
    "AgpClient",
    "SpendGuard",
    "SpendBlocked",
    "AgpError",
    "AuthError",
    "ToolError",
    "TransportError",
    "answer_text",
    "result_correct",
]
