"""Race mechanics: waiting for the green flag and playing a point-by-point loop."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable

from .client import AgpClient, SpendGuard, answer_text, result_correct
from .journal import Journal
from .security import InputError, redact
from .solver import HISTORY_MARKER

LIVE_STATUSES = {"started", "running", "live"}
STARTED_FLAG_KEYS = ("started", "isStarted", "isLive", "live")


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def state_is_live(state: dict[str, Any], now: datetime | None = None) -> bool:
    """Heuristic: has the green flag dropped for this run?

    AGP's own fields are the source of truth; we only read the ones the site
    documents (started / status / phase / startsAt / startsInSeconds).
    """
    if state.get("finished") is True:
        return False
    for key in STARTED_FLAG_KEYS:
        if state.get(key) is True:
            return True
    for key in ("status", "phase", "state"):
        val = state.get(key)
        if isinstance(val, str) and val.strip().lower() in LIVE_STATUSES:
            return True
    secs = state.get("startsInSeconds")
    if isinstance(secs, (int, float)) and secs <= 0:
        return True
    now = now or datetime.now(timezone.utc)
    for key in ("startsAt", "startTime", "start_time", "startAt"):
        dt = _parse_iso(state.get(key))
        if dt is not None and now >= dt:
            return True
    return False


def wait_for_green_flag(
    client: AgpClient,
    *,
    timeout_s: float = 3600.0,
    poll_s: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Poll ``track_state`` until the race goes live or we time out."""
    deadline = clock() + timeout_s
    announced = -1
    while True:
        state = client.track_state()
        if state.get("finished") is True:
            return state
        if state_is_live(state):
            return state
        if clock() >= deadline:
            return state
        secs = state.get("startsInSeconds")
        if isinstance(secs, (int, float)) and int(secs) != announced:
            announced = int(secs)
            say(f"… waiting for the green flag: {announced}s (poll every {poll_s:.0f}s, Ctrl-C to stop)")
        sleep(min(poll_s, max(0.0, deadline - clock())))


def play(
    client: AgpClient,
    guard: SpendGuard,
    solver: Any,
    *,
    journal: Journal | None = None,
    max_questions_per_point: int = 8,
    max_guesses_per_point: int = 3,
    max_questions_total: int = 60,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """The solve loop: look at state → solver decides → ask or guess → repeat."""
    journal = journal or getattr(client, "journal", None) or Journal()
    history: list[dict[str, Any]] = []
    questions_here = 0
    guesses_here = 0
    total_questions = 0
    outcome = "stopped"

    while True:
        state = client.track_state()
        guard.observe(state)

        if state.get("finished") is True:
            outcome = "finished"
            say("🏁 Race is finished — the run is over.")
            break
        if not state_is_live(state):
            outcome = "not_started"
            say("Race has not started yet (no green flag). Re-run `agp-racer play` when it does.")
            break
        if guard.remaining is not None and guard.remaining <= 0:
            outcome = "budget"
            say("Budget exhausted (server says $0 remaining).")
            break
        if guard.spent >= guard.budget_usd:
            outcome = "budget"
            say(f"Your --budget of ${guard.budget_usd:.4f} is spent. Stopping.")
            break

        try:
            decision = solver.decide(state, history)
        except Exception as exc:  # solver errors must never trigger a spend
            outcome = "solver_error"
            say(f"Solver failed, stopping before any spend: {exc}")
            break
        if not decision:
            outcome = "quit"
            say("Stopped by choice.")
            break

        action = decision.get("action")
        if action == "ask":
            if questions_here >= max_questions_per_point:
                outcome = "point_question_limit"
                say(
                    f"Reached --max-questions-per-point ({max_questions_per_point}) on this point. "
                    "Guess it or stop."
                )
                break
            if total_questions >= max_questions_total:
                outcome = "total_question_limit"
                say(f"Reached --max-questions-total ({max_questions_total}). Stopping.")
                break
            question = decision["question"]
            try:
                res = client.ask(question, guard, state)
            except InputError as exc:
                say(f"   rejected before spending: {exc}")
                history.append({"rejected": redact(str(exc))})
                continue
            say(f"❓ ask: {question}")
            verdict = redact(answer_text(res))
            say(f"   → {verdict}")
            history.append({"question": question, "answer": verdict})
            questions_here += 1
            total_questions += 1
            continue

        if action == "guess":
            if guesses_here >= max_guesses_per_point:
                outcome = "point_guess_limit"
                say(f"Reached --max-guesses-per-point ({max_guesses_per_point}) on this point. Stopping.")
                break
            guess = decision["guess"]
            try:
                res = client.guess(guess, guard, state)
            except InputError as exc:
                say(f"   rejected guess: {exc}")
                continue
            say(f"🎯 guess: {guess}")
            ok = result_correct(res)
            say("   → " + ("correct ✅" if ok is True else "wrong ❌" if ok is False else f"unclear: {redact(str(res))[:200]}"))
            history.append({"guess": guess, "result": res})
            guesses_here += 1
            if ok is True:
                history = [{"kind": HISTORY_MARKER["kind"]}]
                questions_here = 0
                guesses_here = 0
                say("   point cleared — moving on.")
            continue

        outcome = "solver_error"
        say(f"Solver returned an unknown decision: {decision!r}")
        break

    summary = {
        "outcome": outcome,
        "questions_asked": total_questions,
        "spent_usd": round(guard.spent, 6),
        "journal": journal.summary(),
    }
    say(
        f"Done ({outcome}). Questions this run: {total_questions}, "
        f"spent ≈ ${summary['spent_usd']:.4f} of ${guard.budget_usd:.4f}."
    )
    return summary
