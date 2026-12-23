"""Command-line entry point for rialo-agp-racer."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .client import (
    AgpClient,
    AgpError,
    AuthError,
    HARD_CEILING_USD,
    SpendBlocked,
    SpendGuard,
    ToolError,
)
from .journal import Journal
from .mcp_client import DEFAULT_ENDPOINT, AmbiguousRequest
from .security import InputError, TokenFormatError, redact
from .runner import play, state_is_live, wait_for_green_flag
from .solver import InteractiveSolver, LlmSolver, SolverError, compact_state

TOKEN_ENV = "AGP_MCP_TOKEN"

PLAN_TEXT = """\
RACE-DAY CHECKLIST (Agent Grand Prix)
-------------------------------------
Before the window opens
  [ ] Your GitHub account is linked on agp.onlatch.com and you are signed in at least once
      (sign-in is gated: you need the builder role in Rialo's Discord; the pass lasts 7 days).
  [ ] On your AGP profile open the MCP panel and copy your personal token (agpm_...).
      Put it in the environment, never in a file you commit:
          export AGP_MCP_TOKEN='agpm_...'
  [ ] Check it works:            agp-racer doctor
  [ ] Look at the agenda:        agp-racer tracks
  [ ] Top up / request funds if the wallet is empty (the site stakes you up to $1).

When a track is announced
  [ ] `agp-racer watch` keeps polling the agenda; when a new track appears note its id.
  [ ] Decide your budget. Each question costs real USDC (about $0.001/ask in the tests).
      Keep --budget below your comfort level; the site cap is $1.
  [ ] Register early inside the window:  agp-racer register <TRACK_ID> --allow-spend
      (seats can be capped; priority seats go to past racers / bug testers).

At the green flag
  [ ] Start the loop:   agp-racer play --solver interactive --allow-spend --budget 0.30
      or with an LLM:   AGP_LLM_API_KEY=... agp-racer play --solver llm --model <model> --allow-spend
  [ ] Ask economical yes/no questions (they cost money), guess as soon as you are confident.
      Wrong guesses are free; a right guess moves you to the next point. Clear every
      point to cross the FIN — first to FIN wins, fewest questions breaks ties.

Afterwards
  [ ] `agp-racer journal` to see what was spent and answered.
  [ ] Remember: AGP never needs your seed phrase or private key. Nobody legitimate does.
"""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load_token(*, required: bool = True) -> str | None:
    token = os.environ.get(TOKEN_ENV, "").strip()
    if token:
        return token
    if not required:
        return None
    print(
        f"error: environment variable {TOKEN_ENV} is empty.\n"
        "  Copy your token from the MCP panel on your AGP profile (it starts with agpm_)\n"
        "  and export it in this terminal only:\n"
        f"      export {TOKEN_ENV}='agpm_...'\n"
        "  Do not paste it into chats, screenshots or committed files.",
        file=sys.stderr,
    )
    raise SystemExit(2)


def make_client(args: argparse.Namespace) -> AgpClient:
    token = load_token(required=True)
    if token is not None:
        from .security import TOKEN_PREFIX
        if not token.startswith(TOKEN_PREFIX):
            print("warning: AGP_MCP_TOKEN does not start with 'agpm_' — double-check you copied the token, not something else.", file=sys.stderr)
    journal = Journal(args.journal) if args.journal else Journal()
    return AgpClient(
        token,
        endpoint=args.endpoint,
        journal=journal,
        allow_custom_endpoint=args.allow_custom_endpoint,
        timeout=args.timeout,
    )


def pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False, default=str)


def _find_time(obj: Any, names: tuple[str, ...]) -> str | None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower().replace("_", "") in {n.lower().replace("_", "") for n in names}:
                if isinstance(v, str):
                    return v
                if isinstance(v, (int, float)) and v > 1_000_000_000:
                    return datetime.fromtimestamp(float(v), tz=timezone.utc).isoformat()
        for v in obj.values():
            found = _find_time(v, names)
            if found:
                return found
    return None


def track_line(track: dict[str, Any], now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    name = track.get("name") or track.get("title") or "(unnamed track)"
    tid = track.get("id") or "?"
    status = track.get("status") or track.get("state") or track.get("phase") or "?"
    starts_at = _find_time(track, ("startsAt", "startTime", "startAt", "startsAtUtc", "scheduledFor"))
    when = ""
    if starts_at:
        try:
            dt = datetime.fromisoformat(starts_at.replace("Z", "+00:00"))
            delta = (dt - now).total_seconds()
            if delta > 0:
                when = f" · starts in {delta/3600:.1f}h ({starts_at})"
            else:
                when = f" · started {-delta/3600:.1f}h ago ({starts_at})"
        except ValueError:
            when = f" · starts {starts_at}"
    return f"- {name}\n    id: {tid}\n    status: {status}{when}"


def describe_tracks(tracks: list[dict[str, Any]]) -> str:
    if not tracks:
        return "No tracks on the agenda right now."
    now = datetime.now(timezone.utc)
    lines = [track_line(t, now) for t in tracks]
    lines.append("")
    lines.append("(status text is shown exactly as the server sent it — `agp-racer tracks --json` for raw fields)")
    return "\n".join(lines)


def looks_joinable(track: dict[str, Any], now: datetime | None = None) -> bool:
    """Loose heuristic only — used to pre-select a track when --track is omitted."""
    now = now or datetime.now(timezone.utc)
    status = str(track.get("status") or track.get("state") or track.get("phase") or "").lower()
    if status in {"open", "upcoming", "scheduled", "registration", "registering", "pending"}:
        return True
    starts_at = _find_time(track, ("startsAt", "startTime", "startAt", "scheduledFor"))
    if starts_at:
        try:
            dt = datetime.fromisoformat(starts_at.replace("Z", "+00:00"))
            return dt > now
        except ValueError:
            return False
    return False


def cmd_doctor(args: argparse.Namespace) -> int:
    client = make_client(args)
    print(f"endpoint : {client.mcp.endpoint}")
    print(f"token    : set in ${TOKEN_ENV} (hidden — never printed)")
    try:
        info = client.connect()
        print("initialize: OK")
        if info:
            print("server   :", pretty(compact_state(info))[:600])
        names = client.tool_names()
        print("tools    :", ", ".join(sorted(n for n in names if n)) or "(none)")
        for required in ("list_tracks", "my_race", "track_state", "sigil_balance", "start_track", "ask", "guess"):
            mark = "✓" if required in names else "✗"
            print(f"   {mark} {required}")
    except AuthError as exc:
        print(f"auth error: {exc}", file=sys.stderr)
        return 3
    except AgpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    return 0


def cmd_tracks(args: argparse.Namespace) -> int:
    client = make_client(args)
    try:
        client.connect()
        tracks = client.list_tracks()
    except AgpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, AuthError) else 4
    if args.json:
        print(pretty(tracks))
    else:
        print(describe_tracks(tracks))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    client = make_client(args)
    try:
        client.connect()
        out: dict[str, Any] = {}
        out["my_race"] = client.my_race()
        try:
            out["track_state"] = client.track_state()
        except AgpError as exc:
            out["track_state_error"] = str(exc)
        try:
            out["sigil_balance"] = client.sigil_balance()
        except AgpError as exc:
            out["sigil_balance_error"] = str(exc)
    except AgpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, AuthError) else 4
    print(pretty(compact_state(out)))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    client = make_client(args)
    seen_path = Path(args.state_file or ".agp-watch.json")
    seen: set[str] = set()
    if seen_path.exists():
        try:
            seen = set(json.loads(seen_path.read_text(encoding="utf-8")).get("seen", []))
        except (json.JSONDecodeError, OSError):
            seen = set()
    try:
        client.connect()
    except AgpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, AuthError) else 4

    iterations = 0
    first = True
    print(f"watching the AGP agenda every {args.interval:.0f}s (Ctrl-C to stop)…")
    try:
        while True:
            iterations += 1
            try:
                tracks = client.list_tracks()
            except AgpError as exc:
                print(f"  (poll failed: {exc})")
                tracks = []
            fresh = [t for t in tracks if str(t.get("id")) not in seen]
            if fresh or first:
                now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                print(f"\n[{now}] {len(tracks)} track(s) on the agenda"
                      + (f" — {len(fresh)} new" if fresh and not first else ""))
                for t in fresh if not first else tracks:
                    print(track_line(t))
            for t in tracks:
                seen.add(str(t.get("id")))
            if tracks:
                seen_path.write_text(json.dumps({"seen": sorted(seen)}), encoding="utf-8")
            first = False
            if args.count and iterations >= args.count:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nstopped watching.")
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    client = make_client(args)
    guard = SpendGuard(args.budget, allow_spend=args.allow_spend)
    try:
        client.connect()
        res = client.start_track(args.track_id, guard)
    except SpendBlocked as exc:
        print(f"blocked: {exc}", file=sys.stderr)
        return 2
    except AgpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, AuthError) else 4
    print("registered. server replied:")
    print(pretty(compact_state(res)))
    return 0


def cmd_play(args: argparse.Namespace) -> int:
    client = make_client(args)
    guard = SpendGuard(args.budget, allow_spend=args.allow_spend)
    try:
        client.connect()
    except AgpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, AuthError) else 4

    # 1. Which run are we playing?
    try:
        race = client.my_race()
        run = race.get("run") if isinstance(race, dict) else None
    except AgpError as exc:
        print(f"error reading my_race: {exc}", file=sys.stderr)
        return 4

    if not run:
        track_id = args.track
        if not track_id:
            try:
                tracks = client.list_tracks()
            except AgpError as exc:
                print(f"error reading list_tracks: {exc}", file=sys.stderr)
                return 4
            print(describe_tracks(tracks))
            candidates = [t for t in tracks if looks_joinable(t)]
            if not candidates:
                print("\nNothing looks open right now. Wait for the next track (`agp-racer watch`) "
                      "or pass --track <id> explicitly.")
                return 0
            track_id = str(candidates[0].get("id"))
            print(f"\nPicked track {track_id} ({candidates[0].get('name', '?')}).")
        if not guard.allow_spend:
            print("dry run: no registration sent. Re-run with --allow-spend to seat yourself.")
            return 0
        try:
            res = client.start_track(track_id, guard)
        except SpendBlocked as exc:
            print(f"blocked: {exc}", file=sys.stderr)
            return 2
        except AgpError as exc:
            print(f"registration failed: {exc}", file=sys.stderr)
            return 4
        print("registered:")
        print(pretty(compact_state(res)))

    # 2. Wait for the green flag.
    try:
        state = client.track_state()
    except AgpError as exc:
        print(f"error reading track_state: {exc}", file=sys.stderr)
        return 4
    if state.get("finished") is True:
        print("This run is already finished.")
        return 0
    if not state_is_live(state) and not args.no_wait:
        print("Seated. Waiting for the green flag…")
        state = wait_for_green_flag(client, timeout_s=args.wait_timeout, poll_s=args.poll)
    if not state_is_live(state):
        print("Race hasn't started yet. Re-run `agp-racer play` once it does.")
        return 0

    # 3. Pick the strategist.
    try:
        if args.solver == "llm":
            model = args.model or os.environ.get("AGP_LLM_MODEL")
            if not model:
                print("error: --solver llm needs --model (or AGP_LLM_MODEL).", file=sys.stderr)
                return 2
            solver = LlmSolver(
                model=model,
                api_key_env=args.llm_api_key_env,
                base_url=args.llm_base_url,
            )
        else:
            solver = InteractiveSolver()
    except SolverError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not guard.allow_spend:
        print("dry run: nothing will be sent (no --allow-spend).")
        print("state:", pretty(compact_state(state)))
        if isinstance(solver, LlmSolver):
            try:
                decision = solver.decide(state, [])
                print("the LLM would try:", pretty(decision))
            except SolverError as exc:
                print(f"(llm dry run failed: {exc})")
        return 0

    print(f"Green flag — playing. budget ${guard.budget_usd:.4f}, "
          f"max {args.max_questions_per_point} questions/point.")
    try:
        play(
            client,
            guard,
            solver,
            journal=client.journal,
            max_questions_per_point=args.max_questions_per_point,
            max_guesses_per_point=args.max_guesses_per_point,
            max_questions_total=args.max_questions_total,
        )
    except SpendBlocked as exc:
        print(f"stopped by budget guard: {exc}", file=sys.stderr)
        return 2
    except ToolError as exc:
        print(f"the server refused a call: {exc}", file=sys.stderr)
        return 4
    except AgpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        print("\nstopped by Ctrl-C — the race stays as it is.")
    print("journal:", pretty(client.journal.summary()))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    print(PLAN_TEXT)
    return 0


def cmd_journal(args: argparse.Namespace) -> int:
    journal = Journal(args.journal) if args.journal else Journal()
    summary = journal.summary()
    print("journal file:", journal.path)
    print(pretty(summary))
    if args.tail:
        for entry in journal.entries()[-args.tail:]:
            print(json.dumps(entry, ensure_ascii=False))
    return 0


def cmd_mcp_config(args: argparse.Namespace) -> int:
    """Print a copy-paste MCP client config for Claude Desktop / Codex / Cursor."""
    token = load_token(required=False) or "agpm_REPLACE_ME"
    cfg = {
        "mcpServers": {
            "agp-track-race": {
                "type": "http",
                "url": args.endpoint if args.endpoint == DEFAULT_ENDPOINT else DEFAULT_ENDPOINT,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }
    }
    print("# paste into your MCP client config (token from the AGP profile page):")
    print(json.dumps(cfg, indent=2))
    print("\n# Codex CLI:  codex mcp add agp-track-race --url https://api.agp.rialo.io/track/mcp "
          "--header 'Authorization: Bearer agpm_...'  then  codex mcp list")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agp-racer",
        description="Companion runner for Rialo's Agent Grand Prix (AGP) — safety-first, budget-capped.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--endpoint", default=os.environ.get("AGP_MCP_ENDPOINT", DEFAULT_ENDPOINT),
                        help=f"AGP MCP endpoint (default: {DEFAULT_ENDPOINT})")
    parser.add_argument("--allow-custom-endpoint", action="store_true",
                        help="allow sending your token to a host other than api.agp.rialo.io (not recommended)")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--journal", default=None, help="path to the JSONL journal (default: agp-journal.jsonl)")

    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="check token, endpoint and available MCP tools")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("tracks", help="list tracks on the AGP agenda")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_tracks)

    p = sub.add_parser("status", help="show my_race, track_state and sigil_balance")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("watch", help="poll the agenda and announce new tracks")
    p.add_argument("--interval", type=float, default=60.0)
    p.add_argument("--count", type=int, default=0, help="stop after N polls (0 = forever)")
    p.add_argument("--state-file", default=".agp-watch.json")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("register", help="seat yourself in a track (spends nothing, but is a real write)")
    p.add_argument("track_id")
    p.add_argument("--budget", type=float, default=0.60)
    p.add_argument("--allow-spend", action="store_true", help="required: confirms the write is intended")
    p.set_defaults(func=cmd_register)

    p = sub.add_parser("play", help="wait for the green flag and play the race")
    p.add_argument("--solver", choices=("interactive", "llm"), default="interactive")
    p.add_argument("--model", default=None, help="LLM model id (for --solver llm)")
    p.add_argument("--llm-base-url", default=None, help="OpenAI-compatible base URL (default OpenRouter)")
    p.add_argument("--llm-api-key-env", default="AGP_LLM_API_KEY")
    p.add_argument("--budget", type=float, default=0.60,
                   help=f"max USDC to spend this session (hard ceiling {HARD_CEILING_USD:.2f})")
    p.add_argument("--allow-spend", action="store_true",
                   help="actually send paid asks / guesses (without it: dry run)")
    p.add_argument("--track", default=None, help="track id to register for if you have no run yet")
    p.add_argument("--no-wait", action="store_true", help="do not wait for the green flag")
    p.add_argument("--poll", type=float, default=5.0)
    p.add_argument("--wait-timeout", type=float, default=3600.0)
    p.add_argument("--max-questions-per-point", type=int, default=8)
    p.add_argument("--max-guesses-per-point", type=int, default=3)
    p.add_argument("--max-questions-total", type=int, default=60)
    p.set_defaults(func=cmd_play)

    p = sub.add_parser("plan", help="print the race-day checklist")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("journal", help="summarise what this tool has done so far")
    p.add_argument("--tail", type=int, default=0)
    p.set_defaults(func=cmd_journal)

    p = sub.add_parser("mcp-config", help="print a copy-paste MCP client config snippet")
    p.set_defaults(func=cmd_mcp_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from .mcp_client import EndpointRejected

    try:
        return int(args.func(args) or 0)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        return 130
    except EndpointRejected as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except AmbiguousRequest as exc:
        print(f"uncertain: {exc}", file=sys.stderr)
        return 5
    except AuthError as exc:
        print(f"auth error: {exc}", file=sys.stderr)
        return 3
    except (TokenFormatError, InputError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    except AgpError as exc:
        print(f"error: {redact(str(exc))}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
