import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agp_racer.client import SpendBlocked, SpendGuard, answer_text, result_correct  # noqa: E402
from agp_racer.mcp_client import (  # noqa: E402
    EndpointRejected,
    ToolError,
    check_endpoint,
    parse_sse_messages,
    unpack_tool_result,
)
from agp_racer.runner import play, state_is_live  # noqa: E402
from agp_racer.solver import _extract_json_object  # noqa: E402


class McpParsingTests(unittest.TestCase):
    def test_sse_single_response(self):
        body = (
            "event: message\n"
            'data: {"jsonrpc":"2.0","id":3,"result":{"tools":[{"name":"ask"}]}}\n'
            "\n"
            "event: message\n"
            'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
        )
        msgs = parse_sse_messages(body)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["id"], 3)
        self.assertIn("tools", msgs[0]["result"])

    def test_sse_multiline_data(self):
        body = 'data: {"jsonrpc":"2.0",\ndata: "id":1,"result":{"ok":true}}\n\n'
        msgs = parse_sse_messages(body)
        self.assertEqual(msgs[0]["result"], {"ok": True})

    def test_unpack_json_text(self):
        res = {"content": [{"type": "text", "text": '{"answer":"yes"}'}], "isError": False}
        self.assertEqual(unpack_tool_result(res)["answer"], "yes")

    def test_unpack_error_raises(self):
        res = {"content": [{"type": "text", "text": "you hit the spend cap"}], "isError": True}
        with self.assertRaises(ToolError):
            unpack_tool_result(res)

    def test_unpack_plain_text(self):
        res = {"content": [{"type": "text", "text": "plain hello"}]}
        self.assertEqual(unpack_tool_result(res)["_text"], "plain hello")


class EndpointTests(unittest.TestCase):
    def test_trusted_endpoint_ok(self):
        self.assertEqual(check_endpoint("https://api.agp.rialo.io/track/mcp"),
                         "https://api.agp.rialo.io/track/mcp")

    def test_other_host_rejected(self):
        with self.assertRaises(EndpointRejected):
            check_endpoint("https://api.agp.rialo.io.evil.example/track/mcp")

    def test_http_rejected(self):
        with self.assertRaises(EndpointRejected):
            check_endpoint("http://api.agp.rialo.io/track/mcp")

    def test_override_flag(self):
        self.assertIn("localhost", check_endpoint("https://localhost:8443/mcp", allow_custom_endpoint=True))


class SpendGuardTests(unittest.TestCase):
    def test_blocks_without_allow(self):
        g = SpendGuard(0.5)
        with self.assertRaises(SpendBlocked):
            g.check(0.001, what="ask")

    def test_blocks_unknown_cost(self):
        g = SpendGuard(0.5, allow_spend=True)
        with self.assertRaises(SpendBlocked):
            g.check(None, what="ask")

    def test_budget_ceiling(self):
        g = SpendGuard(0.01, allow_spend=True)
        g.charge(0.009)
        with self.assertRaises(SpendBlocked):
            g.check(0.005, what="ask")

    def test_budget_cannot_exceed_site_cap(self):
        with self.assertRaises(ValueError):
            SpendGuard(5.0, allow_spend=True)

    def test_server_remaining_respected(self):
        g = SpendGuard(1.0, allow_spend=True)
        g.observe({"spentUsd": 0.2, "remainingUsd": 0.0005})
        with self.assertRaises(SpendBlocked):
            g.check(0.001, what="ask")


class StateTests(unittest.TestCase):
    def test_live_flags(self):
        self.assertTrue(state_is_live({"started": True, "finished": False}))
        self.assertTrue(state_is_live({"status": "started"}))
        self.assertFalse(state_is_live({"started": False}))
        self.assertFalse(state_is_live({"started": True, "finished": True}))
        self.assertTrue(state_is_live({"startsInSeconds": 0}))

    def test_starts_at_in_past(self):
        now = datetime(2026, 7, 22, 17, 0, tzinfo=timezone.utc)
        self.assertTrue(state_is_live({"startsAt": "2026-07-22T16:45:00Z"}, now))
        self.assertFalse(state_is_live({"startsAt": "2026-07-22T18:45:00Z"}, now))


class AnswerTests(unittest.TestCase):
    def test_answer_text(self):
        self.assertEqual(answer_text({"answer": "No"}), "No")
        self.assertEqual(answer_text({"_text": "yes"}), "yes")

    def test_result_correct(self):
        self.assertTrue(result_correct({"correct": True}))
        self.assertFalse(result_correct({"correct": False}))
        self.assertIsNone(result_correct({"advanced": "maybe"}))


class JsonExtractTests(unittest.TestCase):
    def test_fenced_json(self):
        text = 'Sure!\n```json\n{"action":"ask","question":"Is it an animal?"}\n```'
        self.assertEqual(_extract_json_object(text)["action"], "ask")

    def test_json_with_prose(self):
        text = 'I will guess now: {"action": "guess", "guess": "Rialo"} thanks'
        self.assertEqual(_extract_json_object(text)["guess"], "Rialo")


def self_tmp():
    import tempfile
    return tempfile.mkdtemp(prefix="agp-test-")


class FakeClient:
    """In-memory stand-in for AgpClient used to test the solve loop."""

    def __init__(self):
        from agp_racer.journal import Journal
        self.journal = Journal(Path(self_tmp()) / "j.jsonl")
        self.spent = 0.0
        self.calls = []
        self.state = {
            "trackId": "t1", "started": True, "finished": False,
            "spentUsd": 0.0, "remainingUsd": 0.4,
            "questionCostUsd": 0.01, "guessCostUsd": 0.0,
        }

    def track_state(self):
        return dict(self.state)

    def ask(self, question, guard, state):
        guard.check(0.01, what="ask")
        self.calls.append(("ask", question))
        guard.charge(0.01)
        self.state["spentUsd"] += 0.01
        self.state["remainingUsd"] -= 0.01
        return {"answer": "yes"}

    def guess(self, guess, guard, state):
        guard.check(0.0, what="guess")
        self.calls.append(("guess", guess))
        if guess == "right":
            self.state["finished"] = True
            return {"correct": True}
        return {"correct": False}


class ScriptedSolver:
    def __init__(self, decisions):
        self.decisions = list(decisions)

    def decide(self, state, history):
        if not self.decisions:
            return None
        item = self.decisions.pop(0)
        if callable(item):
            return item(history)
        return item


class LoopTests(unittest.TestCase):
    def test_ask_then_wrong_guess_then_right(self):
        client = FakeClient()
        guard = SpendGuard(0.4, allow_spend=True)
        guard.allow_spend = True
        seen_history = []

        def check_history(history):
            seen_history.extend(history)
            return {"action": "guess", "guess": "right"}

        solver = ScriptedSolver([
            {"action": "ask", "question": "Is it alive?"},
            {"action": "guess", "guess": "wrong"},
            check_history,
        ])
        out = play(client, guard, solver, say=lambda *_: None)
        self.assertEqual(out["outcome"], "finished")
        self.assertEqual([c[0] for c in client.calls], ["ask", "guess", "guess"])
        self.assertTrue(any(h.get("guess") == "wrong" for h in seen_history))
        self.assertAlmostEqual(guard.spent, 0.01)

    def test_budget_stops_before_spending_over(self):
        client = FakeClient()
        guard = SpendGuard(0.015, allow_spend=True)
        solver = ScriptedSolver([
            {"action": "ask", "question": "q1"},
            {"action": "ask", "question": "q2"},
        ])
        with self.assertRaises(SpendBlocked):
            play(client, guard, solver, say=lambda *_: None)

    def test_question_limit_per_point(self):
        client = FakeClient()
        guard = SpendGuard(0.4, allow_spend=True)
        solver = ScriptedSolver([{"action": "ask", "question": f"q{i}"} for i in range(5)])
        out = play(client, guard, solver, max_questions_per_point=2, say=lambda *_: None)
        self.assertEqual(out["outcome"], "point_question_limit")
        self.assertEqual(len(client.calls), 2)


class SecurityTests(unittest.TestCase):
    def test_redact(self):
        from agp_racer.security import redact, redact_obj
        self.assertEqual(redact("token agpm_abcdef123456 leaked"), "token agpm_*** leaked")
        obj = redact_obj({"Authorization": "Bearer agpm_abcdef123456", "x": "agpm_abcdef123456"})
        self.assertEqual(obj["Authorization"], "***")
        self.assertEqual(obj["x"], "agpm_***")

    def test_validate_token(self):
        from agp_racer.security import TokenFormatError, validate_token
        self.assertEqual(validate_token(" agpm_abcdef123456 "), "agpm_abcdef123456")
        for bad in ("", "Bearer agpm_abcdef123456", "agpm_ab", "agpm_abcdef123456 x", "x" * 300):
            with self.assertRaises(TokenFormatError):
                validate_token(bad)

    def test_question_validation(self):
        from agp_racer.security import InputError, validate_question
        self.assertEqual(validate_question("is it alive"), "is it alive?")
        with self.assertRaises(InputError):
            validate_question("see https://evil.example")
        with self.assertRaises(InputError):
            validate_question("a\n"
                              "b")
        with self.assertRaises(InputError):
            validate_question("x" * 400)
        with self.assertRaises(InputError):
            validate_question("   ")

    def test_track_id(self):
        from agp_racer.security import InputError, validate_track_id
        self.assertEqual(validate_track_id("AF606966-9B0F-4225-ADF2-21924C2C795E"),
                         "af606966-9b0f-4225-adf2-21924c2c795e")
        for bad in ("", "abc", "../../etc/passwd", "af606966-9b0f-4225-adf2-21924c2c795e; rm -rf /"):
            with self.assertRaises(InputError):
                validate_track_id(bad)

    def test_budget_validation(self):
        from agp_racer.security import InputError, validate_budget
        self.assertEqual(validate_budget("0.30", ceiling=1.0), 0.3)
        for bad in (0, -1, "nan", "inf", "abc", 1.01):
            with self.assertRaises(InputError):
                validate_budget(bad, ceiling=1.0)

    def test_rate_limiter_waits(self):
        from agp_racer.security import RateLimiter
        slept = []
        now = [0.0]
        rl = RateLimiter(0.5, clock=lambda: now[0], sleep=lambda d: (slept.append(d), now.__setitem__(0, now[0] + d)))
        rl.wait()
        now[0] = 0.2
        rl.wait()
        self.assertAlmostEqual(slept[0], 0.3)
        self.assertEqual(len(slept), 1)

    def test_backoff(self):
        from agp_racer.security import backoff_delay
        self.assertEqual([backoff_delay(i) for i in range(5)], [1.0, 2.0, 4.0, 8.0, 16.0])
        self.assertEqual(backoff_delay(10), 30.0)

    def test_logging_filter(self):
        import logging
        from agp_racer.security import RedactingFilter
        rec = logging.LogRecord("x", logging.INFO, __file__, 1, "Bearer %s", ("agpm_abcdef123456",), None)
        RedactingFilter().filter(rec)
        self.assertNotIn("abcdef123456", rec.getMessage())


if __name__ == "__main__":
    unittest.main(verbosity=2)
