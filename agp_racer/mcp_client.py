"""Tiny MCP (Model Context Protocol) client for the AGP Track Race server.

Transport: Streamable HTTP — one HTTPS endpoint, JSON-RPC 2.0 over POST,
replies as either ``application/json`` or ``text/event-stream``.

Why this module is hand-rolled on the standard library:

* **Speed** — it keeps one TLS connection alive across calls. A fresh TLS
  handshake costs ~100–300 ms per request; a USDC question costs ~1 ms of
  compute, so the network hop is the whole game. The connection is dropped
  and reopened proactively when it has been idle for a while, so a stale
  socket cannot silently eat a paid ``ask``.
* **Auditability** — no third-party dependency means nothing here can phone
  home with your token. The endpoint is pinned to ``api.agp.rialo.io`` unless
  you explicitly override it, so a typo or a spoofed "AGP" link cannot make
  this client send ``Authorization: Bearer agpm_...`` to somebody else.
* **Safety** — a paid call (``ask``) is never retried on a transport error,
  because a retry could be charged twice. Safe RPCs (``initialize``,
  ``tools/list``) are retried once.
"""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import time
import urllib.parse
from typing import Any

DEFAULT_ENDPOINT = "https://api.agp.rialo.io/track/mcp"
TRUSTED_HOSTS = frozenset({"api.agp.rialo.io"})
PROTOCOL_VERSION = "2025-06-18"
CLIENT_NAME = "rialo-agp-racer"
CLIENT_VERSION = "1.1.0"

#: A kept-alive socket idle for longer than this is reopened before use.
IDLE_RECONNECT_S = 20.0


class AgpError(RuntimeError):
    """Base error for everything this client raises."""


class EndpointRejected(AgpError):
    """The configured endpoint is not the trusted AGP MCP endpoint."""


class AuthError(AgpError):
    """Missing / rejected token (HTTP 401 or 403)."""


class TransportError(AgpError):
    """Network failure or unreadable reply. For writes the outcome is unknown."""


class AmbiguousRequest(TransportError):
    """A write was sent but no reply arrived — it may or may not have happened.

    The caller must NOT retry automatically (that could double-charge). It
    should re-read ``track_state`` / ``my_race`` and reconcile.
    """


class RpcError(AgpError):
    def __init__(self, code: Any, message: str, data: Any = None) -> None:
        super().__init__(f"MCP error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class ToolError(AgpError):
    """The MCP server ran the tool but reported an error result."""


def check_endpoint(url: str, *, allow_custom_endpoint: bool = False) -> str:
    """Refuse anything that is not HTTPS on the trusted AGP host."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise EndpointRejected("Endpoint must be an https:// URL. Got: %r" % (url,))
    if not allow_custom_endpoint and parsed.hostname.lower() not in TRUSTED_HOSTS:
        raise EndpointRejected(
            "Refusing to send your AGP token to %r. The AGP MCP endpoint is %s. "
            "If you really mean a different host (your own proxy), pass --allow-custom-endpoint."
            % (parsed.hostname, DEFAULT_ENDPOINT)
        )
    return url


# ---------------------------------------------------------------------------
# Streamable-HTTP framing
# ---------------------------------------------------------------------------
def parse_sse_messages(body: str) -> list[dict[str, Any]]:
    """Decode a text/event-stream body into its JSON-RPC messages."""
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def flush() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines)
        data_lines.clear()
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError:
            return
        if isinstance(decoded, list):
            messages.extend(m for m in decoded if isinstance(m, dict))
        elif isinstance(decoded, dict):
            messages.append(decoded)

    text = body.replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in text.split("\n"):
        if raw_line == "":
            flush()
            continue
        if raw_line.startswith(":"):
            continue  # heartbeat / comment
        field, sep, value = raw_line.partition(":")
        if not sep or field != "data":
            continue
        data_lines.append(value[1:] if value.startswith(" ") else value)
    flush()
    return messages


def _find_response(messages: list[dict[str, Any]], want_id: Any) -> dict[str, Any] | None:
    for msg in messages:
        if msg.get("id") == want_id and ("result" in msg or "error" in msg):
            return msg
    return None


class _HttpChannel:
    """Keep-alive HTTPS POST channel with RTT bookkeeping."""

    def __init__(self, url: str, timeout: float) -> None:
        parts = urllib.parse.urlsplit(url)
        self.host = parts.hostname or ""
        self.port = parts.port or 443
        self.path = parts.path or "/"
        if parts.query:
            self.path += "?" + parts.query
        self.timeout = timeout
        self._conn: http.client.HTTPSConnection | None = None
        self._last_used: float = 0.0
        self.requests = 0
        self.reconnects = 0
        self.rtt_ms: list[float] = []

    def _connect(self) -> http.client.HTTPSConnection:
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout, context=ctx)
        self._conn = conn
        self.reconnects += 1
        return conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        self._conn = None

    def post(self, headers: dict[str, str], body: bytes) -> tuple[int, dict[str, str], str]:
        """Send one POST. Raises OSError / HTTPException on transport failure."""
        now = time.monotonic()
        if self._conn is not None and now - self._last_used > IDLE_RECONNECT_S:
            self.close()  # idle sockets smell stale; reopen before a paid call
        conn = self._conn or self._connect()
        started = time.perf_counter()
        try:
            conn.request("POST", self.path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            if resp.will_close:
                self.close()
            else:
                self._last_used = time.monotonic()
        except (http.client.HTTPException, OSError):
            self.close()
            raise
        self.requests += 1
        self.rtt_ms.append((time.perf_counter() - started) * 1000.0)
        text = raw.decode("utf-8", errors="replace")
        return status, hdrs, text


class McpHttpClient:
    """One MCP session against the AGP Streamable-HTTP endpoint."""

    def __init__(
        self,
        token: str,
        endpoint: str = DEFAULT_ENDPOINT,
        *,
        allow_custom_endpoint: bool = False,
        timeout: float = 30.0,
    ) -> None:
        if not token or not token.strip():
            raise AuthError(
                "No AGP MCP token. Put your token (agpm_...) in the AGP_MCP_TOKEN "
                "environment variable — copy it from the 'MCP' panel on your AGP profile."
            )
        self._token = token.strip()
        self.endpoint = check_endpoint(endpoint, allow_custom_endpoint=allow_custom_endpoint)
        self.timeout = timeout
        self.channel = _HttpChannel(self.endpoint, timeout)
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self._next_id = 0
        self.server_info: dict[str, Any] = {}

    # -- plumbing ---------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": "Bearer " + self._token,
            "User-Agent": f"{CLIENT_NAME}/{CLIENT_VERSION}",
            "Connection": "keep-alive",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    def _post_once(self, payload: dict[str, Any]) -> tuple[int, dict[str, str], str]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            return self.channel.post(self._headers(), data)
        except (http.client.HTTPException, socket.timeout, TimeoutError, OSError) as exc:
            raise TransportError(f"network error talking to AGP: {exc}") from exc

    def _post(
        self,
        payload: dict[str, Any],
        *,
        expect_id: Any = None,
        retry: bool = False,
    ) -> tuple[dict[str, Any] | None, str]:
        attempts = 2 if retry else 1
        last: TransportError | None = None
        for attempt in range(attempts):
            try:
                status, hdrs, body = self._post_once(payload)
            except TransportError as exc:
                last = exc
                if attempt + 1 < attempts:
                    continue
                if expect_id is not None:
                    raise AmbiguousRequest(
                        f"no reply from AGP ({exc}); the request may or may not have reached the server"
                    ) from exc
                raise
            sid = hdrs.get("mcp-session-id")
            if sid:
                self.session_id = sid
            if status in (401, 403):
                raise AuthError(
                    "AGP rejected the token (HTTP %d). Re-copy the MCP config from the "
                    "profile of the AGP account you actually joined with." % status
                )
            if status >= 400:
                raise TransportError(f"HTTP {status} from {self.endpoint}: {body[:300]}")
            if expect_id is None:
                return None, body
            return self._match_response(expect_id, hdrs, body), body
        assert last is not None  # pragma: no cover
        raise last

    @staticmethod
    def _match_response(want_id: Any, hdrs: dict[str, str], body: str) -> dict[str, Any]:
        ctype = hdrs.get("content-type", "").lower()
        stripped = body.lstrip()
        if "text/event-stream" in ctype or stripped.startswith(("event:", "data:")):
            messages = parse_sse_messages(body)
        else:
            try:
                decoded = json.loads(body) if stripped else {}
            except json.JSONDecodeError as exc:
                raise TransportError(f"unreadable reply from AGP: {body[:200]}") from exc
            messages = decoded if isinstance(decoded, list) else [decoded]
        found = _find_response(messages, want_id)
        if found is None:
            raise TransportError(
                "the server answered but no JSON-RPC response matched this request "
                "(the MCP session probably expired — re-run to open a new one)"
            )
        return found

    def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        retry: bool = True,
        ambiguous_ok: bool = True,
    ) -> Any:
        self._next_id += 1
        rid = self._next_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        try:
            message, _ = self._post(payload, expect_id=rid, retry=retry)
        except AmbiguousRequest:
            if ambiguous_ok:
                return None
            raise
        assert message is not None
        if message.get("error"):
            err = message["error"]
            if isinstance(err, dict):
                raise RpcError(err.get("code"), str(err.get("message", "")), err.get("data"))
            raise RpcError(None, str(err))
        return message.get("result")

    # -- protocol ---------------------------------------------------------
    def initialize(self) -> dict[str, Any]:
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": CLIENT_NAME, "version": CLIENT_VERSION},
            },
            retry=True,
        )
        result = result if isinstance(result, dict) else {}
        self.protocol_version = result.get("protocolVersion") or PROTOCOL_VERSION
        info = result.get("serverInfo")
        self.server_info = info if isinstance(info, dict) else {}
        # Notification: no id, server replies 202.
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_id=None)
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(10):
            params = {"cursor": cursor} if cursor else {}
            result = self._request("tools/list", params, retry=True) or {}
            page = result.get("tools") or []
            tools.extend(t for t in page if isinstance(t, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        retry: bool = False,
    ) -> dict[str, Any]:
        # Spending tools (ask / guess / start_track) are NOT retried: a blind
        # retry of ``ask`` could be charged twice. Read tools may retry once.
        result = self._request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            retry=retry,
            ambiguous_ok=True,
        )
        if result is None:
            raise AmbiguousRequest(
                f"no reply for {name!r}; it may have executed. Re-run `agp-racer status` "
                "before trying again so you don't pay twice."
            )
        return unpack_tool_result(result)

    def close(self) -> None:
        self.channel.close()


def unpack_tool_result(result: Any) -> dict[str, Any]:
    """Turn an MCP ``tools/call`` result into a plain dict.

    AGP tools answer with a text block holding JSON; we parse that, and keep
    the raw text around under ``_text`` when it is not JSON.
    """
    if not isinstance(result, dict):
        return {"value": result}
    texts: list[str] = []
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
    joined = "\n".join(texts).strip()
    is_error = bool(result.get("isError"))

    decoded: dict[str, Any] | None = None
    if isinstance(result.get("structuredContent"), dict):
        decoded = dict(result["structuredContent"])
    elif joined:
        try:
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                decoded = parsed
        except json.JSONDecodeError:
            decoded = None

    if is_error:
        raise ToolError((joined or "tool reported an error")[:600])
    if decoded is None:
        return {"_text": joined} if joined else {}
    if joined and "_text" not in decoded:
        decoded.setdefault("_text", joined)
    return decoded
