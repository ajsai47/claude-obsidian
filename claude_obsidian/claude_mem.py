"""Opt-in Claude-Mem persistent cross-session memory bridge for claude-obsidian.

This module uses only the Python standard library and makes zero network calls
on import or SessionStart. All worker communication is explicit and opt-in,
enforces loopback-only endpoints by default (HTTPS required when allow_remote=True),
avoids browser CORS headers and .netrc credential leakage, validates framing and
strict JSON bounds, strips <private> tags in linear time and scrubs common
secrets before saving, and degrades gracefully when the worker is offline.
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import re
import socket
import sys
import time
import urllib.parse
import zlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .json_utils import strict_json_loads
from .url_safety import url_credential_issue


DEFAULT_WORKER_URL = "http://127.0.0.1:37777"
USER_AGENT = "claude-mem-claude-obsidian/0.1.0"
PINNED_STDIO_MCP = "npx -y claude-mem@17.18.1 mcp"
HOSTED_MCP_URL = "https://cmem.ai/api/mcp"
MAX_RESPONSE_BYTES = 1_048_576
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_REDIRECTS = 0
MAX_OBSERVATION_IDS = 100
MAX_JSON_DEPTH = 64
MAX_JSON_INT_DIGITS = 4300
MAX_OBS_ID_DIGITS = 20
SEMANTIC_MIN_QUERY_CHARS = 20
MAX_PRIVATE_PASSES = 64
MAX_PRIVATE_ATTR_SCAN = 4096

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_POSITIVE_HEALTH_STATUSES = frozenset({"ok", "healthy", "ready"})
_SECURITY_REFUSAL_ERRORS = frozenset(
    {
        "redirect_refused",
        "response_too_large",
        "invalid_content_length",
        "truncated_response",
        "invalid_compression",
        "invalid_json",
        "http_401",
        "http_403",
    }
)

_TABLE_OBS_ID_RE = re.compile(
    r"^\s*\|\s*(?:\*\*|\[)?#(\d{1,20})(?:\*\*|\])?\s*\|"
)
_TABLE_CELL_ID_RE = re.compile(r"^(?:\*\*|\[)?#(\d{1,20})(?:\*\*|\])?$")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_WORKER_TABLE_META_COLS = frozenset(
    {"title", "time", "date", "type", "summary", "read", "work", "t", "tokens", "created", "observation"}
)
_WORKER_OBS_TABLE_HEADERS = frozenset(
    {
        ("id", "time", "t", "title", "tokens"),
        ("id", "time", "t", "title", "read"),
        ("id", "time", "t", "title", "read", "work"),
    }
)
_STRUCTURAL_OBS_ID_RE = re.compile(
    r"^\s*(?:[-*•]|\d+\.)?\s*(?:\*\*|\[)?(?:Observation\s+)?#(\d{1,20})(?:\*\*|\])?(?=\s|$|[:\-–—.,;)\]])",
    re.IGNORECASE,
)
_SEMANTIC_LIST_ID_RE = re.compile(
    r"^\s*(?:[-*•]|\d+\.)\s*(?:\*\*|\[)?#(\d{1,20})\b"
)
_USER_PROMPT_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{1,2}|💬\s*)?User\s+Prompt\s+#\d+\b",
    re.IGNORECASE,
)
_KEYWORD_FALLBACK_NOTICE_RE = re.compile(
    r"^(?:[ \t]*This search used keyword matching\.[^\n]*\n+)",
    re.IGNORECASE,
)
_QUERY_ECHO_OPEN_RE = re.compile(
    r"^(?:\s*#{1,6}\s+)?(?:Timeline\s+for\s+query:\s*|No\s+observations\s+found\s+matching\s+|Found\s+observation\s+matching\s+)(.*)$",
    re.IGNORECASE,
)
_QUERY_ECHO_NO_MATCH_END_RE = re.compile(r'"\.\s*Try\s+a\s+different\s+search\s+query\.?$', re.IGNORECASE)
_QUERY_ECHO_NO_CTX_END_RE = re.compile(r'",\s*but\s+no\s+timeline\s+context\s+available\b', re.IGNORECASE)
_QUERY_ECHO_PREFIXES = (
    "Timeline for query: ",
    "No observations found matching ",
    "Found observation matching ",
)

_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE | re.DOTALL,
)
_PRIVATE_KEY_UNCLOSED_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*\Z",
    re.IGNORECASE | re.DOTALL,
)
_BEARER_RE = re.compile(
    r"\bBearer\s+[A-Za-z0-9._~+/=-]{4,}",
    re.IGNORECASE,
)
_SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:ant-|proj-|svcacct-|live-|test-)?[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{12,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{12,}"),
    re.compile(r"\bxox[bpas]-[A-Za-z0-9-]{8,}"),
)


class ClaudeMemError(ValueError):
    """Validation error raised before issuing an unsafe worker request."""


def validate_project(project: Any) -> str:
    """Fail closed when ``project`` is missing, non-string, whitespace, or contains control chars."""
    if not isinstance(project, str) or not project.strip():
        raise ClaudeMemError("project must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in project):
        raise ClaudeMemError("project contains control characters")
    return project.strip()


def _is_loopback_host(host: str) -> bool:
    clean = host.strip("[]").lower()
    if clean in _LOOPBACK_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(clean)
        if addr.is_loopback:
            return True
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return addr.ipv4_mapped.is_loopback
        return False
    except ValueError:
        return False


def validate_worker_url(base_url: str, *, allow_remote: bool = False) -> str:
    """Validate and normalize a Claude-Mem worker base URL (loopback by default)."""
    if not isinstance(allow_remote, bool):
        raise ClaudeMemError("allow_remote must be a boolean")
    if (
        not isinstance(base_url, str)
        or not base_url
        or any(ord(ch) < 33 or ord(ch) == 127 for ch in base_url)
    ):
        raise ClaudeMemError("worker URL must be a non-empty string without whitespace")
    try:
        parsed = urllib.parse.urlsplit(base_url)
        port = parsed.port
    except ValueError as exc:
        raise ClaudeMemError("invalid worker URL") from exc
    if "%" in (parsed.netloc or "") or "%" in (parsed.hostname or ""):
        raise ClaudeMemError("worker URL must not contain percent-encoded hostnames")
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or url_credential_issue(parsed) is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ClaudeMemError(
            "worker URL must be a credential-free HTTP(S) root without path, query, or fragment"
        )
    host = parsed.hostname.lower()
    is_loopback = _is_loopback_host(host)
    if not is_loopback:
        if not allow_remote:
            raise ClaudeMemError(
                "remote Claude-Mem worker URL refused; only loopback endpoints are permitted by default"
            )
        if parsed.scheme != "https":
            raise ClaudeMemError(
                "remote Claude-Mem worker URL must use https:// when allow_remote=True"
            )
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urllib.parse.urlunsplit((parsed.scheme, netloc, "", "", ""))


def _validate_token(token: str | None) -> str | None:
    if token is None:
        return None
    if not isinstance(token, str):
        raise ClaudeMemError("token must be a string")
    stripped = token.strip()
    if not stripped:
        return None
    if not stripped.isascii() or any(ord(ch) <= 32 or ord(ch) == 127 for ch in stripped):
        raise ClaudeMemError("token must be printable ASCII without whitespace or control characters")
    return stripped


def _find_private_opener_end(text: str, pos: int) -> tuple[int, bool]:
    n = len(text)
    if pos + 8 > n or text[pos : pos + 8].lower() != "<private":
        return -1, False
    if pos + 8 == n:
        return -1, True
    nxt = text[pos + 8]
    if nxt == ">":
        return pos + 9, False
    if not nxt.isspace():
        return -1, False
    quote: str | None = None
    saw_gt_in_quote = False
    limit = min(n, pos + MAX_PRIVATE_ATTR_SCAN)
    j = pos + 9
    while j < limit:
        ch = text[j]
        if quote is not None:
            if ch == quote:
                quote = None
            elif ch == ">":
                saw_gt_in_quote = True
        else:
            if ch in ('"', "'"):
                quote = ch
            elif ch == ">":
                return j + 1, False
        j += 1
    return -1, (j >= pos + MAX_PRIVATE_ATTR_SCAN or (quote is not None and saw_gt_in_quote))


def _strip_private_tags_once(text: str) -> str:
    n = len(text)
    lower = text.lower()
    out: list[str] = []
    i = 0
    depth = 0
    while i < n:
        if lower.startswith("<private", i):
            end_pos, unclosed_tail = _find_private_opener_end(text, i)
            if end_pos != -1:
                depth += 1
                i = end_pos
                continue
            if unclosed_tail:
                break
        if lower.startswith("</private", i):
            j = i + 9
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] == ">":
                if depth > 0:
                    depth -= 1
                    i = j + 1
                    continue
        if depth == 0:
            out.append(text[i])
        i += 1
    return "".join(out)


_STRAY_CLOSE_PRIVATE_RE = re.compile(r"</private\s*>", re.IGNORECASE)


def _strip_private_tags(text: str) -> str:
    current = text
    for _ in range(MAX_PRIVATE_PASSES):
        updated = _strip_private_tags_once(current)
        if updated == current:
            break
        current = updated
    return _STRAY_CLOSE_PRIVATE_RE.sub("", current)


def redact_sensitive_text(value: str) -> str:
    """Strip nested/unclosed <private> tags in linear time and scrub common secret patterns."""
    current = _strip_private_tags(value)
    current = _PRIVATE_KEY_BLOCK_RE.sub("[REDACTED_PRIVATE_KEY]", current)
    current = _PRIVATE_KEY_UNCLOSED_RE.sub("[REDACTED_PRIVATE_KEY]", current)
    current = _BEARER_RE.sub("Bearer [REDACTED]", current)
    for pattern in _SECRET_PATTERNS:
        current = pattern.sub("[REDACTED]", current)
    return current


def redact_recursive(value: Any) -> Any:
    """Recursively redact strings inside dicts, lists, and tuples (keys and values)."""
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, Mapping):
        redacted_dict: dict[str, Any] = {}
        for key, item in value.items():
            clean_key = redact_sensitive_text(key) if isinstance(key, str) else str(key)
            redacted_dict[clean_key] = redact_recursive(item)
        return redacted_dict
    if isinstance(value, list):
        return [redact_recursive(item) for item in value]
    if isinstance(value, tuple):
        return [redact_recursive(item) for item in value]
    return value


def _check_json_depth_and_ints(text: str, max_depth: int = MAX_JSON_DEPTH) -> None:
    depth = 0
    in_string = False
    escaped = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ClaudeMemError(f"JSON nesting exceeds {max_depth} levels")
        elif ch in "}]":
            if depth > 0:
                depth -= 1
        elif ch == "-" or ch.isdigit():
            start = i + 1 if ch == "-" else i
            if start < n and text[start].isdigit():
                end = start
                while end < n and text[end].isdigit():
                    end += 1
                if end - start > MAX_JSON_INT_DIGITS:
                    raise ClaudeMemError(
                        f"JSON integer exceeds {MAX_JSON_INT_DIGITS} digits"
                    )
                i = end
                continue
        i += 1


def _strict_decode_json(text: str) -> Any:
    _check_json_depth_and_ints(text)
    return strict_json_loads(text)


def _is_payload_refusal(payload: Any) -> bool:
    return isinstance(payload, Mapping) and (
        payload.get("isError") is True
        or payload.get("ok") is False
        or payload.get("success") is False
    )


def _is_positive_health(payload: Mapping[str, Any]) -> bool:
    if _is_payload_refusal(payload):
        return False
    if payload.get("ok") is True or payload.get("healthy") is True:
        return True
    status_val = payload.get("status")
    return isinstance(status_val, str) and status_val.strip().lower() in _POSITIVE_HEALTH_STATUSES


def _quote_delta(line: str) -> int:
    count = 0
    escaped = False
    for ch in line:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            count += 1
    return count % 2


def _is_worker_timeline_table_header(stripped_line: str) -> int | None:
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    header_idx = next(
        (idx for idx, cell in enumerate(cells) if cell.lower() in {"id", "#"}),
        None,
    )
    if header_idx is not None and any(c.lower() in _WORKER_TABLE_META_COLS for c in cells):
        return header_idx
    return None


def _is_full_worker_obs_table_header(stripped_line: str) -> tuple[int, int] | None:
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip().lower() for c in stripped_line.strip("|").split("|")]
    if tuple(cells) in _WORKER_OBS_TABLE_HEADERS:
        return 0, len(cells)
    return None


def _is_matching_table_separator(stripped_line: str, expected_cols: int) -> bool:
    if not _TABLE_SEP_RE.match(stripped_line):
        return False
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    return len(cells) == expected_cols


def _is_prompt_section_break_heading(stripped: str) -> bool:
    return stripped.startswith("### ") or stripped.startswith("**🎯 #S")


def _is_worker_file_heading(stripped: str) -> bool:
    if not (stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4):
        return False
    if stripped.startswith("**Anchor:") or stripped.startswith("**Window:") or stripped.startswith("**🎯 #S"):
        return False
    return True


def _mask_timeline_query_echo(text: str, query: str | None) -> str:
    """Mask an exact echoed timeline query only in the response preamble."""
    if not text or not isinstance(query, str) or not query:
        return text
    stripped_lead = text.lstrip()
    lead_ws = text[: len(text) - len(stripped_lead)]
    notice = ""
    notice_match = _KEYWORD_FALLBACK_NOTICE_RE.match(stripped_lead)
    if notice_match is not None:
        notice = notice_match.group(0)
        stripped_lead = stripped_lead[len(notice) :]
    for heading_prefix in ("", "# ", "## ", "### "):
        for prefix in _QUERY_ECHO_PREFIXES:
            quoted = f'{heading_prefix}{prefix}"{query}"'
            if stripped_lead.startswith(quoted):
                return f'{lead_ws}{notice}{heading_prefix}{prefix}""{stripped_lead[len(quoted) :]}'
            plain = f"{heading_prefix}{prefix}{query}"
            if stripped_lead.startswith(plain):
                return f"{lead_ws}{notice}{heading_prefix}{prefix.rstrip()}{stripped_lead[len(plain) :]}"
    return text


def extract_observation_ids(text: str, *, query: str | None = None) -> list[int]:
    """Parse structural ``<=20``-digit ``#<id>`` references while isolating User Prompt & query echoes."""
    if not isinstance(text, str) or not text:
        return []
    scan_text = _mask_timeline_query_echo(text, query)
    seen: set[int] = set()
    ids: list[int] = []
    in_fence = False
    in_preamble = True
    in_user_prompt = False
    saw_prompt_break = False
    saw_file_heading = False
    in_query_echo = False
    query_echo_quotes = 0
    pending_obs_header: tuple[int, int] | None = None
    table_id_col: int | None = None
    for line in scan_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if in_query_echo:
            if pending_obs_header is not None:
                id_col, expected_cols = pending_obs_header
                if _is_matching_table_separator(stripped, expected_cols):
                    in_query_echo = False
                    in_preamble = False
                    table_id_col = id_col
                    pending_obs_header = None
                    continue
                pending_obs_header = None
            full_header = _is_full_worker_obs_table_header(stripped)
            if full_header is not None:
                pending_obs_header = full_header
                continue
            query_echo_quotes += stripped.count('"')
            if _QUERY_ECHO_NO_MATCH_END_RE.search(stripped) or _QUERY_ECHO_NO_CTX_END_RE.search(stripped):
                in_query_echo = False
                continue
            if stripped.endswith('"') and query_echo_quotes % 2 == 0:
                in_query_echo = False
                continue
            if stripped.startswith("**Anchor:** Observation #") or stripped.startswith("**Window:** "):
                in_query_echo = False
            continue
        if _USER_PROMPT_RE.match(line):
            in_preamble = False
            in_user_prompt = True
            saw_prompt_break = False
            saw_file_heading = False
            pending_obs_header = None
            table_id_col = None
            continue
        if in_user_prompt:
            if not stripped:
                saw_prompt_break = True
                saw_file_heading = False
                pending_obs_header = None
                continue
            if pending_obs_header is not None:
                id_col, expected_cols = pending_obs_header
                if _is_matching_table_separator(stripped, expected_cols):
                    in_user_prompt = False
                    saw_prompt_break = False
                    saw_file_heading = False
                    table_id_col = id_col
                    pending_obs_header = None
                    continue
                pending_obs_header = None
                saw_prompt_break = False
                saw_file_heading = False
                continue
            if saw_file_heading:
                full_header = _is_full_worker_obs_table_header(stripped)
                if full_header is not None:
                    pending_obs_header = full_header
                    continue
                saw_file_heading = False
                saw_prompt_break = False
                continue
            if saw_prompt_break:
                if _is_worker_file_heading(stripped):
                    saw_file_heading = True
                    continue
                if _is_prompt_section_break_heading(stripped):
                    continue
                saw_prompt_break = False
            continue
        if in_preamble:
            echo_match = _QUERY_ECHO_OPEN_RE.match(line)
            if echo_match is not None:
                rest = echo_match.group(1)
                rest_lstrip = rest.lstrip()
                rest_rstrip = rest.rstrip()
                if rest_lstrip.startswith('"'):
                    quote_count = rest_rstrip.count('"')
                    if (
                        _QUERY_ECHO_NO_MATCH_END_RE.search(rest_rstrip)
                        or _QUERY_ECHO_NO_CTX_END_RE.search(rest_rstrip)
                        or (rest_rstrip.endswith('"') and quote_count >= 2 and quote_count % 2 == 0)
                    ):
                        continue
                    in_query_echo = True
                    query_echo_quotes = quote_count
                    pending_obs_header = None
                    table_id_col = None
                    continue
                continue
        if not stripped:
            table_id_col = None
            continue
        if stripped.startswith("|"):
            in_preamble = False
            if _TABLE_SEP_RE.match(stripped):
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            header_idx = _is_worker_timeline_table_header(stripped)
            if header_idx is not None:
                table_id_col = header_idx
                continue
            if table_id_col is not None and table_id_col < len(cells):
                cell_match = _TABLE_CELL_ID_RE.match(cells[table_id_col])
                if cell_match is not None:
                    raw_digits = cell_match.group(1)
                    if len(raw_digits) <= MAX_OBS_ID_DIGITS:
                        obs_id = int(raw_digits)
                        if obs_id > 0 and obs_id not in seen:
                            seen.add(obs_id)
                            ids.append(obs_id)
                continue
            for idx in range(min(2, len(cells))):
                cell_match = _TABLE_CELL_ID_RE.match(cells[idx])
                if cell_match is not None:
                    raw_digits = cell_match.group(1)
                    if len(raw_digits) <= MAX_OBS_ID_DIGITS:
                        obs_id = int(raw_digits)
                        if obs_id > 0 and obs_id not in seen:
                            seen.add(obs_id)
                            ids.append(obs_id)
                    break
            continue
        table_id_col = None
        if _is_prompt_section_break_heading(stripped) or _is_worker_file_heading(stripped):
            in_preamble = False
            continue
        if stripped.startswith(">"):
            continue
        m = _STRUCTURAL_OBS_ID_RE.match(line) or _SEMANTIC_LIST_ID_RE.match(line)
        if not m:
            continue
        in_preamble = False
        raw_digits = m.group(1)
        if not raw_digits or len(raw_digits) > MAX_OBS_ID_DIGITS:
            continue
        obs_id = int(raw_digits)
        if obs_id > 0 and obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
    return ids


def _filter_by_project(items: Any, project: str) -> list[dict[str, Any]]:
    """Fail-closed project isolation: drop any record missing an exact ``project`` string match."""
    if not isinstance(items, list):
        return []
    filtered: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_project = item.get("project")
        if not isinstance(item_project, str) or item_project.strip() != project:
            continue
        filtered.append(item)
    return filtered


def _env_truthy(value: str | None) -> bool:
    return isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ClaudeMemConfig:
    """Explicit opt-in configuration for the Claude-Mem worker bridge."""

    base_url: str = DEFAULT_WORKER_URL
    token: str | None = field(default=None, repr=False)
    allow_remote: bool = False
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_response_bytes: int = MAX_RESPONSE_BYTES

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "ClaudeMemConfig":
        env = os.environ if environ is None else environ
        raw_url = (env.get("CLAUDE_MEM_URL") or DEFAULT_WORKER_URL).strip()
        raw_token = env.get("CLAUDE_MEM_API_TOKEN") or env.get("CLAUDE_MEM_TOKEN")
        allow_remote = _env_truthy(env.get("CLAUDE_MEM_ALLOW_REMOTE"))
        return cls(
            base_url=raw_url,
            token=raw_token,
            allow_remote=allow_remote,
        )


class ClaudeMemClient:
    """Stdlib HTTP client for the verified ``127.0.0.1:37777`` Claude-Mem API."""

    def __init__(
        self,
        base_url: str = DEFAULT_WORKER_URL,
        *,
        token: str | None = None,
        allow_remote: bool = False,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self.base_url = validate_worker_url(base_url, allow_remote=allow_remote)
        self.token = _validate_token(token)
        if not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ClaudeMemError("timeout_seconds must be positive")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes <= 0
            or max_response_bytes > MAX_RESPONSE_BYTES
        ):
            raise ClaudeMemError(
                f"max_response_bytes must be a positive integer <= {MAX_RESPONSE_BYTES}"
            )
        self.timeout_seconds = float(timeout_seconds)
        self.max_response_bytes = max_response_bytes
        self._parsed = urllib.parse.urlsplit(self.base_url)

    def __repr__(self) -> str:
        tok = "***" if self.token else "None"
        return f"ClaudeMemClient(base_url={self.base_url!r}, token={tok})"

    @classmethod
    def from_config(cls, config: ClaudeMemConfig) -> "ClaudeMemClient":
        return cls(
            base_url=config.base_url,
            token=config.token,
            allow_remote=config.allow_remote,
            timeout_seconds=config.timeout_seconds,
            max_response_bytes=config.max_response_bytes,
        )

    def _headers(self, *, has_body: bool, include_auth: bool = True) -> dict[str, str]:
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Connection": "close",
        }
        if has_body:
            headers["Content-Type"] = "application/json; charset=utf-8"
        if include_auth and self.token is not None:
            headers["X-Claude-Mem-Token"] = self.token
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _parse_content_length(self, response: Any) -> tuple[int | None, str | None, str | None]:
        headers = getattr(response, "headers", None)
        if headers is None:
            return None, None, None
        get_all = getattr(headers, "get_all", None)
        if callable(get_all):
            raw_values = list(get_all("Content-Length") or [])
        else:
            single = headers.get("Content-Length")
            raw_values = [single] if single is not None else []
        if len(raw_values) > 1:
            return None, "invalid_content_length", "duplicate Content-Length headers"
        if not raw_values or raw_values[0] is None:
            return None, None, None
        cleaned = str(raw_values[0]).strip()
        if not cleaned or not (cleaned.isascii() and cleaned.isdigit()):
            return None, "invalid_content_length", "invalid Content-Length header"
        normalized = cleaned.lstrip("0") or "0"
        if len(normalized) > MAX_OBS_ID_DIGITS:
            return None, "invalid_content_length", "invalid Content-Length header"
        expected = int(normalized)
        if expected > self.max_response_bytes:
            return None, "response_too_large", "response exceeded safe byte limit"
        return expected, None, None

    def _read_bounded_body(
        self, response: Any, deadline: float
    ) -> tuple[bytes | None, str | None, str | None]:
        expected_length, cl_code, cl_msg = self._parse_content_length(response)
        if cl_code is not None:
            return None, cl_code, cl_msg

        raw_encoding = (response.headers.get("Content-Encoding") or "").strip().lower()
        if raw_encoding in {"", "identity"}:
            encoding = None
        elif raw_encoding in {"gzip", "x-gzip"}:
            encoding = "gzip"
        elif raw_encoding == "deflate":
            encoding = "deflate"
        else:
            return None, "invalid_compression", f"unsupported Content-Encoding: {raw_encoding}"

        wire_total = 0
        decoded = bytearray()
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
        deflate_eof = False
        gzip_eof = False
        deflate_buffered = bytearray()

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, "timeout", "response timeout exceeded"
            read_size = min(65536, self.max_response_bytes - wire_total + 1)
            chunk = response.read(read_size)
            if not chunk:
                break
            wire_total += len(chunk)
            if wire_total > self.max_response_bytes:
                return None, "response_too_large", "response exceeded safe byte limit"

            if encoding is None:
                decoded.extend(chunk)
                if len(decoded) > self.max_response_bytes:
                    return None, "response_too_large", "response exceeded safe byte limit"
                continue

            if encoding == "deflate":
                if deflate_eof:
                    return None, "invalid_compression", "trailing garbage after deflate stream"
                if decompressor is None:
                    deflate_buffered.extend(chunk)
                    if len(deflate_buffered) < 2:
                        continue
                    pending = bytes(deflate_buffered)
                    deflate_buffered.clear()
                    try:
                        decompressor = zlib.decompressobj(zlib.MAX_WBITS)
                        out = decompressor.decompress(pending, self.max_response_bytes - len(decoded) + 1)
                    except zlib.error:
                        decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                        out = decompressor.decompress(pending, self.max_response_bytes - len(decoded) + 1)
                else:
                    out = decompressor.decompress(chunk, self.max_response_bytes - len(decoded) + 1)
                decoded.extend(out)
                if len(decoded) > self.max_response_bytes or decompressor.unconsumed_tail:
                    return None, "response_too_large", "decoded response exceeded safe byte limit"
                if decompressor.eof:
                    flush = decompressor.flush(self.max_response_bytes - len(decoded) + 1)
                    decoded.extend(flush)
                    if len(decoded) > self.max_response_bytes:
                        return None, "response_too_large", "decoded response exceeded safe byte limit"
                    if decompressor.unused_data:
                        return None, "invalid_compression", "trailing garbage after deflate stream"
                    deflate_eof = True
                continue

            # Multi-member gzip
            pending = chunk
            while pending:
                if decompressor is None:
                    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    gzip_eof = False
                out = decompressor.decompress(pending, self.max_response_bytes - len(decoded) + 1)
                decoded.extend(out)
                if len(decoded) > self.max_response_bytes or decompressor.unconsumed_tail:
                    return None, "response_too_large", "decoded response exceeded safe byte limit"
                if decompressor.eof:
                    flush = decompressor.flush(self.max_response_bytes - len(decoded) + 1)
                    decoded.extend(flush)
                    if len(decoded) > self.max_response_bytes:
                        return None, "response_too_large", "decoded response exceeded safe byte limit"
                    gzip_eof = True
                    pending = decompressor.unused_data
                    decompressor = None
                else:
                    gzip_eof = False
                    pending = b""

        if expected_length is not None and wire_total != expected_length:
            return None, "truncated_response", "incomplete response body"

        if encoding == "deflate":
            if deflate_buffered:
                pending = bytes(deflate_buffered)
                try:
                    decompressor = zlib.decompressobj(zlib.MAX_WBITS)
                    out = decompressor.decompress(pending, self.max_response_bytes - len(decoded) + 1)
                except zlib.error:
                    decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                    out = decompressor.decompress(pending, self.max_response_bytes - len(decoded) + 1)
                decoded.extend(out)
                if len(decoded) > self.max_response_bytes or decompressor.unconsumed_tail:
                    return None, "response_too_large", "decoded response exceeded safe byte limit"
                if decompressor.eof:
                    deflate_eof = True
                    if decompressor.unused_data:
                        return None, "invalid_compression", "trailing garbage after deflate stream"
            if decompressor is None or not deflate_eof:
                return None, "invalid_compression", "truncated deflate stream"
        elif encoding == "gzip":
            if decompressor is not None and not gzip_eof:
                return None, "invalid_compression", "truncated gzip stream"

        return bytes(decoded), None, None

    def _request_json(
        self,
        method: str,
        path_and_query: str,
        *,
        payload: dict[str, Any] | None = None,
        include_auth: bool = True,
    ) -> tuple[bool, int | None, Any, str | None, str | None]:
        """Execute bounded stdlib HTTP request; returns (ok, status, data, error_code, error_msg)."""
        host = self._parsed.hostname or "127.0.0.1"
        port = self._parsed.port
        body = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = self._headers(has_body=body is not None, include_auth=include_auth)
        deadline = time.monotonic() + self.timeout_seconds
        conn: http.client.HTTPConnection | None = None
        try:
            if self._parsed.scheme == "https":
                conn = http.client.HTTPSConnection(
                    host, port=port, timeout=self.timeout_seconds
                )
            else:
                conn = http.client.HTTPConnection(
                    host, port=port, timeout=self.timeout_seconds
                )
            conn.request(method, path_and_query, body=body, headers=headers)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, None, None, "timeout", "request timeout exceeded"
            if conn.sock is not None:
                conn.sock.settimeout(remaining)
            response = conn.getresponse()
            status = response.status
            if 300 <= status < 400:
                return False, status, None, "redirect_refused", "redirects are refused"
            raw, err_code, err_msg = self._read_bounded_body(response, deadline)
            if err_code is not None or raw is None:
                return False, status, None, err_code, err_msg
            if status in (401, 403):
                return False, status, None, f"http_{status}", f"worker returned HTTP {status}"
            if not (200 <= status < 300):
                return False, status, None, f"http_{status}", f"worker returned HTTP {status}"
            if not raw.strip():
                return True, status, {}, None, None
            decoded = _strict_decode_json(raw.decode("utf-8"))
            return True, status, decoded, None, None
        except (
            OSError,
            TimeoutError,
            socket.timeout,
            http.client.HTTPException,
        ) as exc:
            return False, None, None, "offline", f"{type(exc).__name__}: {exc}"
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            RecursionError,
            ValueError,
            zlib.error,
        ) as exc:
            return False, None, None, "invalid_json", f"{type(exc).__name__}: {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass

    def health(self) -> dict[str, Any]:
        """Probe ``GET /api/health`` requiring positive confirmation without auth headers."""
        ok, status, data, err_code, error = self._request_json(
            "GET", "/api/health", include_auth=False
        )
        if not ok or not isinstance(data, dict) or not _is_positive_health(data):
            return {
                "ok": False,
                "status": "offline" if err_code == "offline" else "error",
                "http_status": status,
                "error_code": err_code or "invalid_health_payload",
                "error": error or "invalid or negative health payload",
            }
        return {
            "ok": True,
            "status": str(data.get("status") or "ok"),
            "http_status": status,
            "data": data,
        }

    def search(
        self,
        query: str = "",
        *,
        project: str,
        obs_type: str | None = None,
        result_type: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Step 1 index discovery via ``GET /api/search?format=json``."""
        clean_project = validate_project(project)
        params: dict[str, str] = {
            "format": "json",
            "project": clean_project,
            "limit": str(max(1, min(int(limit), 100))),
        }
        if isinstance(query, str) and query.strip():
            params["query"] = query.strip()
        if isinstance(obs_type, str) and obs_type.strip():
            params["obs_type"] = obs_type.strip()
        if isinstance(result_type, str) and result_type.strip():
            params["type"] = result_type.strip()
        path = f"/api/search?{urllib.parse.urlencode(params)}"
        ok, status, data, err_code, error = self._request_json("GET", path)
        if not ok or not isinstance(data, dict) or _is_payload_refusal(data):
            return {
                "ok": False,
                "offline": err_code == "offline",
                "security_error": err_code in _SECURITY_REFUSAL_ERRORS,
                "error_code": err_code,
                "project": clean_project,
                "query": query,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
                "http_status": status,
                "error": error or "search unavailable",
            }
        observations = _filter_by_project(data.get("observations"), clean_project)
        sessions = _filter_by_project(data.get("sessions"), clean_project)
        prompts = _filter_by_project(data.get("prompts"), clean_project)
        return {
            "ok": True,
            "offline": False,
            "project": clean_project,
            "query": data.get("query", query),
            "observations": observations,
            "sessions": sessions,
            "prompts": prompts,
            "totalResults": len(observations) + len(sessions) + len(prompts),
        }

    def semantic_context(
        self,
        *,
        query: str,
        project: str,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Step 1b semantic fallback via ``POST /api/context/semantic`` when ``len >= 20``."""
        clean_project = validate_project(project)
        clean_query = query.strip() if isinstance(query, str) else ""
        if len(clean_query) < SEMANTIC_MIN_QUERY_CHARS:
            return {
                "ok": True,
                "skipped": True,
                "reason": "query_too_short",
                "project": clean_project,
                "context": "",
                "observation_ids": [],
                "count": 0,
            }
        ok, status, data, err_code, error = self._request_json(
            "POST",
            "/api/context/semantic",
            payload={
                "q": clean_query,
                "project": clean_project,
                "limit": max(1, min(int(limit), 100)),
                "format": "index",
            },
        )
        if not ok or not isinstance(data, dict) or _is_payload_refusal(data):
            return {
                "ok": False,
                "offline": err_code == "offline",
                "security_error": err_code in _SECURITY_REFUSAL_ERRORS,
                "error_code": err_code,
                "project": clean_project,
                "context": "",
                "observation_ids": [],
                "count": 0,
                "http_status": status,
                "error": error or "semantic context unavailable",
            }
        context_text = data.get("context")
        if not isinstance(context_text, str):
            context_text = ""
        obs_ids = extract_observation_ids(context_text, query=clean_query)
        return {
            "ok": True,
            "offline": False,
            "project": clean_project,
            "context": context_text,
            "observation_ids": obs_ids,
            "count": data.get("count", len(obs_ids)),
        }

    def timeline(
        self,
        *,
        project: str,
        anchor: int | None = None,
        query: str | None = None,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> dict[str, Any]:
        """Step 2 chronological context via ``GET /api/timeline`` (``anchor`` XOR ``query``)."""
        clean_project = validate_project(project)
        has_anchor = anchor is not None
        clean_query = query.strip() if isinstance(query, str) and query.strip() else None
        has_query = clean_query is not None
        if has_anchor == has_query:
            raise ClaudeMemError(
                "timeline requires exactly one of anchor or query (mutually exclusive)"
            )
        params: dict[str, str] = {
            "project": clean_project,
            "depth_before": str(max(0, min(int(depth_before), 50))),
            "depth_after": str(max(0, min(int(depth_after), 50))),
        }
        if has_anchor:
            if (
                isinstance(anchor, bool)
                or not isinstance(anchor, int)
                or anchor <= 0
                or len(str(anchor)) > MAX_OBS_ID_DIGITS
            ):
                raise ClaudeMemError("anchor must be a positive <=20-digit integer")
            params["anchor"] = str(anchor)
        else:
            assert clean_query is not None
            params["query"] = clean_query
        path = f"/api/timeline?{urllib.parse.urlencode(params)}"
        ok, status, data, err_code, error = self._request_json("GET", path)
        if not ok or not isinstance(data, dict) or _is_payload_refusal(data):
            return {
                "ok": False,
                "offline": err_code == "offline",
                "security_error": err_code in _SECURITY_REFUSAL_ERRORS,
                "error_code": err_code,
                "project": clean_project,
                "text": "",
                "observation_ids": [],
                "http_status": status,
                "error": error or "timeline unavailable",
            }
        content = data.get("content")
        text_parts: list[str] = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
        timeline_text = "\n".join(text_parts)
        return {
            "ok": True,
            "offline": False,
            "project": clean_project,
            "text": timeline_text,
            "observation_ids": extract_observation_ids(timeline_text, query=clean_query),
        }

    def observations_batch(
        self,
        *,
        ids: Sequence[int],
        project: str,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Step 3 full observation fetch via ``POST /api/observations/batch`` (``countAccess: false``)."""
        clean_project = validate_project(project)
        clean_ids: list[int] = []
        for item in ids:
            if (
                isinstance(item, bool)
                or not isinstance(item, int)
                or item <= 0
                or len(str(item)) > MAX_OBS_ID_DIGITS
            ):
                raise ClaudeMemError("observation ids must be positive <=20-digit integers")
            if item not in clean_ids:
                clean_ids.append(item)
            if len(clean_ids) >= MAX_OBSERVATION_IDS:
                break
        if not clean_ids:
            return {
                "ok": True,
                "offline": False,
                "project": clean_project,
                "observations": [],
            }
        ok, status, data, err_code, error = self._request_json(
            "POST",
            "/api/observations/batch",
            payload={
                "ids": clean_ids,
                "project": clean_project,
                "countAccess": False,
                "limit": max(1, min(int(limit), MAX_OBSERVATION_IDS)),
            },
        )
        if not ok or _is_payload_refusal(data):
            return {
                "ok": False,
                "offline": err_code == "offline",
                "security_error": err_code in _SECURITY_REFUSAL_ERRORS,
                "error_code": err_code,
                "project": clean_project,
                "observations": [],
                "http_status": status,
                "error": error or "observations batch unavailable",
            }
        if isinstance(data, list):
            raw_observations = data
        elif isinstance(data, dict):
            raw_observations = data.get("observations", [])
        else:
            raw_observations = []
        observations = _filter_by_project(raw_observations, clean_project)
        return {
            "ok": True,
            "offline": False,
            "project": clean_project,
            "observations": observations,
        }

    def progressive_recall(
        self,
        *,
        query: str,
        project: str,
        obs_type: str | None = None,
        limit: int = 5,
        depth_before: int = 2,
        depth_after: int = 2,
        include_timeline: bool = True,
    ) -> dict[str, Any]:
        """Execute 3-step progressive disclosure recall (search -> timeline -> batch)."""
        clean_project = validate_project(project)
        clean_query = query.strip() if isinstance(query, str) else ""
        step1 = self.search(
            project=clean_project, query=clean_query, obs_type=obs_type, limit=limit
        )
        candidate_ids: list[int] = []
        for obs in step1.get("observations", []):
            obs_id = obs.get("id")
            if (
                isinstance(obs_id, int)
                and not isinstance(obs_id, bool)
                and obs_id > 0
                and len(str(obs_id)) <= MAX_OBS_ID_DIGITS
            ):
                if obs_id not in candidate_ids:
                    candidate_ids.append(obs_id)

        has_obs_type = isinstance(obs_type, str) and bool(obs_type.strip())
        semantic_result: dict[str, Any] | None = None
        if (
            not candidate_ids
            and not has_obs_type
            and not step1.get("security_error")
            and len(clean_query) >= SEMANTIC_MIN_QUERY_CHARS
        ):
            semantic_result = self.semantic_context(
                query=clean_query, project=clean_project, limit=limit
            )
            for obs_id in semantic_result.get("observation_ids", []):
                if obs_id not in candidate_ids:
                    candidate_ids.append(obs_id)

        timeline_result: dict[str, Any] | None = None
        if include_timeline and candidate_ids:
            timeline_result = self.timeline(
                project=clean_project,
                anchor=candidate_ids[0],
                depth_before=depth_before,
                depth_after=depth_after,
            )

        batch_ids = candidate_ids[: max(1, min(int(limit), MAX_OBSERVATION_IDS))]
        batch_result = (
            self.observations_batch(ids=batch_ids, project=clean_project, limit=limit)
            if batch_ids
            else {"ok": step1.get("ok", False), "offline": step1.get("offline", False), "observations": []}
        )
        return {
            "ok": bool(step1.get("ok") or (semantic_result and semantic_result.get("ok"))),
            "offline": bool(step1.get("offline"))
            and (semantic_result is None or bool(semantic_result.get("offline"))),
            "project": clean_project,
            "query": clean_query,
            "index": step1,
            "semantic": semantic_result,
            "timeline": timeline_result,
            "observations": batch_result.get("observations", []),
        }

    def save_memory(
        self,
        *,
        text: str,
        project: str,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly save a durable memory via ``POST /api/memory/save`` after redaction."""
        clean_project = validate_project(project)
        if not isinstance(text, str):
            raise ClaudeMemError("text must be a string")
        redacted_text = redact_sensitive_text(text).strip()
        if not redacted_text:
            return {
                "ok": True,
                "saved": False,
                "skipped": True,
                "reason": "empty_after_redaction",
                "project": clean_project,
            }
        payload: dict[str, Any] = {
            "text": redacted_text,
            "project": clean_project,
        }
        if title is not None:
            if not isinstance(title, str):
                raise ClaudeMemError("title must be a string")
            redacted_title = redact_sensitive_text(title).strip()
            if redacted_title:
                payload["title"] = redacted_title
        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise ClaudeMemError("metadata must be a mapping")
            payload["metadata"] = redact_recursive(dict(metadata))
        if cwd is not None:
            if not isinstance(cwd, str) or not cwd.strip():
                raise ClaudeMemError("cwd must be a non-empty string when provided")
            payload["cwd"] = cwd.strip()
        ok, status, data, err_code, error = self._request_json(
            "POST", "/api/memory/save", payload=payload
        )
        if not ok or _is_payload_refusal(data):
            return {
                "ok": False,
                "saved": False,
                "offline": err_code == "offline",
                "project": clean_project,
                "http_status": status,
                "error": error or "memory save unavailable",
            }
        return {
            "ok": True,
            "saved": True,
            "offline": False,
            "project": clean_project,
            "response": data,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claude-mem",
        description="Opt-in Claude-Mem progressive disclosure bridge for claude-obsidian.",
    )
    parser.add_argument(
        "--worker-url",
        default=None,
        help=f"Worker base URL (default: CLAUDE_MEM_URL or {DEFAULT_WORKER_URL})",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicitly allow a non-loopback worker URL.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("health", help="Probe local worker health.")

    recall_parser = subparsers.add_parser(
        "recall", help="Run 3-step progressive disclosure recall."
    )
    recall_parser.add_argument("--project", required=True, help="Isolated project name.")
    recall_parser.add_argument("--query", required=True, help="Search query.")
    recall_parser.add_argument("--limit", type=int, default=5, help="Max results.")

    save_parser = subparsers.add_parser(
        "save", help="Explicitly save a durable memory after redaction."
    )
    save_parser.add_argument("--project", required=True, help="Isolated project name.")
    save_parser.add_argument("--text", required=True, help="Memory text to save.")
    save_parser.add_argument("--title", default=None, help="Optional memory title.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = ClaudeMemConfig.from_env()
    base_url = args.worker_url or config.base_url
    allow_remote = bool(args.allow_remote or config.allow_remote)
    try:
        client = ClaudeMemClient(
            base_url=base_url,
            token=config.token,
            allow_remote=allow_remote,
        )
        if args.command == "health":
            result = client.health()
        elif args.command == "recall":
            result = client.progressive_recall(
                query=args.query, project=args.project, limit=args.limit
            )
        elif args.command == "save":
            result = client.save_memory(
                text=args.text, project=args.project, title=args.title
            )
        else:  # pragma: no cover
            parser.error(f"unknown command: {args.command}")
            return 2
    except ClaudeMemError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


__all__ = [
    "ClaudeMemClient",
    "ClaudeMemConfig",
    "ClaudeMemError",
    "DEFAULT_WORKER_URL",
    "HOSTED_MCP_URL",
    "PINNED_STDIO_MCP",
    "USER_AGENT",
    "extract_observation_ids",
    "main",
    "redact_recursive",
    "redact_sensitive_text",
    "validate_project",
    "validate_worker_url",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
