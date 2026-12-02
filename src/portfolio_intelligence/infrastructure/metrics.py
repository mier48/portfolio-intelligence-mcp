"""Prometheus metrics for tool execution."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

TOOL_LATENCY = Histogram(
    "portfolio_tool_latency_seconds",
    "Tool execution latency",
    ["tool"],
)
TOOL_ERRORS = Counter(
    "portfolio_tool_errors_total",
    "Tool errors by stable code",
    ["tool", "code"],
)
TOOL_CALLS = Counter(
    "portfolio_tool_calls_total",
    "Tool calls",
    ["tool"],
)
RATE_LIMIT_HITS = Counter(
    "portfolio_rate_limited_total",
    "Rejected calls due to rate limiting",
    ["tool"],
)
