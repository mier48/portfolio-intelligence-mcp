from __future__ import annotations

import httpx
import pytest

from portfolio_intelligence.config import Settings
from portfolio_intelligence.server import build_app


@pytest.mark.asyncio
async def test_health_routes() -> None:
    settings = Settings(
        portfolio_compute_mode="thread",
        mcp_transport="http",
        rate_limit_per_minute=10_000,
    )
    app = build_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        r = await client.get("/health/live")
        assert r.status_code == 200 and r.json() == {"status": "ok"}
        r = await client.get("/health/ready")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_persistence_enabled_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from portfolio_intelligence.config import load_settings

    monkeypatch.setenv("PORTFOLIO_PERSISTENCE_ENABLED", "true")
    with pytest.raises(ValueError, match="not supported"):
        load_settings()


def test_production_requires_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from portfolio_intelligence.config import load_settings

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("MCP_TRANSPORT", "http")
    with pytest.raises(ValueError, match="MCP_AUTH_ENABLED"):
        load_settings()


def test_host_allowlist_enforced() -> None:
    # TestClient runs the Starlette lifespan so the streamable-http session
    # manager task group is initialized before /mcp requests are handled.
    from starlette.testclient import TestClient

    settings = Settings(
        portfolio_compute_mode="thread",
        mcp_transport="http",
        mcp_allowed_hosts=["allowed.example.com"],
        rate_limit_per_minute=10_000,
    )
    app = build_app(settings)
    with TestClient(app) as client:
        # /health is a custom route — unrestricted; /mcp enforces Host
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        }
        bad = client.post("/mcp", json=body, headers={"host": "evil.com"})
        assert bad.status_code in (400, 403, 421)
        ok = client.post("/mcp", json=body, headers={"host": "allowed.example.com"})
        assert ok.status_code == 200


def test_production_requires_allowed_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    from portfolio_intelligence.config import load_settings

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("MCP_TRANSPORT", "http")
    monkeypatch.setenv("MCP_AUTH_ENABLED", "true")
    monkeypatch.setenv("OAUTH_ISSUER_URL", "https://i.example.com")
    monkeypatch.setenv("OAUTH_JWKS_URL", "https://i.example.com/jwks")
    monkeypatch.setenv("OAUTH_AUDIENCE", "https://mcp.example.com")
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    with pytest.raises(ValueError, match="MCP_ALLOWED_HOSTS"):
        load_settings()
