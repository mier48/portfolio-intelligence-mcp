"""Infrastructure tests: envelope helpers, auth verifier, rate limiter."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from pydantic import SecretStr

from portfolio_intelligence.config import Settings
from portfolio_intelligence.infrastructure.auth import JWTTokenVerifier
from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.infrastructure.rate_limit import RateLimiter
from portfolio_intelligence.models.common import (
    make_cursor,
    parse_cursor,
    sanitize_url,
)


def test_sanitize_url_strips_credentials() -> None:
    url = "https://x.test/data?a=1&apikey=SECRET&token=abc&api_key=zz"
    out = sanitize_url(url)
    assert "SECRET" not in out and "abc" not in out and "zz" not in out
    assert "a=1" in out


def test_cursor_roundtrip_and_fp_mismatch() -> None:
    params = {"a": 1, "b": "x"}
    c = make_cursor(50, params)
    assert parse_cursor(c, params) == 50
    with pytest.raises(AppError) as e:
        parse_cursor(c, {"a": 2})
    assert e.value.code == ErrorCode.INVALID_INPUT


def test_rate_limiter() -> None:
    rl = RateLimiter(per_minute=3, max_concurrent=2)
    rl.check("u")
    rl.check("u")
    rl.check("u")
    with pytest.raises(AppError) as e:
        rl.check("u")
    assert e.value.code == ErrorCode.RATE_LIMITED
    rl.check("other")


def _make_verifier() -> tuple[JWTTokenVerifier, Any, Any]:
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = private.public_key()

    class _Key:
        key = public

    class _StubJwks:
        def get_signing_key_from_jwt(self, token: str) -> _Key:
            return _Key()

    verifier = JWTTokenVerifier(
        jwks_url="https://issuer.test/jwks.json",
        issuer="https://issuer.test/",
        audience="https://mcp.example.com",
        required_scope="portfolio:analyze",
    )
    verifier._jwks = _StubJwks()  # type: ignore[assignment]
    return verifier, private, public


def _token(private: Any, **claims: Any) -> str:
    now = int(time.time())
    payload = {
        "iss": "https://issuer.test/",
        "aud": "https://mcp.example.com",
        "sub": "user-1",
        "client_id": "client-1",
        "scope": "portfolio:analyze other",
        "iat": now,
        "exp": now + 300,
        **claims,
    }
    return pyjwt.encode(payload, private, algorithm="RS256")


@pytest.mark.asyncio
async def test_auth_valid_token() -> None:
    verifier, private, _ = _make_verifier()
    token = await verifier.verify_token(_token(private))
    assert token is not None
    assert token.subject == "user-1"
    assert "portfolio:analyze" in token.scopes


@pytest.mark.asyncio
async def test_auth_rejections() -> None:
    verifier, private, _ = _make_verifier()
    now = int(time.time())

    bad = _token(private, aud="https://other.example.com")
    assert await verifier.verify_token(bad) is None

    bad = _token(private, iss="https://evil.test/")
    assert await verifier.verify_token(bad) is None

    bad = _token(private, exp=now - 100, iat=now - 400)
    assert await verifier.verify_token(bad) is None

    bad = _token(private, scope="news:read")
    assert await verifier.verify_token(bad) is None

    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    bad = _token(other)
    assert await verifier.verify_token(bad) is None


def test_static_bearer_http() -> None:
    from starlette.testclient import TestClient

    from portfolio_intelligence.server import build_app

    token = SecretStr("4d63d588260f474be07002dfcf0939724363720811cb46b4d7cb71055f331b18")
    settings = Settings(
        app_env="production",
        mcp_transport="http",
        mcp_allowed_hosts=["mcp.example.com"],
        mcp_auth_enabled=True,
        mcp_auth_mode="token",
        mcp_auth_token=token,
        mcp_resource_url="https://mcp.example.com/mcp",
        oauth_issuer_url="",
        oauth_jwks_url="",
        portfolio_compute_mode="thread",
    )
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }

    with TestClient(build_app(settings), base_url="https://mcp.example.com") as client:
        for headers in ({}, {"Authorization": "Bearer invalid"}):
            rejected = client.post("/mcp", json=body, headers=headers)
            assert rejected.status_code == 401
            assert "resource_metadata" not in rejected.headers["WWW-Authenticate"]

        authorization = {"Authorization": f"Bearer {token.get_secret_value()}"}
        authenticated = client.post("/mcp", json=body, headers=authorization)
        assert authenticated.status_code == 200
        assert authenticated.json()["result"]["serverInfo"]["name"] == "portfolio-intelligence-mcp"
        listing = client.post(
            "/mcp",
            headers=authorization,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert listing.status_code == 200 and listing.json()["result"]["tools"]
        assert client.get("/health/ready").status_code == 200
        assert client.get("/.well-known/oauth-protected-resource/mcp").status_code == 404

    with pytest.raises(ValueError, match="MCP_AUTH_TOKEN"):
        build_app(settings.model_copy(update={"mcp_auth_token": SecretStr("")}))


def test_cloudflare_access_http(monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.testclient import TestClient

    from portfolio_intelligence.server import build_app

    _, private, public = _make_verifier()
    monkeypatch.setattr(
        pyjwt.PyJWKClient,
        "get_signing_key_from_jwt",
        lambda *_args, **_kwargs: SimpleNamespace(key=public),
    )
    issuer = "https://team.cloudflareaccess.com"
    settings = Settings(
        mcp_transport="http",
        mcp_allowed_hosts=["mcp.example.com"],
        mcp_auth_enabled=True,
        mcp_auth_mode="cloudflare_access",
        mcp_resource_url="https://mcp.example.com/mcp",
        oauth_issuer_url=issuer,
        oauth_jwks_url=f"{issuer}/cdn-cgi/access/certs",
        oauth_audience="access-app",
    )
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    assertion = _token(private, iss=issuer, aud=["access-app"], type="app", scope=None)
    other_app = _token(private, iss=issuer, aud=["other-app"], type="app", scope=None)
    org_token = _token(private, iss=issuer, aud=["access-app"], type="org", scope=None)
    header = "Cf-Access-Jwt-Assertion"

    with TestClient(build_app(settings), base_url="https://mcp.example.com") as client:
        authenticated = client.post(
            "/mcp",
            json=body,
            headers={header: assertion, "Authorization": "Bearer oauth:client"},
        )
        assert authenticated.status_code == 200
        assert authenticated.json()["result"]["serverInfo"]["name"] == "portfolio-intelligence-mcp"
        for headers in (
            {},
            {"Authorization": f"Bearer {assertion}"},
            {header: other_app},
            {header: org_token},
        ):
            assert client.post("/mcp", json=body, headers=headers).status_code == 401
        duplicates = [(header, assertion), (header, other_app)]
        assert client.post("/mcp", json=body, headers=duplicates).status_code == 401
        assert client.get("/health/live").status_code == 200
        assert client.get("/.well-known/oauth-protected-resource/mcp").status_code == 404


def test_cloudflare_access_requires_application_audience() -> None:
    from portfolio_intelligence.server import build_app

    settings = Settings(
        mcp_transport="http",
        mcp_auth_enabled=True,
        mcp_auth_mode="cloudflare_access",
        mcp_resource_url="https://mcp.example.com/mcp",
        oauth_issuer_url="https://team.cloudflareaccess.com",
        oauth_jwks_url="https://team.cloudflareaccess.com/cdn-cgi/access/certs",
        oauth_audience="",
    )
    with pytest.raises(ValueError, match="OAUTH_AUDIENCE"):
        build_app(settings)


def test_internal_error_not_computation_limit() -> None:
    """Unexpected exceptions map to INTERNAL_ERROR, not COMPUTATION_LIMIT."""
    import anyio

    from portfolio_intelligence.infrastructure.rate_limit import RateLimiter
    from portfolio_intelligence.infrastructure.tool_wrapper import execute_tool

    async def boom(request_id: str):
        raise RuntimeError("boom")

    async def go():
        return await execute_tool("t", RateLimiter(100, 1), boom)

    res = anyio.run(go)
    from mcp.types import CallToolResult

    assert isinstance(res, CallToolResult)
    assert res.is_error
    assert res.structured_content["code"] == "INTERNAL_ERROR"
    assert res.structured_content["retryable"] is False


def test_sizing_loss_including_costs() -> None:
    from decimal import Decimal

    from portfolio_intelligence.models.domain import FeeModel
    from portfolio_intelligence.services.sizing import calculate_position_size

    res = calculate_position_size(
        capital=Decimal("5000"),
        risk_budget_pct=0.01,
        entry_price=Decimal("100"),
        stop_price=Decimal("95"),
        fx_to_base=Decimal("1"),
        lot_size=Decimal("1"),
        max_position_weight=0.20,
        fees=FeeModel(fixed=Decimal("1"), pct=0.0),
        slippage_per_unit=Decimal("0.5"),
    )
    # risk: q*5.5 + 2 <= 50 -> q=8
    assert res.quantity == Decimal("8")
    assert res.estimated_loss_at_stop == Decimal("40")
    # loss incl. costs = 8*5.5 + 2*1 = 46
    assert res.estimated_loss_including_costs == Decimal("46")
