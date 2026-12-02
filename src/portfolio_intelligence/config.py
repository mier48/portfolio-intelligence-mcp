"""Environment-driven settings (pydantic-settings)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BeforeValidator, SecretStr
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# NoDecode: pydantic-settings would otherwise require JSON arrays in env vars.
CommaList = Annotated[
    list[str],
    NoDecode,
    BeforeValidator(
        lambda v: [s.strip() for s in v.split(",") if s.strip()] if isinstance(v, str) else v
    ),
]

SERVER_SCOPE = "portfolio:analyze"
SERVER_NAME = "portfolio-intelligence-mcp"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"

    mcp_transport: Literal["stdio", "http"] = "stdio"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8000
    mcp_allowed_hosts: CommaList = []
    mcp_allowed_origins: CommaList = []
    mcp_max_request_bytes: int = 4 * 1024 * 1024

    mcp_auth_enabled: bool = False
    mcp_auth_mode: Literal["oauth", "cloudflare_access", "token"] = "oauth"
    mcp_auth_token: SecretStr = SecretStr("")
    oauth_issuer_url: str = ""
    oauth_jwks_url: str = ""
    oauth_audience: str = ""
    mcp_resource_url: str = ""

    rate_limit_per_minute: int = 60
    max_concurrent_tool_calls: int = 8
    metrics_enabled: bool = False
    log_level: str = "INFO"

    # Portfolio engine limits (spec 4.6)
    portfolio_max_assets: int = 50
    portfolio_max_observations_per_asset: int = 5000
    portfolio_max_total_observations: int = 100_000
    portfolio_max_simulations: int = 10_000
    portfolio_max_simulation_steps: int = 10_000_000
    portfolio_compute_timeout_seconds: float = 20.0
    portfolio_max_workers: int = 2
    portfolio_trading_days_per_year: int = 252
    portfolio_persistence_enabled: bool = False

    # "thread" is for tests only; production uses "process".
    portfolio_compute_mode: Literal["process", "thread"] = "process"


def load_settings() -> Settings:
    settings = Settings()
    if settings.portfolio_persistence_enabled:
        msg = (
            "PORTFOLIO_PERSISTENCE_ENABLED=true is not supported: "
            "this server is stateless and only 'false' is accepted"
        )
        raise ValueError(msg)
    if settings.app_env == "production" and settings.mcp_transport == "http":
        if not settings.mcp_auth_enabled:
            msg = (
                "Refusing to start: APP_ENV=production with HTTP transport "
                "requires MCP_AUTH_ENABLED=true"
            )
            raise ValueError(msg)
        if not settings.mcp_allowed_hosts:
            msg = (
                "Refusing to start: APP_ENV=production with HTTP transport "
                "requires MCP_ALLOWED_HOSTS (e.g. 'mcp.example.com') to be set"
            )
            raise ValueError(msg)
    return settings
