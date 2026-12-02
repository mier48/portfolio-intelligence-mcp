from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest
from mcp.server.mcpserver import MCPServer

from portfolio_intelligence.config import Settings
from portfolio_intelligence.models.domain import (
    Portfolio,
    Position,
    ReturnObservation,
    ReturnSeries,
)


@pytest.fixture()
def settings() -> Settings:
    # compute_mode="thread" avoids spawning processes during tests.
    return Settings(portfolio_compute_mode="thread", rate_limit_per_minute=10_000)


def make_series(
    instrument_id: str,
    values: list[float],
    *,
    start: date = date(2024, 1, 1),
    step_days: int = 1,
    frequency: str = "daily",
    currency: str = "EUR",
    return_type: str = "simple",
) -> ReturnSeries:
    return ReturnSeries(
        instrument_id=instrument_id,
        currency=currency,
        frequency=frequency,  # type: ignore[arg-type]
        return_type=return_type,  # type: ignore[arg-type]
        observations=[
            ReturnObservation(date=start + timedelta(days=i * step_days), value=v)
            for i, v in enumerate(values)
        ],
        source="test",
    )


def make_portfolio(**kwargs: Any) -> Portfolio:
    from decimal import Decimal

    defaults: dict[str, Any] = {
        "base_currency": "EUR",
        "cash": Decimal("1000"),
        "positions": [
            Position(
                instrument_id="AAA",
                quantity=Decimal("10"),
                current_price=Decimal("100"),
                price_currency="EUR",
                fx_to_base=Decimal("1"),
                asset_class="equity",
                sector="tech",
            ),
            Position(
                instrument_id="BBB",
                quantity=Decimal("5"),
                current_price=Decimal("200"),
                price_currency="EUR",
                fx_to_base=Decimal("1"),
                asset_class="bond",
                sector="govt",
            ),
        ],
    }
    defaults.update(kwargs)
    return Portfolio(**defaults)


class SessionClient:
    """Opens and closes a fresh MCP connection per call so the anyio
    task group always enters/exits inside the test's own task."""

    def __init__(self, server: MCPServer[None]) -> None:
        self._server = server

    async def call_tool(self, *args: Any, **kwargs: Any) -> Any:
        from mcp import Client

        async with Client(self._server) as c:
            return await c.call_tool(*args, **kwargs)

    async def list_tools(self) -> Any:
        from mcp import Client

        async with Client(self._server) as c:
            return await c.list_tools()


@pytest.fixture()
def client(settings: Settings) -> SessionClient:
    from portfolio_intelligence.server import build_server

    server, _ = build_server(settings)
    return SessionClient(server)
