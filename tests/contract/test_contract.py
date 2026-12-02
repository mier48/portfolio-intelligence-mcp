"""Contract tests: tool naming, annotations, schemas, error shape, strict JSON."""

from __future__ import annotations

import json

from mcp import Client

EXPECTED_TOOLS = {
    "portfolio_validate_profile",
    "portfolio_analyze_holdings",
    "portfolio_calculate_position_size",
    "portfolio_calculate_risk",
    "portfolio_calculate_correlation",
    "portfolio_optimize_allocation",
    "portfolio_calculate_rebalancing",
    "portfolio_simulate_investment",
    "portfolio_stress_test",
    "portfolio_monte_carlo",
    "portfolio_backtest_strategy",
    "portfolio_calculate_intrinsic_value",
}


async def test_all_tools_registered_with_prefix(client: Client) -> None:
    tools = (await client.list_tools()).tools
    names = {t.name for t in tools}
    assert names == EXPECTED_TOOLS
    assert all(n.startswith("portfolio_") for n in names)


async def test_annotations_and_output_schema(client: Client) -> None:
    tools = (await client.list_tools()).tools
    for t in tools:
        ann = t.annotations
        assert ann is not None
        assert ann.read_only_hint is True
        assert ann.destructive_hint is False
        assert ann.idempotent_hint is True
        assert ann.open_world_hint is False
        assert t.output_schema, f"{t.name} missing outputSchema"
        assert t.input_schema["type"] == "object"


async def test_error_payload_shape(client: Client) -> None:
    r = await client.call_tool(
        "portfolio_calculate_position_size",
        {
            "capital": "1000",
            "risk_budget_pct": 0.01,
            "entry_price": "100",
            "stop_price": "200",
            "fx_to_base": "1",
        },
    )
    assert r.is_error
    err = r.structured_content
    assert err["code"] == "INVALID_INPUT"
    assert err["retryable"] is False
    assert err["request_id"].startswith("req_")
    assert "details" in err


async def test_strict_json_serialization(client: Client) -> None:
    r = await client.call_tool(
        "portfolio_analyze_holdings",
        {
            "portfolio": {
                "base_currency": "EUR",
                "cash": "500",
                "positions": [
                    {
                        "instrument_id": "X",
                        "quantity": "2",
                        "current_price": "100",
                        "price_currency": "EUR",
                        "fx_to_base": "1",
                        "asset_class": "equity",
                    }
                ],
            }
        },
    )
    assert not r.is_error
    # strict encoder: would raise on NaN/Inf
    text = json.dumps(r.structured_content, allow_nan=False)
    assert '"status":"ok"' in text or '"status": "ok"' in text
    data = r.structured_content["data"]
    assert data["total_value_base"] == "700"
    assert data["positions"][0]["value_base"] == "200"


async def test_schema_violation_is_invalid_input(client: Client) -> None:
    """SDK argument-validation failures are rewritten by middleware into the
    stable INVALID_INPUT payload (field names only, no values)."""
    r = await client.call_tool(
        "portfolio_analyze_holdings",
        {"portfolio": {"base_currency": "EUR", "cash": -5}},
    )
    assert r.is_error
    err = r.structured_content
    assert err["code"] == "INVALID_INPUT"
    assert err["retryable"] is False
    assert err["request_id"].startswith("req_")
    assert "cash" in str(err["details"]["fields"])
    # rejected values must not be echoed back
    assert "-5" not in json.dumps(err)
