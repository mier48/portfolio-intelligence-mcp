<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/header-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/header-light.svg">
    <img alt="Portfolio Intelligence — Financial Intelligence MCP" src="docs/assets/header-light.svg" width="100%">
  </picture>
</p>

<p align="center"><strong>English</strong> · <a href="README.es.md">Español</a></p>

<p align="center">
  Quantitative portfolio analysis MCP server: position sizing, risk,<br>
  allocation optimization, rebalancing, simulation, stress, Monte Carlo, backtesting and DCF valuation.<br>
  Deterministic computation, no outbound calls, no persistence.
</p>

<p align="center">
  <a href="https://github.com/mier48/portfolio-intelligence-mcp/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/mier48/portfolio-intelligence-mcp/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12%2B-4F46E5?style=flat-square&labelColor=3B3F45">
  <img alt="MCP SDK" src="https://img.shields.io/badge/MCP%20SDK-2.3.0-4F46E5?style=flat-square&labelColor=3B3F45">
  <img alt="Transport" src="https://img.shields.io/badge/Transport-Streamable%20HTTP%20%C2%B7%20stdio-4F46E5?style=flat-square&labelColor=3B3F45">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-slim%20multi--stage-4F46E5?style=flat-square&labelColor=3B3F45">
  <img alt="Types" src="https://img.shields.io/badge/pyright-strict-4F46E5?style=flat-square&labelColor=3B3F45">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#tools">Tools</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#response-contract">Contract</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#security-and-operations">Security</a> ·
  <a href="#documentation">Documentation</a>
</p>

---

## Principles

| Principle | Consequence in the code |
|---|---|
| Stateless | Every tool receives all its data as parameters; `PORTFOLIO_PERSISTENCE_ENABLED` only accepts `false` (startup refuses `true`). |
| No outbound network | No HTTP client to third parties; `openWorldHint=false` on all 12 tools. |
| Deterministic | Same parameters → same result. Monte Carlo requires `seed`; the backtest accounts for splits, dividends and `next_open`/`next_close` ordering without look-ahead. |
| Explicit limits | Sizes, iterations and compute time are bounded by configuration; exceeding them returns `COMPUTATION_LIMIT`. |
| Money as `Decimal` | Amounts serialize as strings (`Money`/`MoneyInput`) — never binary floats in the contract. |
| Structured errors | Every failure returns `{code, message, retryable, request_id}`; even SDK schema violations are rewritten to `INVALID_INPUT`. |

## Tools

All 12 tools are `readOnlyHint` and `idempotentHint`; `openWorldHint=false` (no external sources). Parameter and response details in [docs/tools.md](docs/tools.md) (Spanish).

| Tool | Description | Key inputs |
|---|---|---|
| `portfolio_validate_profile` | Validates a declared risk profile. | `profile` |
| `portfolio_analyze_holdings` | Current portfolio metrics and price age. | `portfolio`, `max_price_age_seconds?` |
| `portfolio_calculate_position_size` | Risk-based position sizing; includes `estimated_loss_including_costs`. | `capital`, `risk_budget_pct`, `entry_price`, `stop_price`, `fx_to_base`, `fees?` |
| `portfolio_calculate_risk` | VaR/CVaR, volatility, Sharpe/Sortino, beta. | `weights`, `return_series`, `confidence_level?`, `benchmark_series?` |
| `portfolio_calculate_correlation` | Correlation matrix. | `return_series`, `method?`, `min_observations?` |
| `portfolio_optimize_allocation` | Markowitz with in-house Ledoit-Wolf (no sklearn). | `return_series`, `constraints`, `objective`, `covariance_method?` |
| `portfolio_calculate_rebalancing` | Orders to reach target weights. | `portfolio`, `target_weights`, `fee_model?`, `lot_sizes?` |
| `portfolio_simulate_investment` | Deterministic scenario projection (closed-form annuity). | `initial_capital`, `monthly_contribution`, `horizon_months`, `scenarios` |
| `portfolio_stress_test` | Declarative stress scenarios. | `portfolio`, `scenarios` |
| `portfolio_monte_carlo` | Bootstrap / block bootstrap reproducible via `seed`. | `initial_capital`, `weights`, `return_series`, `horizon_months`, `simulations`, `seed` |
| `portfolio_backtest_strategy` | Declarative backtest with splits, dividends and execution model. | `strategy`, `prices`, `initial_capital`, `execution_model?` |
| `portfolio_calculate_intrinsic_value` | DCF with optional mid-year convention. | `cash_flow_forecasts`, `discount_rate`, `terminal_growth`, `net_debt`, `diluted_shares` |

## Architecture

```mermaid
flowchart LR
    Client -->|JSON-RPC /mcp or stdio| Server[MCPServer]
    Server --> Auth[JWT verifier<br/>OAuth 2.0 RS256/ES256]
    Server --> Wrap[tool wrapper<br/>rate limit · semaphore · metrics]
    Wrap --> Svc[PortfolioService]
    Svc --> Engines[pure engines<br/>risk · optimizer · sizing<br/>monte_carlo · backtesting<br/>valuation · stress · ...]
    Wrap -->|compute_mode=process| Pool[process pool<br/>anyio.to_process]
    Pool --> Engines
```

Tools validate input with strict pydantic, go through a single wrapper
(rate limit + semaphore + metrics + error mapping) and delegate to pure,
testable engines. With `PORTFOLIO_COMPUTE_MODE=process`, heavy computation
runs in a process pool with `fail_after`; `thread` exists for tests.
`StructuredErrorMCPServer` rewrites SDK schema violations to the contract's
`INVALID_INPUT` payload.

## Response contract

Every successful response is an envelope with `schema_version`, `status`,
`data`, `sources`, `warnings`, `pagination` (where applicable),
`retrieved_at` and `request_id`. Errors return `is_error` with
`structured_content` `{code, message, retryable, request_id, details}`.

```json
{
  "schema_version": "1.0",
  "status": "ok",
  "request_id": "req_…",
  "data": { "quantity": 10, "notional": "1000", "estimated_loss_at_stop": "50", "estimated_loss_including_costs": "62" },
  "warnings": []
}
```

<details>
<summary>Error codes</summary>

`INVALID_INPUT` · `NOT_FOUND` · `AMBIGUOUS_INSTRUMENT` · `DATA_NOT_ENTITLED` ·
`RATE_LIMITED` · `UPSTREAM_UNAVAILABLE` · `STALE_DATA` · `INSUFFICIENT_DATA` ·
`COMPUTATION_LIMIT` · `INFEASIBLE_CONSTRAINTS` · `UNAUTHORIZED` ·
`INTERNAL_ERROR` (unexpected exceptions; added to the spec list, see
[docs/decisions.md](docs/decisions.md)).

</details>

## Quick start

```bash
uv sync
uv run portfolio-intelligence-mcp          # stdio
# or: uv run python -m portfolio_intelligence
```

```bash
MCP_TRANSPORT=http uv run portfolio-intelligence-mcp
# MCP at http://127.0.0.1:8000/mcp · health at /health/live and /health/ready
```

```bash
docker build -t portfolio-intelligence-mcp .
docker run --rm -p 8000:8000 portfolio-intelligence-mcp
# or: docker compose up --build   (the image already sets MCP_TRANSPORT=http, MCP_HOST=0.0.0.0)
```

```bash
npx @modelcontextprotocol/inspector uv run portfolio-intelligence-mcp
```

## Configuration

Copy `.env.example` to `.env`. Essentials:

| Variable | Default | Description |
|---|---|---|
| `MCP_TRANSPORT` | `stdio` | `stdio` local · `http` for Docker/production |
| `PORTFOLIO_COMPUTE_MODE` | `process` | Real process pool · `thread` for tests |
| `PORTFOLIO_PERSISTENCE_ENABLED` | `false` | Only accepts `false` (stateless by design) |
| `MCP_AUTH_ENABLED` | `false` | Required in production with HTTP |
| `MCP_ALLOWED_HOSTS` | — | Required in production with HTTP (e.g. `mcp.example.com`) |

<details>
<summary>Full variable table</summary>

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development` \| `test` \| `production` |
| `MCP_TRANSPORT` | `stdio` | MCP transport |
| `MCP_HOST` | `127.0.0.1` | HTTP bind |
| `MCP_PORT` | `8000` | HTTP port |
| `MCP_ALLOWED_HOSTS` | — | Allowed hosts (DNS rebinding protection) |
| `MCP_ALLOWED_ORIGINS` | — | Allowed origins |
| `MCP_MAX_REQUEST_BYTES` | `4194304` | Maximum request size |
| `MCP_AUTH_ENABLED` | `false` | JWT verification enabled |
| `OAUTH_ISSUER_URL` | — | Expected token issuer |
| `OAUTH_JWKS_URL` | — | JWKS endpoint |
| `OAUTH_AUDIENCE` | — | Expected audience |
| `MCP_RESOURCE_URL` | — | Resource server URL |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-identity limit |
| `MAX_CONCURRENT_TOOL_CALLS` | `8` | Global tool semaphore |
| `METRICS_ENABLED` | `false` | Exposes `/metrics` |
| `LOG_LEVEL` | `INFO` | JSON log level |
| `PORTFOLIO_MAX_ASSETS` | `50` | Max. assets per portfolio |
| `PORTFOLIO_MAX_OBSERVATIONS_PER_ASSET` | `5000` | Observations per series |
| `PORTFOLIO_MAX_TOTAL_OBSERVATIONS` | `100000` | Total observations |
| `PORTFOLIO_MAX_SIMULATIONS` | `10000` | Monte Carlo paths |
| `PORTFOLIO_MAX_SIMULATION_STEPS` | `10000000` | Total simulation steps |
| `PORTFOLIO_COMPUTE_TIMEOUT_SECONDS` | `20` | `fail_after` for computation → `COMPUTATION_LIMIT` |
| `PORTFOLIO_MAX_WORKERS` | `2` | Pool processes |
| `PORTFOLIO_TRADING_DAYS_PER_YEAR` | `252` | Annualization factor |
| `PORTFOLIO_PERSISTENCE_ENABLED` | `false` | `false` only |
| `PORTFOLIO_COMPUTE_MODE` | `process` | `process` \| `thread` |

</details>

## Security and operations

- **OAuth 2.0 resource server**: RS256/ES256 JWT verification via JWKS
  (`OAUTH_ISSUER_URL`, `OAUTH_JWKS_URL`, `OAUTH_AUDIENCE`); required scope
  `portfolio:analyze`. Production + HTTP requires `MCP_AUTH_ENABLED=true`.
- **Transport security**: `MCP_ALLOWED_HOSTS`/`MCP_ALLOWED_ORIGINS` for
  DNS-rebinding protection; empty in production → the server refuses to start.
- **Rate limiting**: `RATE_LIMIT_PER_MINUTE` per identity +
  `MAX_CONCURRENT_TOOL_CALLS` global → `RATE_LIMITED`.
- **No-leak errors**: validation details never return user values (field
  names only).
- **Health**: `GET /health/live`, `GET /health/ready`; optional `/metrics`.
- **Logs** in JSON with `request_id` per call.

## Quality

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright          # strict, 0 errors
uv run pytest           # unit + integration + contract
uv run pip-audit
```

CI (`.github/workflows/ci.yml`): ruff, format, pyright, pytest and
`docker build` on every push/PR.

## Scope and limitations

- Cash earns no return; it is fixed at `min_cash_weight` in the optimizer.
- No `scikit-learn`: in-house Ledoit-Wolf (verified against sklearn in tests).
- `dataset_id` (P1) and parametric Monte Carlo are not implemented.
- Turnover = one-way `Σ|Δw|/2`; MC steps = `months × round(ppy/12)`;
  full conventions in [docs/decisions.md](docs/decisions.md).
- **ChatGPT**: full MCP support requires Business/Enterprise plans
  (Pro allows read-only connectors per OpenAI documentation);
  register the HTTPS endpoint with OAuth behind a TLS-terminating proxy.
- Outputs are mathematical results conditioned on the supplied parameters;
  **they do not constitute investment advice** or a suitability assessment.

## Documentation

- [docs/tools.md](docs/tools.md) — 12-tool reference (Spanish)
- [docs/data-providers.md](docs/data-providers.md) — sources and notes (no outbound applies) (Spanish)
- [docs/decisions.md](docs/decisions.md) — deviations and conventions (Spanish)

---

## Financial Intelligence MCP

| Repository | Role |
|---|---|
| **portfolio-intelligence-mcp** (this one) | Quantitative portfolio analysis |
| [market-intelligence-mcp](https://github.com/mier48/market-intelligence-mcp) | Market data with provenance |
| [financial-news-mcp](https://github.com/mier48/financial-news-mcp) | News, filings and macro |
