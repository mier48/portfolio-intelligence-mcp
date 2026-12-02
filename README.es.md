<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/header-dark.es.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/header-light.es.svg">
    <img alt="Portfolio Intelligence — Financial Intelligence MCP" src="docs/assets/header-light.es.svg" width="100%">
  </picture>
</p>

<p align="center"><a href="README.md">English</a> · <strong>Español</strong></p>

<p align="center">
  Servidor MCP de análisis cuantitativo de carteras: dimensionamiento, riesgo,<br>
  optimización de asignación, rebalanceo, simulación, estrés, Monte Carlo, backtesting y valoración DCF.<br>
  Cálculo determinista, sin llamadas salientes y sin persistencia.
</p>

<p align="center">
  <a href="https://github.com/mier48/portfolio-intelligence-mcp/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/mier48/portfolio-intelligence-mcp/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12%2B-4F46E5?style=flat-square&labelColor=3B3F45">
  <img alt="MCP SDK" src="https://img.shields.io/badge/MCP%20SDK-2.3.0-4F46E5?style=flat-square&labelColor=3B3F45">
  <img alt="Transporte" src="https://img.shields.io/badge/Transporte-Streamable%20HTTP%20%C2%B7%20stdio-4F46E5?style=flat-square&labelColor=3B3F45">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-slim%20multi--stage-4F46E5?style=flat-square&labelColor=3B3F45">
  <img alt="Tipos" src="https://img.shields.io/badge/pyright-strict-4F46E5?style=flat-square&labelColor=3B3F45">
</p>

<p align="center">
  <a href="#inicio-rápido">Inicio rápido</a> ·
  <a href="#herramientas">Herramientas</a> ·
  <a href="#arquitectura">Arquitectura</a> ·
  <a href="#contrato-de-respuesta">Contrato</a> ·
  <a href="#configuración">Configuración</a> ·
  <a href="#seguridad-y-operación">Seguridad</a> ·
  <a href="#documentación">Documentación</a>
</p>

---

## Principios

| Principio | Consecuencia en el código |
|---|---|
| Stateless | Cada tool recibe todos los datos como parámetros; `PORTFOLIO_PERSISTENCE_ENABLED` solo admite `false` (arranque rechazado si `true`). |
| Sin red saliente | No hay cliente HTTP a terceros; `openWorldHint=false` en las 12 herramientas. |
| Determinista | Mismos parámetros → mismo resultado. Monte Carlo exige `seed`; el backtest contabiliza splits, dividendos y orden `next_open`/`next_close` sin look-ahead. |
| Límites explícitos | Tamaños, iteraciones y tiempo de cómputo acotados por configuración; excederlos devuelve `COMPUTATION_LIMIT`. |
| Dinero como `Decimal` | Los montos se serializan como cadenas (`Money`/`MoneyInput`) — nunca floats binarios en el contrato. |
| Errores estructurados | Todo fallo devuelve `{code, message, retryable, request_id}`; incluso las violaciones de esquema del SDK se reescriben a `INVALID_INPUT`. |

## Herramientas

Las 12 herramientas son `readOnlyHint` e `idempotentHint`; `openWorldHint=false` (sin fuentes externas). Detalle de parámetros y respuestas en [docs/tools.md](docs/tools.md).

| Herramienta | Descripción | Entradas clave |
|---|---|---|
| `portfolio_validate_profile` | Valida un perfil de riesgo declarado. | `profile` |
| `portfolio_analyze_holdings` | Métricas de la cartera actual y edad de precios. | `portfolio`, `max_price_age_seconds?` |
| `portfolio_calculate_position_size` | Tamaño de posición por riesgo; incluye `estimated_loss_including_costs`. | `capital`, `risk_budget_pct`, `entry_price`, `stop_price`, `fx_to_base`, `fees?` |
| `portfolio_calculate_risk` | VaR/CVaR, volatilidad, Sharpe/Sortino, beta. | `weights`, `return_series`, `confidence_level?`, `benchmark_series?` |
| `portfolio_calculate_correlation` | Matriz de correlaciones. | `return_series`, `method?`, `min_observations?` |
| `portfolio_optimize_allocation` | Markowitz con Ledoit-Wolf propio (sin sklearn). | `return_series`, `constraints`, `objective`, `covariance_method?` |
| `portfolio_calculate_rebalancing` | Órdenes para alcanzar pesos objetivo. | `portfolio`, `target_weights`, `fee_model?`, `lot_sizes?` |
| `portfolio_simulate_investment` | Proyección determinista por escenarios (anualidad cerrada). | `initial_capital`, `monthly_contribution`, `horizon_months`, `scenarios` |
| `portfolio_stress_test` | Escenarios de estrés declarativos. | `portfolio`, `scenarios` |
| `portfolio_monte_carlo` | Bootstrap / block bootstrap reproducible por `seed`. | `initial_capital`, `weights`, `return_series`, `horizon_months`, `simulations`, `seed` |
| `portfolio_backtest_strategy` | Backtest declarativo con splits, dividendos y modelo de ejecución. | `strategy`, `prices`, `initial_capital`, `execution_model?` |
| `portfolio_calculate_intrinsic_value` | DCF con convención opcional de mitad de año. | `cash_flow_forecasts`, `discount_rate`, `terminal_growth`, `net_debt`, `diluted_shares` |

## Arquitectura

```mermaid
flowchart LR
    Client -->|JSON-RPC /mcp o stdio| Server[MCPServer]
    Server --> Auth[JWT verifier<br/>OAuth 2.0 RS256/ES256]
    Server --> Wrap[tool wrapper<br/>rate limit · semáforo · métricas]
    Wrap --> Svc[PortfolioService]
    Svc --> Engines[motores puros<br/>risk · optimizer · sizing<br/>monte_carlo · backtesting<br/>valuation · stress · ...]
    Wrap -->|compute_mode=process| Pool[pool de procesos<br/>anyio.to_process]
    Pool --> Engines
```

Las herramientas validan entrada con pydantic estricto, pasan por un único
wrapper (rate limit + semáforo + métricas + mapeo de errores) y delegan en
motores puros y testables. Con `PORTFOLIO_COMPUTE_MODE=process` el cálculo
pesado corre en un pool de procesos con `fail_after`; `thread` existe para
tests. `StructuredErrorMCPServer` reescribe las violaciones de esquema del
SDK al payload `INVALID_INPUT` del contrato.

## Contrato de respuesta

Cada respuesta exitosa es un sobre con `schema_version`, `status`, `data`,
`sources`, `warnings`, `pagination` (cuando aplica), `retrieved_at` y
`request_id`. Los errores devuelven `is_error` con `structured_content`
`{code, message, retryable, request_id, details}`.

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
<summary>Códigos de error</summary>

`INVALID_INPUT` · `NOT_FOUND` · `AMBIGUOUS_INSTRUMENT` · `DATA_NOT_ENTITLED` ·
`RATE_LIMITED` · `UPSTREAM_UNAVAILABLE` · `STALE_DATA` · `INSUFFICIENT_DATA` ·
`COMPUTATION_LIMIT` · `INFEASIBLE_CONSTRAINTS` · `UNAUTHORIZED` ·
`INTERNAL_ERROR` (excepciones inesperadas; añadido al listado del spec, ver
[docs/decisions.md](docs/decisions.md)).

</details>

## Inicio rápido

```bash
uv sync
uv run portfolio-intelligence-mcp          # stdio
# o: uv run python -m portfolio_intelligence
```

```bash
MCP_TRANSPORT=http uv run portfolio-intelligence-mcp
# MCP en http://127.0.0.1:8000/mcp · salud en /health/live y /health/ready
```

```bash
docker build -t portfolio-intelligence-mcp .
docker run --rm -p 8000:8000 portfolio-intelligence-mcp
# o: docker compose up --build   (la imagen ya define MCP_TRANSPORT=http, MCP_HOST=0.0.0.0)
```

```bash
npx @modelcontextprotocol/inspector uv run portfolio-intelligence-mcp
```

## Configuración

Copia `.env.example` a `.env`. Esenciales:

| Variable | Defecto | Descripción |
|---|---|---|
| `MCP_TRANSPORT` | `stdio` | `stdio` local · `http` para Docker/producción |
| `PORTFOLIO_COMPUTE_MODE` | `process` | Pool de procesos real · `thread` para tests |
| `PORTFOLIO_PERSISTENCE_ENABLED` | `false` | Solo admite `false` (stateless por diseño) |
| `MCP_AUTH_ENABLED` | `false` | Obligatorio en producción con HTTP |
| `MCP_ALLOWED_HOSTS` | — | Obligatorio en producción con HTTP (ej. `mcp.example.com`) |

<details>
<summary>Tabla completa de variables</summary>

| Variable | Defecto | Descripción |
|---|---|---|
| `APP_ENV` | `development` | `development` \| `test` \| `production` |
| `MCP_TRANSPORT` | `stdio` | Transporte MCP |
| `MCP_HOST` | `127.0.0.1` | Bind HTTP |
| `MCP_PORT` | `8000` | Puerto HTTP |
| `MCP_ALLOWED_HOSTS` | — | Hosts permitidos (protección DNS rebinding) |
| `MCP_ALLOWED_ORIGINS` | — | Orígenes permitidos |
| `MCP_MAX_REQUEST_BYTES` | `4194304` | Tamaño máximo de petición |
| `MCP_AUTH_ENABLED` | `false` | Verificación JWT activada |
| `OAUTH_ISSUER_URL` | — | Emisor esperado del token |
| `OAUTH_JWKS_URL` | — | Endpoint JWKS |
| `OAUTH_AUDIENCE` | — | Audiencia esperada |
| `MCP_RESOURCE_URL` | — | URL del resource server |
| `RATE_LIMIT_PER_MINUTE` | `60` | Límite por identidad |
| `MAX_CONCURRENT_TOOL_CALLS` | `8` | Semáforo global de herramientas |
| `METRICS_ENABLED` | `false` | Expone `/metrics` |
| `LOG_LEVEL` | `INFO` | Nivel de logs JSON |
| `PORTFOLIO_MAX_ASSETS` | `50` | Máx. activos por cartera |
| `PORTFOLIO_MAX_OBSERVATIONS_PER_ASSET` | `5000` | Observaciones por serie |
| `PORTFOLIO_MAX_TOTAL_OBSERVATIONS` | `100000` | Observaciones totales |
| `PORTFOLIO_MAX_SIMULATIONS` | `10000` | Trayectorias Monte Carlo |
| `PORTFOLIO_MAX_SIMULATION_STEPS` | `10000000` | Pasos totales de simulación |
| `PORTFOLIO_COMPUTE_TIMEOUT_SECONDS` | `20` | `fail_after` del cómputo → `COMPUTATION_LIMIT` |
| `PORTFOLIO_MAX_WORKERS` | `2` | Procesos del pool |
| `PORTFOLIO_TRADING_DAYS_PER_YEAR` | `252` | Factor de anualización |
| `PORTFOLIO_PERSISTENCE_ENABLED` | `false` | Solo `false` |
| `PORTFOLIO_COMPUTE_MODE` | `process` | `process` \| `thread` |

</details>

## Seguridad y operación

- **OAuth 2.0 resource server**: verificación JWT RS256/ES256 vía JWKS
  (`OAUTH_ISSUER_URL`, `OAUTH_JWKS_URL`, `OAUTH_AUDIENCE`); scope requerido
  `portfolio:analyze`. Producción + HTTP exige `MCP_AUTH_ENABLED=true`.
- **Transport security**: `MCP_ALLOWED_HOSTS`/`MCP_ALLOWED_ORIGINS` para
  protección DNS-rebinding; vacío en producción → el servidor no arranca.
- **Rate limiting**: `RATE_LIMIT_PER_MINUTE` por identidad +
  `MAX_CONCURRENT_TOOL_CALLS` global → `RATE_LIMITED`.
- **Errores sin fuga**: los detalles de validación nunca devuelven valores
  del usuario (solo nombres de campo).
- **Salud**: `GET /health/live`, `GET /health/ready`; `/metrics` opcional.
- **Logs** JSON con `request_id` por llamada.

## Calidad

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright          # strict, 0 errores
uv run pytest           # unit + integración + contract
uv run pip-audit
```

CI (`.github/workflows/ci.yml`): ruff, format, pyright, pytest y
`docker build` en cada push/PR.

## Alcance y limitaciones

- El efectivo no remunera; se fija en `min_cash_weight` en el optimizador.
- Sin `scikit-learn`: Ledoit-Wolf propio (verificado contra sklearn en tests).
- `dataset_id` (P1) y Monte Carlo paramétrico no implementados.
- Turnover = un sentido `Σ|Δw|/2`; pasos MC = `months × round(ppy/12)`;
  convenciones completas en [docs/decisions.md](docs/decisions.md).
- **ChatGPT**: el soporte MCP completo requiere planes Business/Enterprise
  (Pro permite conectores de lectura según la documentación de OpenAI);
  registrar el endpoint HTTPS con OAuth tras un proxy que termine TLS.
- Las salidas son resultados matemáticos condicionados a los parámetros
  indicados; **no constituyen asesoramiento de inversión** ni evaluación de
  idoneidad.

## Documentación

- [docs/tools.md](docs/tools.md) — referencia de las 12 herramientas
- [docs/data-providers.md](docs/data-providers.md) — fuentes y notas (no aplica outbound)
- [docs/decisions.md](docs/decisions.md) — desviaciones y convenciones

---

## Financial Intelligence MCP

| Repositorio | Rol |
|---|---|
| **portfolio-intelligence-mcp** (este) | Análisis cuantitativo de carteras |
| [market-intelligence-mcp](https://github.com/mier48/market-intelligence-mcp) | Datos de mercado con procedencia |
| [financial-news-mcp](https://github.com/mier48/financial-news-mcp) | Noticias, filings y macro |
