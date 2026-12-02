# Decisiones y desviaciones de la especificación

## Desviaciones del spec / stack

1. **SDK `mcp` 2.x: `MCPServer` en lugar de `FastMCP`.** El spec menciona
   FastMCP; en `mcp` 2.3.0 se renombró a `mcp.server.mcpserver.MCPServer`.
   Se usa `MCPServer` con `@server.tool(..., structured_output=True)`,
   `custom_route` para la salud y `streamable_http_app` para HTTP.
2. **Violaciones de inputSchema se reescriben a nuestra carga `INVALID_INPUT`.**
   El SDK convierte los `ToolError` de validación de argumentos en
   `isError` genérico dentro de `MCPServer._handle_call_tool` — demasiado
   tarde para un `ServerMiddleware`, que solo vería el resultado ya
   aplanado. Se intercepta en `StructuredErrorMCPServer.call_tool`
   (`infrastructure/middleware.py`), punto donde `ToolError.__cause__`
   aún contiene el `ValidationError` (documentado en el docstring del SDK),
   y se emite `{code: INVALID_INPUT, details: {fields}}` con **solo nombres
   de campo** — los valores rechazados nunca se devuelven. El resto de
   errores `AppError`/`ValidationError` de dominio los emite
   `tool_wrapper` con la misma forma.
3. **Código `INTERNAL_ERROR` añadido** a la lista de códigos del spec:
   excepciones inesperadas en `tool_wrapper` → `INTERNAL_ERROR`
   (`retryable=false`, mensaje genérico), ya no se informan como
   `COMPUTATION_LIMIT`.
4. **`scikit-learn` no es dependencia.** El spec lo marca opcional para
   shrinkage; se implementa Ledoit-Wolf en numpy (`optimizer.ledoit_wolf_covariance`)
   y se verifica contra una salida de referencia de `sklearn.covariance.ledoit_wolf`
   fijada en el test (`test_ledoit_wolf_matches_sklearn_reference`).
5. **`httpx` y `respx` no son dependencias de ejecución**: el servidor no hace
   llamadas salientes (stateless, sin proveedores). `httpx` solo se usa en dev
   para probar las rutas de salud con `ASGITransport`. `respx` no se añade
   porque no hay proveedores que simular.

## Decisiones de modelado (registradas en `methodology` de cada salida)

1. **Retornos logarítmicos**: se convierten a simples con `exp(r)−1` y warning
   `LOG_RETURNS_CONVERTED`, en lugar de rechazar la mezcla.
2. **Efectivo con retorno 0** en `calculate_risk`/`monte_carlo` (`cash_weight`
   explícito); el spec permitía 0 o rf.
3. **Cartera rebalanceada cada periodo** como modelo por defecto para riesgo,
   optimización y Monte Carlo; documentado frente a buy-and-hold.
4. **VaR = cuantil empírico de pérdidas con interpolación lineal** (numpy
   `method="linear"`); ES = media de pérdidas ≥ VaR; horizonte = 1 periodo.
5. **Efectivo en optimización fijado a `min_cash_weight`** (resto invertido):
   `sum(w) = 1 − min_cash_weight`. Sin esta decisión el óptimo trivial sería
   todo en efectivo.
6. **`max_turnover` interpretado como turnover unidireccional**
    (`Σ|w−w0|/2 ≤ T`); se verifica con variables auxiliares en el LP.
7. **Horizonte Monte Carlo en meses → pasos** con `periodos_por_mes`
    (diario 21, semanal 4, mensual 1), aceptando cualquier frecuencia de
    entrada en lugar de exigir series mensuales.
8. **Aportaciones mensuales en Monte Carlo** se reparten uniformemente por
    paso (`monthly_contribution / periodos_por_mes`).
9. **`portfolio_calculate_rebalancing` solo opera sobre instrumentos ya
    presentes** en la cartera (targets desconocidos → `INVALID_INPUT`); el
    spec no define alta de nuevos instrumentos con precio.
10. **Valor terminal con mid-year** se descuenta a `n − 0.5` (también los
    flujos a `t − 0.5`).
11. **`next_open` sin barra/`open` en la fecha de ejecución cae al cierre
    disponible** (no se fabrican precios de apertura).
12. **Forward fill de precios (no de retornos)** en el backtest para valorar
    posiciones en fechas sin barra del activo; documentado en `methodology`.
13. **`test_simulate_investment`/sizing**: comisiones `pct` aplicadas a ambas
    patas (entrada+salida) y `fixed` ×2 en el presupuesto de riesgo.
14. **Errores de entrada a nivel de campo (inputSchema)**: ver el punto 2 de la sección anterior.
15. **`portfolio_calculate_position_size`**: `slippage_per_unit` en divisa del
    activo sumada a la distancia entrada–stop antes de `fx_to_base`.
16. **`PORTFOLIO_PERSISTENCE_ENABLED=true` se rechaza al arranque** (stateless);
    documentado en README y `.env.example`.

## No implementado del spec (con motivo)

- **`dataset_id` (P1)** para referencias de datasets voluminosos: fase P1,
  requiere persistencia ligada a identidad con TTL; fuera del MVP stateless.
- **Modelo paramétrico alternativo en Monte Carlo**: se ofrece bootstrap y
  block bootstrap; el spec los admite como suficientes.
- **Proveedores/adaptadores propios**: no aplica (sin llamadas salientes).
- **Fiscalidad española**: fuera de alcance sin módulo validado (spec 4.4).
