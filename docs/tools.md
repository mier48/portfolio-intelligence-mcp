# Herramientas de `portfolio-intelligence-mcp`

Convenciones comunes (spec 1.3 y 4.3):

- Dinero, precios y cantidades: `Decimal` serializado como cadena JSON
  (`"1000.00"`); se aceptan cadenas o números en la entrada.
- Ratios y rentabilidades en unidades decimales (`0.05` = 5 %).
- Nunca se emiten NaN ni infinito; en su lugar `null` + motivo.
- Sobre `ReturnSeries`: todas las series de una petición deben compartir
  frecuencia y moneda (la moneda base; el MVP no convierte FX). Las fechas se
  alinean por **intersección** (sin forward fill), se rechazan duplicados, valores
  no finitos y retornos ≤ −100 %. Los retornos logarítmicos se convierten a
  simples mediante `exp(r) − 1` con advertencia `LOG_RETURNS_CONVERTED`.
- Periodos por año: `daily` = `PORTFOLIO_TRADING_DAYS_PER_YEAR` (252),
  `weekly` = 52, `monthly` = 12.
- Cada `data` incluye `methodology {version, parameters, assumptions}` y, donde
  procede, la semilla. Errores con carga `{code, message, retryable,
  request_id, details}`. Códigos: `INVALID_INPUT` (incl. errores de
  inputSchema, reescritos con solo nombres de campo en `details.fields`),
  `UNAUTHORIZED`/`FORBIDDEN`, `NOT_FOUND`, `INFEASIBLE_CONSTRAINTS`,
  `RATE_LIMITED`, `COMPUTATION_LIMIT` y `INTERNAL_ERROR` (fallo inesperado,
  no reintentable, mensaje genérico sin datos internos).
- Límites globales: 50 activos, 5.000 obs/serie, 100.000 obs totales,
  10.000 simulaciones, presupuesto de 10M de pasos simulados; excederlos →
  `COMPUTATION_LIMIT`.

## portfolio_validate_profile — `profile`

Devuelve `missing_fields`, `inconsistencies` (p. ej. liquidez > capital,
horizonte corto para objetivo de crecimiento, tolerancia alta con capacidad
baja — la capacidad gobierna) y `applicable_constraints`
(`suggested_max_drawdown_cap = min(tolerancia declarada, tope por capacidad)`,
`suggested_min_cash_weight` desde necesidades de liquidez). No es una
evaluación de idoneidad MiFID (disclaimer incluido).

## portfolio_analyze_holdings — `portfolio`, `max_price_age_seconds?`

Valor por posición = `quantity × current_price × fx_to_base` en `Decimal`
exacto; pesos que reconcilian a 1 con el efectivo; exposición por
`asset_class`, `sector` y divisa; liquidez = peso del efectivo.
`max_price_age_seconds` marca posiciones con precio antiguo respecto a
`portfolio.as_of` (o ahora) → `status=partial` + warning `STALE_PRICES`.

## portfolio_calculate_position_size — `capital`, `risk_budget_pct`, `entry_price`, `stop_price`, `fx_to_base`, `fees?`, `lot_size?=1`, `max_position_weight?`, `slippage_per_unit?`

Solo largo. Riesgo por unidad = `(entry−stop)×fx` (+ `slippage_per_unit` por
unidad si se indica). Las comisiones `{fixed, pct}` computan en el presupuesto
de riesgo (ida y vuelta) y en el efectivo. Mayor número de lotes completo que
cumple riesgo, capital y peso máximo; cero con `zero_reason` si < 1 lote.
Salida: `quantity`, `lots`, `notional_base`, `estimated_loss_at_stop`,
`risk_budget_base`, `estimated_total_fees`, `position_weight`,
`binding_constraint`. Warnings: `STOP_NOT_GUARANTEED`, `FEES_NOT_INCLUDED`.
Rechaza `stop ≥ entry`, `fx ≤ 0` y rangos inválidos (`INVALID_INPUT`).

## portfolio_calculate_risk — `weights`, `return_series`, `confidence_level?=0.95` (0.9–0.995), `risk_free_rate?`, `benchmark_series?`, `cash_weight?=0`

Retornos de cartera con pesos **rebalanceados cada periodo** (documentado
frente a buy-and-hold). Volatilidad anualizada (std muestral × √ppy),
rentabilidad anualizada geométrica, Sharpe (`null` + motivo sin rf),
Sortino, drawdown máximo con fechas pico/valle, VaR y ES históricos sobre
pérdidas de un periodo (cuantil con interpolación lineal; ES = media de
pérdidas ≥ VaR; aviso `SMALL_TAIL_SAMPLE` con <10 obs de cola). `benchmark_series`
opcional → beta y tracking error sobre muestra común. Los pesos deben sumar 1
(±1e-6) incluyendo `cash_weight` (efectivo con retorno 0). No negativos en MVP.

## portfolio_calculate_correlation — `return_series`, `method?=pearson|spearman`, `min_observations?=30`

Matriz de correlación sobre muestras comunes por parejas; `observations` por
pareja; series constantes → `null` + `CONSTANT_SERIES`; parejas con menos de
`min_observations` → `null` + `INSUFFICIENT_DATA`.

## portfolio_optimize_allocation — `return_series`, `constraints`, `objective`, `expected_returns?`, `risk_free_rate?`, `current_weights?`, `covariance_method?=ledoit_wolf`, `asset_class_map?`

Objetivos: `minimum_variance`, `maximum_sharpe` (requiere `expected_returns`
explícito, si no → `INVALID_INPUT`; las medias históricas no se usan como
estimación), `risk_parity`, `equal_weight`. Covarianza `sample` o `ledoit_wolf`
(implementación propia, validada contra sklearn); se exige PSD (autovalores ≥
−1e-10). Restricciones: long-only, sin apalancamiento, suma incl. efectivo = 1,
min/max por defecto y por activo, límites de grupo (`asset_class_map`),
`min_cash_weight`, `max_turnover` (vs `current_weights`, one-way). Factibilidad
previa con `scipy.optimize.linprog`; tras SLSQP se reverifican restricciones —
nunca se devuelven pesos arbitrarios (`INFEASIBLE_CONSTRAINTS` /
`COMPUTATION_LIMIT` con mensaje del solver). Salida: pesos, vol/ret/Sharpe
in-sample, contribuciones de riesgo, HHI, N efectivo, estado del solver,
`shrinkage`, warning `IN_SAMPLE_ONLY`.

## portfolio_calculate_rebalancing — `portfolio`, `target_weights`, `fee_model?`, `min_trade_value?`, `lot_sizes?`

Operaciones teóricas: ventas primero (financian compras), compras redondeadas a
lotes sin sobregirar el efectivo, comisiones `{fixed, pct}`, `min_trade_value`.
Devuelve operaciones con pesos antes/después, efectivo residual y costes.
`TAXES_NOT_INCLUDED`. Pesos objetivo solo pueden referenciar instrumentos ya
presentes en la cartera (`INVALID_INPUT` en caso contrario).

## portfolio_simulate_investment — `initial_capital`, `monthly_contribution`, `horizon_months` (≤1200), `scenarios[{name, annual_return}]`, `fee_annual_pct?`, `inflation_rate?`, `include_monthly?`

Aportaciones a fin de mes; tipo mensual `(1+r)^(1/12)−1`; comisiones anuales
convertidas igual; valores reales deflactando con inflación. Desglose
aportaciones/rentabilidad y trayectoria anual (mensual opcional, tope 600
puntos). Aritmética determinista, no previsión.

## portfolio_stress_test — `portfolio`, `scenarios[]`

Método: shock lineal instantáneo sobre valores actuales; shocks por
`instrument_id`, `asset_class`, divisa (sobre `fx_to_base`) y efectivo.
`rate_shock` mueve precios en `−duration×Δy` solo en posiciones con `duration`;
las demás lo omiten con motivo (`RATE_SHOCK_SKIPPED`).

## portfolio_monte_carlo — `initial_capital`, `weights`, `return_series`, `horizon_months`, `simulations`, `seed`, `method?=bootstrap|block_bootstrap`, `block_size?=20`, `monthly_contribution?`, `cash_weight?`

Remuestreo bootstrap de vectores multiactivo completos (conserva dependencia
contemporánea) o por bloques. Pesos rebalanceados cada periodo. Horizonte en
meses → pasos = meses × (ppy/12 redondeado: diario 21, semanal 4, mensual 1 —
convención documentada). Generador `numpy PCG64(seed)`: misma semilla →
resultados idénticos. Percentiles 5–95 del valor final y de checkpoints
anuales, probabilidad condicionada de terminar por debajo del capital inicial
y distribución del max drawdown. Warning `STATIONARITY_ASSUMED`.

## portfolio_backtest_strategy — `strategy`, `prices`, `initial_capital`, `fee_model?`, `slippage_bps?`, `execution_model?=next_open|next_close`, `benchmark?`, `evaluation_start?`, `risk_free_rate?`, `max_trades?=500`, `max_equity_points?=366`

Estrategias declarativas: `buy_and_hold`, `periodic_rebalance`
(`monthly|quarterly|annually` + `target_weights`), `sma_crossover`
(un activo, `fast_window`/`slow_window`, largo/flat). Barras
`{date, open?, close, dividend?, split_ratio?}`; en series `raw` un split
reescala la posición y el dividendo se abona en efectivo en la fecha ex.
Señales con datos hasta el cierre de `t`; ejecución en `t+1` (`next_open`
requiere `open`, si no cae al cierre). Costes `{fixed, pct}` y slippage.
Benchmark opcional (buy & hold escalado); `evaluation_start` separa métricas
in/out-of-sample. Curva de equity muestreada a `max_equity_points` (aviso
`EQUITY_SAMPLED`); trades truncados con `trades_has_more`. Métricas: CAGR,
vol, Sharpe (sin rf salvo aporte), maxDD, turnover, costes totales. Warnings:
`SURVIVORSHIP_BIAS_POSSIBLE`, `NO_POINT_IN_TIME_GUARANTEE`,
`LIQUIDITY_NOT_MODELLED`.

## portfolio_calculate_intrinsic_value — `cash_flow_forecasts[{period, fcff}]`, `discount_rate`, `terminal_growth`, `net_debt`, `diluted_shares`, `currency`, `valuation_date`, `cash_flow_type?=fcff`, `mid_year_convention?=false`

DCF de FCFF con valor terminal de Gordon (`discount_rate > terminal_growth`,
si no `INVALID_INPUT`); `net_debt` negativo = caja neta. Salida: EV,
equity value, valor por acción, PV explícito/terminal y matriz de
sensibilidad WACC ±0.5/1.0pp × g ±0.5pp (celdas inválidas → `null` + motivo).
`cash_flow_type="fcfe"` se rechaza (`INVALID_INPUT`) para no mezclar flujos
de equity con WACC.
