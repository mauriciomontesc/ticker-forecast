# ticker-forecast — Análisis técnico y ML para forex/equities

CLI tool que combina indicadores técnicos clásicos con regresión logística para generar señales de trading direccional.

## Arquitectura

```
api.rs        → Fetch OHLCV desde Yahoo Finance
db.rs         → Caché SQLite + persistencia del modelo ML y de las señales
indicators.rs → Cálculo de indicadores técnicos (MACD, RSI, ADX, ATR, OBV, etc.)
forecast.rs   → Sistema de votación ponderada + decisión final
ml.rs         → Regresión logística con SGD + z-score normalization
signal.rs     → Señales accionables (lado + zona de entrada) y resolución
display.rs    → Output por consola via tracing
traits.rs     → Abstracción PriceRepository
```

## Features del modelo ML (13 dimensiones)

Cada sample de entrenamiento es un vector de 13 features extraídas de una ventana de precios histórica. La variable objetivo es `1` si el precio de cierre del día siguiente sube, `0` si baja.

| # | Feature | Descripción | Fuente |
|---|---------|-------------|--------|
| 0 | `macd_line` | EMA12 - EMA26 | MACD |
| 1 | `signal_line` | EMA9 de la línea MACD | MACD |
| 2 | `histogram` | macd_line - signal_line | MACD |
| 3 | `rsi` | Relative Strength Index (14) | RSI |
| 4 | `adx` | Average Directional Index (14) | ADX |
| 5 | `atr_norm` | ATR(14) / close_price | ATR |
| 6 | `log_return_1` | ln(close[i] / close[i-1]) | Retornos |
| 7 | `log_return_5` | ln(close[i] / close[i-5]) | Retornos |
| 8 | `log_return_21` | ln(close[i] / close[i-21]) | Retornos |
| 9 | `volatility_21` | Desv. estándar de retornos a 21d | Volatilidad |
| 10 | `obv` | On-Balance Volume acumulado | Volumen |
| 11 | `bollinger_b` | Bollinger %B (20, 2σ) | Bollinger |
| 12 | `stochastic_k` | Stochastic %K (14) | Stochastic |

### Pre-procesamiento y validación

- **Z-score normalization**: cada feature se normaliza con media y desviación calculadas **solo sobre el split de entrenamiento** (80% más antiguo), evitando leakage del test set
- **Walk-forward**: 3 folds expansivos dentro del 80% más antiguo; el modelo final se entrena con ese 80% y las métricas se calculan solo con los folds out-of-sample
- **Cost-aware**: se descuenta un coste round-trip de 1 bp; `accuracy` mide acierto direccional y `net_edge` acierto con movimiento suficiente para cubrir el coste
- **Mínimo de samples**: 10 para entrenar; para votar hacen falta ≥30 muestras out-of-sample y `net_edge ≥ 0.52`

## Modelo: Regresión Logística

```
P(y=1 | x) = sigmoid(w·x + b)

sigmoid(z) = 1 / (1 + e^(-z))
```

### Entrenamiento

- **Algoritmo**: SGD (Stochastic Gradient Descent) con mini-batch de 1
- **Epochs**: 2000
- **Learning rate**: `α = 0.1 / (1 + 0.001 * epoch)` (decaimiento inverso)
- **Regularización**: L2 con `λ = 0.01`
- **Inicialización**: todos los pesos en 0
- **Loss**: Binary Cross-Entropy (log loss)
- **Shuffle**: pseudo-aleatorio determinista por epoch (no shuffle real, para reproducibilidad)

### Persistencia

El modelo entrenado se guarda en SQLite (`ml_model`) como JSON serializado con clave `(symbol, range, interval, data_count, feature_version)`. Así un modelo diario nunca se reutiliza para datos intradía con la misma cantidad de velas.

`feature_version = 2` (13 features, validación walk-forward y métrica `net_edge`). Las filas antiguas se conservan con versión 1 y nunca se cargan: se entrena un modelo nuevo la siguiente vez que se usa ese símbolo.

## Caché de datos OHLCV

Los datos descargados se guardan en SQLite (`trade_cache.db`) con clave compuesta:

```
(symbol, range, interval)
```

- **TTL**: 3 días, basado en `fetched_at` (momento de la descarga), no en la fecha del último candle
- **Limpieza**: al abrir la DB se eliminan las series vencidas y el historial de consultas con más de 90 días
- **Escritura**: `UPSERT` por vela; una respuesta parcial de Yahoo ya no borra el histórico bueno, y las velas sin `close/high/low` se descartan
- **Aislamiento**: datos daily (`1d`) e intraday (`1h`) no se mezclan aunque sea el mismo símbolo
- **`--refresh`**: fuerza descarga y actualiza las velas recibidas para esa clave

## Sistema de decisión (forecast)

El forecast combina dos fuentes:

### 1. Indicadores técnicos (votación ponderada)

| Señal | Peso | Dirección |
|-------|------|-----------|
| MACD histogram | `\|histogram\| / (1 + \|histogram\|)` | `macd > signal` → bullish |
| RSI | `\|rsi - 50\| / 50` | `rsi > 50` → bullish |
| Bollinger %B | `\|%B - 0.5\| × 0.4` | `%B < 0.5` → bullish |
| Stochastic %K | `\|K - 50\| / 50 × 0.3` | `K < 50` → bullish |
| Soporte cercano | `+0.4` si dist < 2%, `+0.2` si dist < 5% | precio cerca de soporte → bullish |
| Resistencia cercana | `+0.4` si dist < 2%, `+0.2` si dist < 5% | precio cerca de resistencia → bearish |

ADX no vota, solo modula la confianza del mensaje:
- ADX > 25 → tendencia presente (señales más confiables)
- ADX < 25 → mercado lateral (señales débiles)

Bollinger bandwidth y niveles S/R se muestran en el output pero solo %B y proximidad S/R participan en la votación.

### 2. ML (voto ponderado por ventaja neta)

| `net_edge` (out-of-sample, tras coste) | Peso del voto |
|----------------------------------------|--------------|
| > 0.60 | ±3.0 |
| 0.55 – 0.60 | ±2.0 |
| 0.52 – 0.55 | ±1.0 |
| < 0.52 o < 30 muestras | ignorado |

### Decisión final

```
bullish > bearish → Bullish
bearish > bullish → Bearish
else → Neutral
```

## Sesgo conocido

El modelo predice dirección 1-periodo adelante con features del periodo actual. Esto no es forward-looking estricto — se asume que todas las features están disponibles al cierre del día t para predecir el movimiento t+1. No hay leak porque no se usan datos de t+1 en las features. Sin embargo, en backtesting real se debe considerar el spread, slippage y comisiones.

## Uso

```
ticker-forecast [SYMBOL] [--refresh] [--intraday] [--range RANGE] [--interval INTERVAL]

Ejemplos:
  ticker-forecast                  # EURUSD=X, desde caché
  ticker-forecast AAPL --refresh   # Fuerza descarga de AAPL
  ticker-forecast --intraday       # EURUSD=X en timeframe 1h
```

## Pronóstico a largo plazo

El CLI genera **dos pronósticos** en cada ejecución:

1. **Corto plazo** (próxima vela): voto ponderado de indicadores técnicos + regresión logística (ML).
2. **Largo plazo** (~1 mes): regresión lineal sobre el **logaritmo** de los closes recientes. El retorno proyectado es `exp(slope × horizonte) − 1`, donde `slope` es el retorno logarítmico medio por vela; se muestra como % y como precio proyectado.

- **Horizonte**: 21 sesiones de trading (~1 mes). Para datos intradía se deriva del ritmo real de las velas (p. ej. forex 24h ≈ 504 velas de 1h; equities 6.5h ≈ 134), con una tabla por intervalo como fallback.
- **Ventana**: la tendencia se ajusta solo sobre las últimas `3 × horizonte` velas (≈3 meses), no sobre todo el histórico, para no diluir cambios de régimen recientes.
- **Dirección**: alcista si el retorno proyectado supera ±0.5%; bajista si cae por debajo; en caso contrario `Neutral`.
- **Datos mínimos**: `max(35, 3 × horizonte)` velas; si no alcanzan, el pronóstico de largo plazo se omite con un warning.
- **Independiente** del voto del ML de corto plazo; ambos comparten el mismo snapshot de indicadores (se calculan una sola vez).

## Señales de trading

Cada ejecución emite hasta dos señales accionables (corto y largo plazo):

- **Lado**: `Compra (BUY)` si el pronóstico es alcista, `Venta (SELL)` si es bajista; sin señal si es `Neutral`.
- **Zona de entrada**: banda de `0.5 × ATR(14)` alrededor del precio de referencia. Compra: `[precio − 0.5·ATR, precio]`; Venta: `[precio, precio + 0.5·ATR]`.
- **Referencia estable**: se usa la última vela **cerrada** (se descarta la vela en curso si su timestamp no está alineado con la cadencia), de modo que sucesivas descargas no cambian el `reference_ts`.
- **Persistencia**: se guardan en SQLite (`trade_signals`) con `range_val`, `reference_ts`, `horizon_bars`, zona de entrada, `strategy_version` y `outcome` (`pending`/`win`/`loss`/`missed`/`expired`). Se deduplican por `(symbol, range, interval, horizon, reference_ts, side, strategy_version = v2)`.
- **Resolución automática**: en cada ejecución se evalúan **todas** las señales pendientes (no solo las del símbolo actual) contra su serie cacheada:
  - se localiza la primera vela en o después del `reference_ts` (Yahoo reescribe el timestamp de la vela en curso);
  - si el precio no toca la zona antes del vencimiento → `missed`;
  - si la toca, se asume entrada en el punto medio de la zona y se compara el cierre a `horizon_bars` velas → `win`/`loss`;
  - si quedó fuera de la ventana de caché o venció sin velas suficientes → `expired`.
- **Aprendizaje**: el historial (win rate, cobertura de entrada, abiertas y vencidas) se recalcula y se muestra junto a cada nueva señal; con ≥10 señales resueltas y win rate < 45% se advierte baja fiabilidad.

## Tests

```
cargo test
```

78 tests unitarios cubren: MACD, RSI, ADX, ATR, retornos, volatilidad, OBV, Bollinger, Stochastic, series de indicadores, forecast ponderado, forecast de largo plazo (log-retornos, ventana reciente, horizonte por intervalo/cadencia), señales de trading (lado, zona de entrada, resolución win/loss/missed/expired, vela parcial, referencia desplazada), persistencia, migraciones, limpieza de caché y estadísticas en SQLite, validación walk-forward con coste, normalización ML y edge cases con datos insuficientes.
