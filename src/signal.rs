use crate::indicators;
use crate::models::{Direction, Forecast, PriceData, SignalSide, StoredSignal, TradeSignal};

const ATR_PERIOD: usize = 14;
/// Half-width of the entry zone as a fraction of ATR.
const ENTRY_ATR_FACTOR: f64 = 0.5;
/// Fallback half-width (0.1% of price) when ATR is unavailable.
const FALLBACK_BAND_PCT: f64 = 0.001;
/// Bars allowed past the horizon before an unresolvable signal is expired.
const EXPIRY_GRACE_BARS: i64 = 3;

/// Median spacing of the most recent candles, used to detect partial bars and
/// to decide when a pending signal is too old to evaluate.
fn cadence_seconds(timestamps: &[i64]) -> Option<i64> {
    let recent: Vec<i64> = timestamps.iter().rev().take(51).copied().collect();
    let mut deltas: Vec<i64> = recent
        .windows(2)
        .filter_map(|pair| {
            let delta = pair[0] - pair[1];
            (delta > 0).then_some(delta)
        })
        .collect();
    if deltas.is_empty() {
        return None;
    }
    deltas.sort_unstable();
    Some(deltas[deltas.len() / 2])
}

/// Index of the last completed candle. Yahoo returns the in-progress candle
/// with a timestamp at fetch time instead of a bucket boundary, so an
/// unaligned last timestamp is discarded.
fn last_closed_index(data: &PriceData) -> usize {
    let last = data.timestamps.len() - 1;
    match cadence_seconds(&data.timestamps) {
        Some(step) if step > 0 && data.timestamps[last].rem_euclid(step) != 0 => {
            last.saturating_sub(1)
        }
        _ => last,
    }
}

/// Builds an actionable signal from a forecast: direction maps to buy/sell and
/// the entry zone is an ATR-based band around the last closed candle.
pub fn build(
    symbol: &str,
    range: &str,
    interval: &str,
    data: &PriceData,
    forecast: &Forecast,
    horizon_bars: usize,
) -> Option<TradeSignal> {
    let side = match forecast.direction {
        Direction::Bullish => SignalSide::Buy,
        Direction::Bearish => SignalSide::Sell,
        Direction::Neutral => return None,
    };

    if data.timestamps.is_empty() || data.closes.len() != data.timestamps.len() || horizon_bars == 0
    {
        return None;
    }
    let reference_idx = last_closed_index(data);
    let reference_ts = data.timestamps[reference_idx];
    let reference_price = data.closes[reference_idx];
    if !reference_price.is_finite() || reference_price <= 0.0 {
        return None;
    }

    let band = indicators::compute_atr(&data.highs, &data.lows, &data.closes, ATR_PERIOD)
        .filter(|atr| atr.is_finite() && *atr > 0.0)
        .map(|atr| atr * ENTRY_ATR_FACTOR)
        .unwrap_or(reference_price * FALLBACK_BAND_PCT);

    let (entry_low, entry_high) = match side {
        SignalSide::Buy => (reference_price - band, reference_price),
        SignalSide::Sell => (reference_price, reference_price + band),
    };

    Some(TradeSignal {
        symbol: symbol.to_string(),
        range: range.to_string(),
        interval: interval.to_string(),
        horizon: forecast.horizon,
        side,
        entry_low,
        entry_high,
        reference_price,
        reference_ts,
        horizon_bars,
    })
}

/// Evaluates a pending signal against newer candles.
///
/// Returns `(outcome, resolved_price)` with outcome `"win"`, `"loss"`,
/// `"missed"` (entry zone never reached) or `"expired"` (outside the cached
/// window). Returns `None` while the horizon has not elapsed yet.
pub fn resolve(signal: &StoredSignal, data: &PriceData) -> Option<(String, f64)> {
    if data.closes.is_empty()
        || data.closes.len() != data.timestamps.len()
        || signal.horizon_bars == 0
    {
        return None;
    }
    let first_ts = data.timestamps[0];
    let last_ts = *data.timestamps.last()?;
    let last_close = *data.closes.last()?;
    let step = cadence_seconds(&data.timestamps).unwrap_or(86_400).max(1);
    let max_age_bars = signal.horizon_bars as i64 + EXPIRY_GRACE_BARS;

    if signal.reference_ts < first_ts.saturating_sub(max_age_bars.saturating_mul(step)) {
        return Some(("expired".to_string(), last_close));
    }

    // Yahoo rewrites the timestamp of the in-progress candle on every fetch,
    // so the original reference bar is often absent. Use the first bar at or
    // after the reference time instead of requiring an exact match.
    let reference_idx = data
        .timestamps
        .iter()
        .position(|&ts| ts >= signal.reference_ts)?;
    let exit_idx = reference_idx + signal.horizon_bars;
    if exit_idx >= data.closes.len() {
        let elapsed_bars = (last_ts - signal.reference_ts).max(0) / step;
        if elapsed_bars > max_age_bars {
            return Some(("expired".to_string(), last_close));
        }
        return None;
    }

    let touched = (reference_idx + 1..=exit_idx).any(|i| match signal.side {
        SignalSide::Buy => data.lows[i] <= signal.entry_high,
        SignalSide::Sell => data.highs[i] >= signal.entry_low,
    });

    let exit_price = data.closes[exit_idx];
    if !touched {
        return Some(("missed".to_string(), exit_price));
    }

    let fill = (signal.entry_low + signal.entry_high) / 2.0;
    let won = match signal.side {
        SignalSide::Buy => exit_price > fill,
        SignalSide::Sell => exit_price < fill,
    };

    Some((if won { "win" } else { "loss" }.to_string(), exit_price))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ForecastHorizon, IndicatorSignals};

    fn make_data(closes: Vec<f64>, highs: Vec<f64>, lows: Vec<f64>) -> PriceData {
        let n = closes.len();
        PriceData {
            timestamps: (0..n).map(|i| i as i64).collect(),
            closes,
            highs,
            lows,
            volume: vec![1000; n],
        }
    }

    fn dummy_forecast(direction: Direction, horizon: ForecastHorizon) -> Forecast {
        Forecast {
            direction,
            strength: String::new(),
            signals: IndicatorSignals {
                macd_bullish: false,
                macd_line: 0.0,
                signal_line: 0.0,
                rsi: 50.0,
                rsi_bullish: false,
                adx: 0.0,
                trending: false,
                bollinger_b: 0.5,
                bollinger_bandwidth: 0.0,
                stochastic_k: 50.0,
                nearest_support: None,
                nearest_resistance: None,
            },
            latest_price: 100.0,
            ml_used: false,
            horizon,
            projected_price: None,
        }
    }

    #[test]
    fn test_build_buy_signal_entry_below_price() {
        let data = make_data(vec![100.0; 40], vec![101.0; 40], vec![99.0; 40]);
        let forecast = dummy_forecast(Direction::Bullish, ForecastHorizon::Short);
        let signal = build("TEST", "3y", "1d", &data, &forecast, 1).unwrap();
        assert_eq!(signal.side, SignalSide::Buy);
        assert_eq!(signal.entry_high, 100.0);
        assert!(signal.entry_low < 100.0);
        assert_eq!(signal.reference_ts, 39);
    }

    #[test]
    fn test_build_sell_signal_entry_above_price() {
        let data = make_data(vec![100.0; 40], vec![101.0; 40], vec![99.0; 40]);
        let forecast = dummy_forecast(Direction::Bearish, ForecastHorizon::Long);
        let signal = build("TEST", "3y", "1d", &data, &forecast, 21).unwrap();
        assert_eq!(signal.side, SignalSide::Sell);
        assert_eq!(signal.entry_low, 100.0);
        assert!(signal.entry_high > 100.0);
        assert_eq!(signal.horizon_bars, 21);
    }

    #[test]
    fn test_build_returns_none_for_neutral_forecast() {
        let data = make_data(vec![100.0; 40], vec![101.0; 40], vec![99.0; 40]);
        let forecast = dummy_forecast(Direction::Neutral, ForecastHorizon::Short);
        assert!(build("TEST", "3y", "1d", &data, &forecast, 1).is_none());
    }

    fn stored_signal(side: SignalSide, horizon_bars: usize) -> StoredSignal {
        StoredSignal {
            id: 1,
            symbol: "TEST".into(),
            range: "3y".into(),
            interval: "1d".into(),
            horizon: ForecastHorizon::Short,
            side,
            entry_low: 100.0,
            entry_high: 102.0,
            reference_price: 101.0,
            reference_ts: 0,
            horizon_bars,
        }
    }

    #[test]
    fn test_resolve_buy_win() {
        let data = make_data(
            vec![100.0, 101.0, 104.0, 105.0],
            vec![101.0, 102.0, 106.0, 107.0],
            vec![99.0, 99.5, 103.0, 104.0],
        );
        let signal = stored_signal(SignalSide::Buy, 2);
        let (outcome, price) = resolve(&signal, &data).unwrap();
        assert_eq!(outcome, "win");
        assert_eq!(price, 104.0);
    }

    #[test]
    fn test_resolve_buy_loss() {
        let data = make_data(
            vec![100.0, 101.0, 98.0, 97.0],
            vec![101.0, 102.0, 99.0, 98.0],
            vec![99.0, 99.5, 97.0, 96.0],
        );
        let signal = stored_signal(SignalSide::Buy, 2);
        let (outcome, price) = resolve(&signal, &data).unwrap();
        assert_eq!(outcome, "loss");
        assert_eq!(price, 98.0);
    }

    #[test]
    fn test_resolve_sell_win() {
        let data = make_data(
            vec![100.0, 101.0, 97.0, 96.0],
            vec![101.0, 103.0, 100.0, 98.0],
            vec![99.0, 99.5, 96.0, 95.0],
        );
        let mut signal = stored_signal(SignalSide::Sell, 2);
        signal.entry_low = 101.0;
        signal.entry_high = 103.0;
        let (outcome, price) = resolve(&signal, &data).unwrap();
        assert_eq!(outcome, "win");
        assert_eq!(price, 97.0);
    }

    #[test]
    fn test_resolve_missed_when_zone_never_touched() {
        let data = make_data(
            vec![100.0, 103.0, 104.0, 105.0],
            vec![101.0, 104.0, 105.0, 106.0],
            vec![99.0, 102.5, 103.5, 104.5],
        );
        let signal = stored_signal(SignalSide::Buy, 2);
        let (outcome, _) = resolve(&signal, &data).unwrap();
        assert_eq!(outcome, "missed");
    }

    #[test]
    fn test_resolve_pending_before_horizon_elapses() {
        let data = make_data(
            vec![100.0, 101.0, 102.0],
            vec![101.0, 102.0, 103.0],
            vec![99.0, 100.0, 101.0],
        );
        let signal = stored_signal(SignalSide::Buy, 5);
        assert!(resolve(&signal, &data).is_none());
    }

    #[test]
    fn test_build_ignores_unaligned_partial_last_bar() {
        let mut data = make_data(vec![100.0; 3], vec![101.0; 3], vec![99.0; 3]);
        data.timestamps = vec![0, 3_600, 7_323];
        let forecast = dummy_forecast(Direction::Bullish, ForecastHorizon::Short);
        let signal = build("TEST", "3y", "1h", &data, &forecast, 1).unwrap();
        assert_eq!(signal.reference_ts, 3_600);
        assert_eq!(signal.range, "3y");
    }

    #[test]
    fn test_resolve_matches_first_bar_at_or_after_reference_ts() {
        let mut data = make_data(
            vec![100.0, 101.0, 104.0, 105.0],
            vec![101.0, 102.0, 106.0, 107.0],
            vec![99.0, 99.5, 101.0, 104.0],
        );
        data.timestamps = vec![0, 2, 3, 4];
        let mut signal = stored_signal(SignalSide::Buy, 2);
        signal.reference_ts = 1;
        let (outcome, _) = resolve(&signal, &data).unwrap();
        assert_eq!(outcome, "win");
    }

    #[test]
    fn test_resolve_expires_signal_outside_cached_window() {
        let data = make_data(vec![100.0; 4], vec![101.0; 4], vec![99.0; 4]);
        let mut signal = stored_signal(SignalSide::Buy, 1);
        signal.reference_ts = -100;
        let (outcome, _) = resolve(&signal, &data).unwrap();
        assert_eq!(outcome, "expired");
    }
}
