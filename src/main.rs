mod api;
mod cli;
mod db;
mod display;
mod forecast;
mod indicators;
mod ml;
mod models;
mod signal;
mod traits;

use std::collections::HashMap;

use anyhow::Result;

use crate::db::Database;
use crate::traits::PriceRepository;
use models::{ForecastHorizon, PriceData};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .without_time()
        .init();

    let config = cli::Config::parse();
    let mut db = Database::open("trade_cache.db")?;

    let data = if config.refresh {
        fetch_and_store(&config, &mut db).await?
    } else {
        match db.load_cached(&config.symbol, &config.range, &config.interval)? {
            Some(d) => {
                display::print_source("datos desde cache");
                d
            }
            None => fetch_and_store(&config, &mut db).await?,
        }
    };

    if data.is_empty() {
        tracing::error!("No se recibieron datos de precio");
        return Ok(());
    }

    if !config.intraday && !config.refresh {
        db.log_query(&config.symbol, &config.range, &config.interval)?;
    }

    let technical = forecast::technical_signals(&data);
    let ml = ml::predict_next(
        &data,
        &config.symbol,
        &config.range,
        &config.interval,
        Some(&db as &dyn PriceRepository),
    );

    let short = forecast::analyze_short(&data, &technical, ml.as_ref());
    let long_bars = forecast::horizon_bars_for(&data, &config.interval);
    let long = forecast::analyze_long_term(&data, &technical, long_bars);

    if short.is_none() {
        tracing::error!("No se pudo generar pronóstico de corto plazo: datos insuficientes");
    }
    if long.is_none() {
        tracing::warn!("No se pudo generar pronóstico de largo plazo: datos insuficientes");
    }

    // Resolve every pending signal against its own cached series, not only the
    // symbol currently being queried.
    let mut series_cache: HashMap<(String, String, String), PriceData> = HashMap::new();
    series_cache.insert(
        (
            config.symbol.clone(),
            config.range.clone(),
            config.interval.clone(),
        ),
        data.clone(),
    );
    for pending in db.all_pending_signals()? {
        let key = (
            pending.symbol.clone(),
            pending.range.clone(),
            pending.interval.clone(),
        );
        if !series_cache.contains_key(&key) {
            if let Some(series) = db.load_cached_for_signal(&pending)? {
                series_cache.insert(key.clone(), series);
            }
        }
        if let Some(series) = series_cache.get(&key) {
            if let Some((outcome, price)) = signal::resolve(&pending, series) {
                db.resolve_signal(pending.id, &outcome, price)?;
            }
        }
    }

    let short_signal = short.as_ref().and_then(|forecast| {
        signal::build(
            &config.symbol,
            &config.range,
            &config.interval,
            &data,
            forecast,
            1,
        )
    });
    let long_signal = long.as_ref().and_then(|forecast| {
        signal::build(
            &config.symbol,
            &config.range,
            &config.interval,
            &data,
            forecast,
            long_bars,
        )
    });

    if let Some(signal) = &short_signal {
        db.save_signal(signal)?;
    }
    if let Some(signal) = &long_signal {
        db.save_signal(signal)?;
    }

    let short_stats = db.signal_stats(&config.symbol, &config.interval, ForecastHorizon::Short)?;
    let long_stats = db.signal_stats(&config.symbol, &config.interval, ForecastHorizon::Long)?;

    display::print_forecasts(
        short.as_ref(),
        long.as_ref(),
        &config.symbol,
        &config.interval,
    );

    if let Some(signal) = &short_signal {
        display::print_signal(signal, &short_stats);
    } else if short.is_some() {
        display::print_no_signal(ForecastHorizon::Short);
    }
    if let Some(signal) = &long_signal {
        display::print_signal(signal, &long_stats);
    } else if long.is_some() {
        display::print_no_signal(ForecastHorizon::Long);
    }

    Ok(())
}

async fn fetch_and_store(config: &cli::Config, db: &mut impl PriceRepository) -> Result<PriceData> {
    let raw = api::fetch(&config.symbol, &config.range, &config.interval).await?;

    if let Some(result) = raw.chart.result.first() {
        if let Some(quote) = result.indicators.quote.first() {
            db.store_ohlcv(
                &config.symbol,
                &config.range,
                &config.interval,
                &result.timestamp,
                &quote.open,
                &quote.high,
                &quote.low,
                &quote.close,
                &quote.volume,
            )?;
        }
    }

    let data = raw.extract()?;
    display::print_source("datos desde yahoo finance");
    Ok(data)
}
