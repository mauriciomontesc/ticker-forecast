use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension};

use crate::models::{
    ForecastHorizon, PriceData, SignalSide, SignalStats, StoredSignal, TradeSignal,
    SIGNAL_STRATEGY_VERSION,
};
use crate::traits::PriceRepository;

const CACHE_TTL_SECS: i64 = 259_200; // 3 days

pub struct Database {
    conn: Connection,
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
}

fn table_has_column(conn: &Connection, table: &str, column: &str) -> Result<bool> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name == column {
            return Ok(true);
        }
    }
    Ok(false)
}

fn table_exists(conn: &Connection, table: &str) -> Result<bool> {
    let found: Option<i64> = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![table],
            |row| row.get(0),
        )
        .optional()?;
    Ok(found.is_some())
}

/// Adds range/interval to the OHLCV key if the database predates them.
fn migrate_ohlcv(conn: &Connection) -> Result<()> {
    if table_has_column(conn, "ohlcv", "interval_val")? {
        return Ok(());
    }

    conn.execute_batch(
        "CREATE TABLE ohlcv_migrated (
            symbol TEXT NOT NULL,
            range_val TEXT NOT NULL,
            interval_val TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            fetched_at INTEGER NOT NULL,
            UNIQUE(symbol, range_val, interval_val, timestamp)
        );",
    )?;
    conn.execute_batch(
        "INSERT INTO ohlcv_migrated (symbol, range_val, interval_val, timestamp, open, high, low, close, volume, fetched_at)
         SELECT symbol, '3y', '1d', timestamp, open, high, low, close, volume,
                COALESCE(CAST(strftime('%s', fetched_at) AS INTEGER), CAST(strftime('%s', 'now') AS INTEGER))
         FROM ohlcv;",
    )?;
    conn.execute_batch("DROP TABLE ohlcv; ALTER TABLE ohlcv_migrated RENAME TO ohlcv;")?;
    Ok(())
}

/// Keys models by timeframe and feature version; old rows are kept with
/// version 1 so they are never mistaken for the current feature set.
fn migrate_ml_model(conn: &Connection) -> Result<()> {
    if !table_exists(conn, "ml_model")? || table_has_column(conn, "ml_model", "feature_version")? {
        return Ok(());
    }
    conn.execute_batch(
        "CREATE TABLE ml_model_v2 (
            symbol TEXT NOT NULL,
            range_val TEXT NOT NULL DEFAULT '',
            interval_val TEXT NOT NULL DEFAULT '',
            data_count INTEGER NOT NULL,
            feature_version INTEGER NOT NULL DEFAULT 1,
            model_json TEXT NOT NULL,
            trained_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (symbol, range_val, interval_val, data_count, feature_version)
        );
        INSERT INTO ml_model_v2 (symbol, range_val, interval_val, data_count, feature_version, model_json, trained_at)
         SELECT symbol, '', '', data_count, 1, model_json, trained_at FROM ml_model;
        DROP TABLE ml_model;
        ALTER TABLE ml_model_v2 RENAME TO ml_model;",
    )?;
    Ok(())
}

/// Adds range and strategy version to the signal dedup key. Existing rows are
/// preserved as legacy signals so their history is not mixed with new rules.
fn migrate_trade_signals(conn: &Connection) -> Result<()> {
    if !table_exists(conn, "trade_signals")?
        || table_has_column(conn, "trade_signals", "strategy_version")?
    {
        return Ok(());
    }
    conn.execute_batch(
        "CREATE TABLE trade_signals_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            range_val TEXT NOT NULL DEFAULT '',
            interval_val TEXT NOT NULL,
            horizon TEXT NOT NULL,
            side TEXT NOT NULL,
            entry_low REAL NOT NULL,
            entry_high REAL NOT NULL,
            reference_price REAL NOT NULL,
            reference_ts INTEGER NOT NULL,
            horizon_bars INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            resolved_at TEXT,
            resolved_price REAL,
            outcome TEXT NOT NULL DEFAULT 'pending',
            strategy_version TEXT NOT NULL DEFAULT 'v1',
            UNIQUE(symbol, range_val, interval_val, horizon, reference_ts, side, strategy_version)
        );
        INSERT INTO trade_signals_v2
            (id, symbol, range_val, interval_val, horizon, side, entry_low, entry_high,
             reference_price, reference_ts, horizon_bars, created_at, resolved_at,
             resolved_price, outcome, strategy_version)
         SELECT id, symbol, '', interval_val, horizon, side, entry_low, entry_high,
                reference_price, reference_ts, horizon_bars, created_at, resolved_at,
                resolved_price, outcome, 'v1'
         FROM trade_signals;
        DROP TABLE trade_signals;
        ALTER TABLE trade_signals_v2 RENAME TO trade_signals;",
    )?;
    Ok(())
}

fn migrate(conn: &Connection) -> Result<()> {
    migrate_ohlcv(conn)?;
    migrate_ml_model(conn)?;
    migrate_trade_signals(conn)?;
    Ok(())
}

/// Shared row mapping for pending-signal queries.
fn stored_signal_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<StoredSignal> {
    let horizon: String = row.get(4)?;
    let side: String = row.get(5)?;
    Ok(StoredSignal {
        id: row.get(0)?,
        symbol: row.get(1)?,
        range: row.get(2)?,
        interval: row.get(3)?,
        horizon: ForecastHorizon::from_db(&horizon).unwrap_or(ForecastHorizon::Short),
        side: SignalSide::from_db(&side).unwrap_or(SignalSide::Buy),
        entry_low: row.get(6)?,
        entry_high: row.get(7)?,
        reference_price: row.get(8)?,
        reference_ts: row.get(9)?,
        horizon_bars: row.get::<_, i64>(10)? as usize,
    })
}

impl Database {
    pub fn open(path: &str) -> Result<Self> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS ohlcv (
                symbol TEXT NOT NULL,
                range_val TEXT NOT NULL,
                interval_val TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                fetched_at INTEGER NOT NULL,
                UNIQUE(symbol, range_val, interval_val, timestamp)
            );
            CREATE TABLE IF NOT EXISTS query_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                range_val TEXT NOT NULL,
                interval_val TEXT NOT NULL,
                queried_at TEXT NOT NULL DEFAULT (datetime('now'))
            );",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS ml_model (
                symbol TEXT NOT NULL,
                range_val TEXT NOT NULL DEFAULT '',
                interval_val TEXT NOT NULL DEFAULT '',
                data_count INTEGER NOT NULL,
                feature_version INTEGER NOT NULL DEFAULT 1,
                model_json TEXT NOT NULL,
                trained_at TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY (symbol, range_val, interval_val, data_count, feature_version)
            );",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS trade_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                range_val TEXT NOT NULL DEFAULT '',
                interval_val TEXT NOT NULL,
                horizon TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_low REAL NOT NULL,
                entry_high REAL NOT NULL,
                reference_price REAL NOT NULL,
                reference_ts INTEGER NOT NULL,
                horizon_bars INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                resolved_at TEXT,
                resolved_price REAL,
                outcome TEXT NOT NULL DEFAULT 'pending',
                strategy_version TEXT NOT NULL DEFAULT 'v1',
                UNIQUE(symbol, range_val, interval_val, horizon, reference_ts, side, strategy_version)
            );",
        )?;
        migrate(&conn)?;
        let db = Self { conn };
        db.prune_stale()?;
        Ok(db)
    }

    /// Deletes cached series that are past the TTL and query logs older than
    /// 90 days. Called on open so the database does not grow indefinitely.
    pub fn prune_stale(&self) -> Result<usize> {
        let cutoff = now_unix() - CACHE_TTL_SECS;
        let removed = self
            .conn
            .execute("DELETE FROM ohlcv WHERE fetched_at < ?1", params![cutoff])?;
        self.conn.execute(
            "DELETE FROM query_history WHERE queried_at < datetime('now', '-90 days')",
            [],
        )?;
        Ok(removed)
    }

    /// Loads the freshest cached series for a signal. Legacy rows have no
    /// range recorded, so any live range for the same symbol/interval is used.
    pub fn load_cached_for_signal(&self, signal: &StoredSignal) -> Result<Option<PriceData>> {
        if !signal.range.is_empty() {
            return self.load_cached(&signal.symbol, &signal.range, &signal.interval);
        }
        let range: Option<String> = self
            .conn
            .query_row(
                "SELECT range_val FROM ohlcv
                 WHERE symbol = ?1 AND interval_val = ?2 AND fetched_at >= ?3
                 GROUP BY range_val ORDER BY MAX(fetched_at) DESC LIMIT 1",
                params![signal.symbol, signal.interval, now_unix() - CACHE_TTL_SECS],
                |row| row.get(0),
            )
            .optional()?;
        match range {
            Some(range) => self.load_cached(&signal.symbol, &range, &signal.interval),
            None => Ok(None),
        }
    }

    /// Pending signals for one symbol/interval, used for diagnostics and tests.
    #[allow(dead_code)]
    pub fn pending_signals(&self, symbol: &str, interval: &str) -> Result<Vec<StoredSignal>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, symbol, range_val, interval_val, horizon, side, entry_low, entry_high,
                    reference_price, reference_ts, horizon_bars
             FROM trade_signals
             WHERE symbol = ?1 AND interval_val = ?2 AND outcome = 'pending'
             ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![symbol, interval], stored_signal_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }
}

impl PriceRepository for Database {
    fn load_cached(&self, symbol: &str, range: &str, interval: &str) -> Result<Option<PriceData>> {
        let latest_fetch: Option<i64> = self.conn.query_row(
            "SELECT MAX(fetched_at) FROM ohlcv WHERE symbol = ?1 AND range_val = ?2 AND interval_val = ?3",
            params![symbol, range, interval],
            |row| row.get(0),
        )?;

        let now = now_unix();
        match latest_fetch {
            Some(fetched_at) if now - fetched_at < CACHE_TTL_SECS => {}
            _ => return Ok(None),
        }

        let mut stmt = self.conn.prepare(
            "SELECT timestamp, close, high, low, volume FROM ohlcv
             WHERE symbol = ?1 AND range_val = ?2 AND interval_val = ?3
               AND fetched_at >= ?4
             ORDER BY timestamp ASC",
        )?;

        let mut timestamps = Vec::new();
        let mut closes = Vec::new();
        let mut highs = Vec::new();
        let mut lows = Vec::new();
        let mut volume = Vec::new();

        for row in stmt.query_map(
            params![symbol, range, interval, now - CACHE_TTL_SECS],
            |row| {
                let ts = row.get::<_, i64>(0)?;
                let c = row.get::<_, Option<f64>>(1)?;
                let h = row.get::<_, Option<f64>>(2)?;
                let l = row.get::<_, Option<f64>>(3)?;
                let v = row.get::<_, Option<i64>>(4)?;
                Ok((ts, c, h, l, v))
            },
        )? {
            let (ts, c, h, l, v) = row?;
            if let (Some(c), Some(h), Some(l)) = (c, h, l) {
                timestamps.push(ts);
                closes.push(c);
                highs.push(h);
                lows.push(l);
                volume.push(v.unwrap_or(0));
            }
        }

        if closes.is_empty() {
            return Ok(None);
        }

        Ok(Some(PriceData {
            timestamps,
            closes,
            highs,
            lows,
            volume,
        }))
    }

    fn store_ohlcv(
        &mut self,
        symbol: &str,
        range: &str,
        interval: &str,
        timestamps: &[i64],
        opens: &[Option<f64>],
        highs: &[Option<f64>],
        lows: &[Option<f64>],
        closes: &[Option<f64>],
        volumes: &[Option<i64>],
    ) -> Result<()> {
        let fetched_at = now_unix();
        let tx = self.conn.transaction()?;
        for i in 0..timestamps.len() {
            // Yahoo returns empty candles for gaps; do not store unusable rows.
            let (Some(close), Some(high), Some(low)) = (closes[i], highs[i], lows[i]) else {
                continue;
            };
            tx.execute(
                "INSERT INTO ohlcv (symbol, range_val, interval_val, timestamp, open, high, low, close, volume, fetched_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(symbol, range_val, interval_val, timestamp) DO UPDATE SET
                     open = excluded.open,
                     high = excluded.high,
                     low = excluded.low,
                     close = excluded.close,
                     volume = excluded.volume,
                     fetched_at = excluded.fetched_at",
                params![
                    symbol,
                    range,
                    interval,
                    timestamps[i],
                    opens[i],
                    high,
                    low,
                    close,
                    volumes[i],
                    fetched_at,
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn log_query(&self, symbol: &str, range: &str, interval: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO query_history (symbol, range_val, interval_val) VALUES (?1, ?2, ?3)",
            params![symbol, range, interval],
        )?;
        Ok(())
    }

    fn load_model_json(
        &self,
        symbol: &str,
        range: &str,
        interval: &str,
        data_count: usize,
        feature_version: usize,
    ) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT model_json FROM ml_model
                 WHERE symbol = ?1 AND range_val = ?2 AND interval_val = ?3
                   AND data_count = ?4 AND feature_version = ?5",
                params![
                    symbol,
                    range,
                    interval,
                    data_count as i64,
                    feature_version as i64
                ],
                |row| row.get::<_, String>(0),
            )
            .optional()?)
    }

    fn save_model_json(
        &self,
        symbol: &str,
        range: &str,
        interval: &str,
        data_count: usize,
        feature_version: usize,
        model_json: &str,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO ml_model
                (symbol, range_val, interval_val, data_count, feature_version, model_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                symbol,
                range,
                interval,
                data_count as i64,
                feature_version as i64,
                model_json
            ],
        )?;
        Ok(())
    }

    fn save_signal(&self, signal: &TradeSignal) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO trade_signals
                (symbol, range_val, interval_val, horizon, side, entry_low, entry_high,
                 reference_price, reference_ts, horizon_bars, strategy_version)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                signal.symbol,
                signal.range,
                signal.interval,
                signal.horizon.as_str(),
                signal.side.as_str(),
                signal.entry_low,
                signal.entry_high,
                signal.reference_price,
                signal.reference_ts,
                signal.horizon_bars as i64,
                SIGNAL_STRATEGY_VERSION,
            ],
        )?;
        Ok(())
    }

    fn all_pending_signals(&self) -> Result<Vec<StoredSignal>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, symbol, range_val, interval_val, horizon, side, entry_low, entry_high,
                    reference_price, reference_ts, horizon_bars
             FROM trade_signals
             WHERE outcome = 'pending'
             ORDER BY id ASC",
        )?;
        let rows = stmt.query_map([], stored_signal_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn resolve_signal(&self, id: i64, outcome: &str, resolved_price: f64) -> Result<()> {
        self.conn.execute(
            "UPDATE trade_signals
             SET outcome = ?1, resolved_price = ?2, resolved_at = datetime('now')
             WHERE id = ?3 AND outcome = 'pending'",
            params![outcome, resolved_price, id],
        )?;
        Ok(())
    }

    fn signal_stats(
        &self,
        symbol: &str,
        interval: &str,
        horizon: ForecastHorizon,
    ) -> Result<SignalStats> {
        let mut stmt = self.conn.prepare(
            "SELECT outcome, COUNT(*) FROM trade_signals
             WHERE symbol = ?1 AND interval_val = ?2 AND horizon = ?3
             GROUP BY outcome",
        )?;

        let mut stats = SignalStats::default();
        for row in stmt.query_map(params![symbol, interval, horizon.as_str()], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })? {
            let (outcome, count) = row?;
            match outcome.as_str() {
                "win" => stats.wins = count as usize,
                "loss" => stats.losses = count as usize,
                "missed" => stats.missed = count as usize,
                "expired" => stats.expired = count as usize,
                "pending" => stats.pending = count as usize,
                _ => {}
            }
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_isolated_by_interval() {
        let path = std::env::temp_dir().join("ticker_forecast_cache_test.db");
        let _ = std::fs::remove_file(&path);
        let mut db = Database::open(path.to_str().unwrap()).unwrap();

        db.store_ohlcv(
            "TEST",
            "3y",
            "1d",
            &[1, 2],
            &[Some(1.0), Some(2.0)],
            &[Some(1.1), Some(2.1)],
            &[Some(0.9), Some(1.9)],
            &[Some(1.0), Some(2.0)],
            &[Some(100), Some(200)],
        )
        .unwrap();

        let daily = db.load_cached("TEST", "3y", "1d").unwrap();
        assert!(daily.is_some());
        assert_eq!(daily.unwrap().closes.len(), 2);

        let intraday = db.load_cached("TEST", "6mo", "1h").unwrap();
        assert!(intraday.is_none());
    }

    #[test]
    fn test_cache_ttl_uses_fetched_at() {
        let path = std::env::temp_dir().join("ticker_forecast_ttl_test.db");
        let _ = std::fs::remove_file(&path);
        let db = Database::open(path.to_str().unwrap()).unwrap();

        let stale = now_unix() - CACHE_TTL_SECS - 1;
        db.conn
            .execute(
                "INSERT INTO ohlcv (symbol, range_val, interval_val, timestamp, close, high, low, volume, fetched_at)
                 VALUES ('TEST', '3y', '1d', 1000, 1.0, 1.1, 0.9, 10, ?1)",
                params![stale],
            )
            .unwrap();

        assert!(db.load_cached("TEST", "3y", "1d").unwrap().is_none());
    }

    fn test_signal() -> TradeSignal {
        TradeSignal {
            symbol: "TEST".into(),
            range: "3y".into(),
            interval: "1d".into(),
            horizon: ForecastHorizon::Short,
            side: SignalSide::Buy,
            entry_low: 99.0,
            entry_high: 100.0,
            reference_price: 100.0,
            reference_ts: 1_700_000_000,
            horizon_bars: 1,
        }
    }

    #[test]
    fn test_signal_persistence_and_dedup() {
        let path = std::env::temp_dir().join("ticker_forecast_signals_test.db");
        let _ = std::fs::remove_file(&path);
        let db = Database::open(path.to_str().unwrap()).unwrap();

        let signal = test_signal();
        db.save_signal(&signal).unwrap();
        db.save_signal(&signal).unwrap(); // duplicate (same key) is ignored

        let pending = db.pending_signals("TEST", "1d").unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].side, SignalSide::Buy);
        assert_eq!(pending[0].horizon, ForecastHorizon::Short);
        assert_eq!(pending[0].horizon_bars, 1);
        assert_eq!(pending[0].entry_low, 99.0);

        let stats = db
            .signal_stats("TEST", "1d", ForecastHorizon::Short)
            .unwrap();
        assert_eq!(stats.pending, 1);
        assert_eq!(stats.win_rate(), None);
    }

    #[test]
    fn test_signal_resolution_updates_stats() {
        let path = std::env::temp_dir().join("ticker_forecast_signals_resolve_test.db");
        let _ = std::fs::remove_file(&path);
        let db = Database::open(path.to_str().unwrap()).unwrap();

        db.save_signal(&test_signal()).unwrap();
        let pending = db.pending_signals("TEST", "1d").unwrap();
        db.resolve_signal(pending[0].id, "win", 102.0).unwrap();

        assert!(db.pending_signals("TEST", "1d").unwrap().is_empty());
        let stats = db
            .signal_stats("TEST", "1d", ForecastHorizon::Short)
            .unwrap();
        assert_eq!(stats.wins, 1);
        assert_eq!(stats.pending, 0);
        assert_eq!(stats.win_rate(), Some(1.0));
    }

    #[test]
    fn test_signal_stats_are_isolated_by_interval_and_horizon() {
        let path = std::env::temp_dir().join("ticker_forecast_signals_isolation_test.db");
        let _ = std::fs::remove_file(&path);
        let db = Database::open(path.to_str().unwrap()).unwrap();

        db.save_signal(&test_signal()).unwrap();
        let mut daily_long = test_signal();
        daily_long.horizon = ForecastHorizon::Long;
        daily_long.horizon_bars = 21;
        db.save_signal(&daily_long).unwrap();

        let mut hourly = test_signal();
        hourly.interval = "1h".into();
        db.save_signal(&hourly).unwrap();

        let short_daily = db
            .signal_stats("TEST", "1d", ForecastHorizon::Short)
            .unwrap();
        let long_daily = db
            .signal_stats("TEST", "1d", ForecastHorizon::Long)
            .unwrap();
        let short_hourly = db
            .signal_stats("TEST", "1h", ForecastHorizon::Short)
            .unwrap();
        assert_eq!(short_daily.pending, 1);
        assert_eq!(long_daily.pending, 1);
        assert_eq!(short_hourly.pending, 1);
        assert_eq!(db.pending_signals("TEST", "1d").unwrap().len(), 2);
        assert_eq!(db.pending_signals("TEST", "1h").unwrap().len(), 1);
    }

    #[test]
    fn test_store_ohlcv_skips_nulls_and_upserts() {
        let path = std::env::temp_dir().join("ticker_forecast_store_upsert_test.db");
        let _ = std::fs::remove_file(&path);
        let mut db = Database::open(path.to_str().unwrap()).unwrap();

        db.store_ohlcv(
            "TEST",
            "3y",
            "1d",
            &[1, 2, 3],
            &[Some(1.0), Some(2.0), Some(3.0)],
            &[Some(1.1), Some(2.1), Some(3.1)],
            &[Some(0.9), Some(1.9), Some(2.9)],
            &[Some(1.0), Some(2.0), None],
            &[Some(10), Some(20), Some(30)],
        )
        .unwrap();

        let cached = db.load_cached("TEST", "3y", "1d").unwrap().unwrap();
        assert_eq!(cached.closes, vec![1.0, 2.0]);

        db.store_ohlcv(
            "TEST",
            "3y",
            "1d",
            &[1],
            &[Some(1.0)],
            &[Some(9.1)],
            &[Some(0.9)],
            &[Some(9.0)],
            &[Some(10)],
        )
        .unwrap();

        let cached = db.load_cached("TEST", "3y", "1d").unwrap().unwrap();
        assert_eq!(cached.closes, vec![9.0, 2.0]);
    }

    #[test]
    fn test_prune_stale_removes_expired_series() {
        let path = std::env::temp_dir().join("ticker_forecast_prune_test.db");
        let _ = std::fs::remove_file(&path);
        let db = Database::open(path.to_str().unwrap()).unwrap();
        let stale = now_unix() - CACHE_TTL_SECS - 1;
        db.conn
            .execute(
                "INSERT INTO ohlcv (symbol, range_val, interval_val, timestamp, close, high, low, fetched_at)
                 VALUES ('OLD', '3y', '1d', 1, 1.0, 1.1, 0.9, ?1)",
                params![stale],
            )
            .unwrap();

        assert_eq!(db.prune_stale().unwrap(), 1);
        let remaining: i64 = db
            .conn
            .query_row("SELECT COUNT(*) FROM ohlcv", [], |row| row.get(0))
            .unwrap();
        assert_eq!(remaining, 0);
    }

    #[test]
    fn test_model_cache_is_keyed_by_timeframe_and_feature_version() {
        let path = std::env::temp_dir().join("ticker_forecast_model_key_test.db");
        let _ = std::fs::remove_file(&path);
        let db = Database::open(path.to_str().unwrap()).unwrap();
        db.save_model_json("TEST", "3y", "1d", 100, 2, "daily")
            .unwrap();

        assert_eq!(
            db.load_model_json("TEST", "3y", "1d", 100, 2).unwrap(),
            Some("daily".into())
        );
        assert!(db
            .load_model_json("TEST", "6mo", "1h", 100, 2)
            .unwrap()
            .is_none());
        assert!(db
            .load_model_json("TEST", "3y", "1d", 100, 1)
            .unwrap()
            .is_none());
    }

    #[test]
    fn test_signal_dedup_includes_range_and_stats_include_expired() {
        let path = std::env::temp_dir().join("ticker_forecast_signal_key_test.db");
        let _ = std::fs::remove_file(&path);
        let db = Database::open(path.to_str().unwrap()).unwrap();

        let mut other_range = test_signal();
        other_range.range = "6mo".into();
        db.save_signal(&test_signal()).unwrap();
        db.save_signal(&test_signal()).unwrap();
        db.save_signal(&other_range).unwrap();

        let pending = db.all_pending_signals().unwrap();
        assert_eq!(pending.len(), 2);
        db.resolve_signal(pending[0].id, "expired", 100.0).unwrap();

        let stats = db
            .signal_stats("TEST", "1d", ForecastHorizon::Short)
            .unwrap();
        assert_eq!(stats.expired, 1);
        assert_eq!(stats.pending, 1);
        assert_eq!(stats.total(), 2);
        assert_eq!(stats.coverage(), Some(0.0));
    }
}
