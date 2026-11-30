use crate::indicators;
use crate::models::{MlAssessment, PriceData};
use crate::traits::PriceRepository;
use serde::{Deserialize, Serialize};

/// Bumped whenever the feature vector or the evaluation logic changes.
pub const FEATURE_VERSION: usize = 2;
const FEATURE_COUNT: usize = 13;
const MIN_TRAIN_SAMPLES: usize = 10;
const EPOCHS: usize = 2000;
const L2_REG: f64 = 0.01;
const LR_INIT: f64 = 0.1;
const LR_DECAY: f64 = 0.001;
const TRAIN_SPLIT: f64 = 0.8;
const WALK_FORWARD_FOLDS: usize = 3;
/// Assumed round-trip cost (1 bp) used to filter out directional but
/// unprofitable predictions.
const ROUND_TRIP_COST: f64 = 0.0001;

#[derive(Debug, Serialize, Deserialize)]
pub struct Model {
    weights: Vec<f64>,
    bias: f64,
    feature_mean: Vec<f64>,
    feature_std: Vec<f64>,
    accuracy: f64,
    #[serde(default)]
    net_edge: f64,
    #[serde(default)]
    samples: usize,
}

impl Model {
    fn sigmoid(z: f64) -> f64 {
        1.0 / (1.0 + (-z).exp())
    }

    fn predict_proba(&self, features: &[f64]) -> f64 {
        let mut z = self.bias;
        for (i, &f) in features.iter().enumerate() {
            let normalized = (f - self.feature_mean[i]) / self.feature_std[i].max(1e-10);
            z += self.weights[i] * normalized;
        }
        Self::sigmoid(z)
    }

    pub fn predict(&self, features: &[f64]) -> bool {
        self.predict_proba(features) > 0.5
    }

    pub fn confidence(&self, features: &[f64]) -> f64 {
        let p = self.predict_proba(features);
        if p > 0.5 {
            p
        } else {
            1.0 - p
        }
    }

    #[allow(dead_code)]
    pub fn accuracy(&self) -> f64 {
        self.accuracy
    }

    #[allow(dead_code)]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

pub struct Dataset {
    pub features: Vec<Vec<f64>>,
    pub labels: Vec<f64>,
    /// Realized log return of the predicted candle, for cost-aware scoring.
    pub returns: Vec<f64>,
    #[allow(dead_code)]
    pub timestamps: Vec<i64>,
}

pub fn build_dataset(data: &PriceData) -> Dataset {
    let (macd_series, signal_series) = indicators::compute_macd_series(&data.closes);
    let rsi_series = indicators::compute_rsi_series(&data.closes, 14);
    let adx_series = indicators::compute_adx_series(&data.highs, &data.lows, &data.closes, 14);
    let atr_series = indicators::compute_atr_series(&data.highs, &data.lows, &data.closes, 14);
    let ret1 = indicators::compute_return_series(&data.closes, 1);
    let ret5 = indicators::compute_return_series(&data.closes, 5);
    let ret21 = indicators::compute_return_series(&data.closes, 21);
    let vol_21 = indicators::compute_rolling_volatility(&data.closes, 21);
    let obv = indicators::compute_obv(&data.closes, &data.volume);
    let bb_series = indicators::bollinger_b_percent_series(&data.closes, 20, 2.0);
    let stoch_series = indicators::stochastic_series(&data.highs, &data.lows, &data.closes, 14);

    let mut features = Vec::new();
    let mut labels = Vec::new();
    let mut returns = Vec::new();
    let mut timestamps = Vec::new();

    for i in 35..data.closes.len().saturating_sub(1) {
        match (
            macd_series[i],
            signal_series[i],
            rsi_series[i],
            adx_series[i],
        ) {
            (Some(m), Some(s), Some(r), Some(a)) => {
                let atr = atr_series[i].unwrap_or(0.0);
                let atr_norm = atr / data.closes[i].max(1e-10);
                let lr1 = ret1[i].unwrap_or(0.0);
                let lr5 = ret5[i].unwrap_or(0.0);
                let lr21 = ret21[i].unwrap_or(0.0);
                let v21 = vol_21[i].unwrap_or(0.0);
                let obv_val = obv[i].unwrap_or(0.0);
                let bb = bb_series[i].unwrap_or(0.5);
                let sk = stoch_series[i].unwrap_or(50.0);

                features.push(vec![
                    m,
                    s,
                    m - s,
                    r,
                    a,
                    atr_norm,
                    lr1,
                    lr5,
                    lr21,
                    v21,
                    obv_val,
                    bb,
                    sk,
                ]);
                labels.push(if data.closes[i + 1] > data.closes[i] {
                    1.0
                } else {
                    0.0
                });
                returns.push((data.closes[i + 1] / data.closes[i].max(1e-12)).ln());
                timestamps.push(data.timestamps[i]);
            }
            _ => continue,
        }
    }

    Dataset {
        features,
        labels,
        returns,
        timestamps,
    }
}

struct Fitted {
    weights: Vec<f64>,
    bias: f64,
    mean: Vec<f64>,
    std: Vec<f64>,
}

fn logit(fitted: &Fitted, features: &[f64]) -> f64 {
    let mut z = fitted.bias;
    for (j, &value) in features.iter().enumerate() {
        let normalized = (value - fitted.mean[j]) / fitted.std[j].max(1e-10);
        z += fitted.weights[j] * normalized;
    }
    z
}

/// Fits logistic regression on a chronological slice with train-only z-scores.
fn fit(features: &[Vec<f64>], labels: &[f64]) -> Fitted {
    let n_features = features.first().map_or(0, Vec::len);
    let train_n = features.len();

    let mut mean = vec![0.0; n_features];
    let mut std = vec![0.0; n_features];
    for feat in features {
        for (j, &v) in feat.iter().enumerate() {
            mean[j] += v;
        }
    }
    for m in mean.iter_mut() {
        *m /= train_n as f64;
    }
    for feat in features {
        for (j, &v) in feat.iter().enumerate() {
            std[j] += (v - mean[j]).powi(2);
        }
    }
    for s in std.iter_mut() {
        *s = (*s / train_n as f64).sqrt().max(1e-10);
    }

    let train_norm: Vec<Vec<f64>> = features
        .iter()
        .map(|f| {
            f.iter()
                .enumerate()
                .map(|(j, &v)| (v - mean[j]) / std[j])
                .collect()
        })
        .collect();

    let mut weights = vec![0.0; n_features];
    let mut bias = 0.0;

    for epoch in 0..EPOCHS {
        let lr = LR_INIT / (1.0 + LR_DECAY * epoch as f64);
        let mut indices: Vec<usize> = (0..train_n).collect();
        for i in (1..train_n).rev() {
            let j = (epoch * 7 + i * 13) % (i + 1);
            indices.swap(i, j);
        }

        for &idx in &indices {
            let error = Model::sigmoid(
                bias + weights
                    .iter()
                    .zip(train_norm[idx].iter())
                    .map(|(w, v)| w * v)
                    .sum::<f64>(),
            ) - labels[idx];
            for j in 0..n_features {
                weights[j] -= lr * (error * train_norm[idx][j] + L2_REG * weights[j]);
            }
            bias -= lr * error;
        }
    }

    Fitted {
        weights,
        bias,
        mean,
        std,
    }
}

/// Walks forward through the series, always training on past data only, and
/// reports both directional accuracy and accuracy after trading costs.
fn walk_forward(dataset: &Dataset, split: usize) -> (f64, f64, usize) {
    let n = dataset.features.len();
    let mut correct = 0usize;
    let mut profitable = 0usize;
    let mut total = 0usize;

    for fold in 1..=WALK_FORWARD_FOLDS {
        let train_end = split * fold / WALK_FORWARD_FOLDS;
        let test_start = train_end;
        let test_end = split + (n - split) * fold / WALK_FORWARD_FOLDS;
        if train_end == 0 || test_start >= test_end {
            continue;
        }
        let fitted = fit(&dataset.features[..train_end], &dataset.labels[..train_end]);
        for i in test_start..test_end {
            let predicted_up = Model::sigmoid(logit(&fitted, &dataset.features[i])) > 0.5;
            if predicted_up == (dataset.labels[i] > 0.5) {
                correct += 1;
                if dataset.returns[i].abs() >= ROUND_TRIP_COST {
                    profitable += 1;
                }
            }
            total += 1;
        }
    }

    if total == 0 {
        (0.0, 0.0, 0)
    } else {
        (
            correct as f64 / total as f64,
            profitable as f64 / total as f64,
            total,
        )
    }
}

pub fn train(dataset: &Dataset) -> Model {
    let n = dataset.features.len();
    let n_features = if n > 0 { dataset.features[0].len() } else { 0 };

    if n < MIN_TRAIN_SAMPLES || n_features == 0 {
        return Model {
            weights: vec![0.0; n_features.max(1)],
            bias: 0.0,
            feature_mean: vec![0.0; n_features.max(1)],
            feature_std: vec![1.0; n_features.max(1)],
            accuracy: 0.0,
            net_edge: 0.0,
            samples: 0,
        };
    }

    let split = (n as f64 * TRAIN_SPLIT) as usize;
    let (accuracy, net_edge, samples) = walk_forward(dataset, split);
    let fitted = fit(&dataset.features[..split], &dataset.labels[..split]);

    Model {
        weights: fitted.weights,
        bias: fitted.bias,
        feature_mean: fitted.mean,
        feature_std: fitted.std,
        accuracy,
        net_edge,
        samples,
    }
}

fn latest_features(data: &PriceData) -> Option<Vec<f64>> {
    let (macd_line, signal) = indicators::compute_macd(&data.closes);
    let rsi_val = indicators::compute_rsi(&data.closes, 14);
    let adx_val = indicators::compute_adx(&data.highs, &data.lows, &data.closes, 14);
    let atr_val = indicators::compute_atr(&data.highs, &data.lows, &data.closes, 14);
    let ret1 = indicators::compute_return_series(&data.closes, 1);
    let ret5 = indicators::compute_return_series(&data.closes, 5);
    let ret21 = indicators::compute_return_series(&data.closes, 21);
    let vol_21 = indicators::compute_rolling_volatility(&data.closes, 21);
    let obv = indicators::compute_obv(&data.closes, &data.volume);
    let bb = indicators::bollinger_b_percent(&data.closes, 20, 2.0);
    let sk = indicators::stochastic(&data.highs, &data.lows, &data.closes, 14);

    let last = data.closes.len() - 1;
    let atr_norm = atr_val.unwrap_or(0.0) / data.closes[last].max(1e-10);
    let lr1 = ret1[last].unwrap_or(0.0);
    let lr5 = ret5[last].unwrap_or(0.0);
    let lr21 = ret21[last].unwrap_or(0.0);
    let v21 = vol_21[last].unwrap_or(0.0);
    let obv_val = obv[last].unwrap_or(0.0);

    match (macd_line, signal, rsi_val, adx_val) {
        (Some(m), Some(s), Some(r), Some(a)) => Some(vec![
            m,
            s,
            m - s,
            r,
            a,
            atr_norm,
            lr1,
            lr5,
            lr21,
            v21,
            obv_val,
            bb.unwrap_or(0.5),
            sk.unwrap_or(50.0),
        ]),
        _ => None,
    }
}

fn assessment(model: &Model, features: &[f64]) -> MlAssessment {
    MlAssessment {
        bullish: model.predict(features),
        confidence: model.confidence(features),
        accuracy: model.accuracy,
        net_edge: model.net_edge,
        samples: model.samples,
    }
}

pub fn predict_next(
    data: &PriceData,
    symbol: &str,
    range: &str,
    interval: &str,
    repo: Option<&dyn PriceRepository>,
) -> Option<MlAssessment> {
    if let Some(repo) = repo {
        if let Ok(Some(json)) =
            repo.load_model_json(symbol, range, interval, data.closes.len(), FEATURE_VERSION)
        {
            if let Ok(model) = serde_json::from_str::<Model>(&json) {
                if model.weights.len() == FEATURE_COUNT {
                    let feats = latest_features(data)?;
                    return Some(assessment(&model, &feats));
                }
            }
        }
    }

    let dataset = build_dataset(data);
    if dataset.features.len() < MIN_TRAIN_SAMPLES {
        return None;
    }
    let model = train(&dataset);

    if let Some(repo) = repo {
        if let Ok(json) = serde_json::to_string(&model) {
            let _ = repo.save_model_json(
                symbol,
                range,
                interval,
                data.closes.len(),
                FEATURE_VERSION,
                &json,
            );
        }
    }

    let feats = latest_features(data)?;
    Some(assessment(&model, &feats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::PriceData;

    fn make_price_data(n: usize) -> PriceData {
        PriceData {
            timestamps: (0..n).map(|i| i as i64).collect(),
            closes: (0..n)
                .map(|i| 100.0 + (i as f64).sin() * 5.0 + i as f64 * 0.05)
                .collect(),
            highs: (0..n)
                .map(|i| 100.0 + (i as f64).sin() * 5.0 + i as f64 * 0.05 + 1.0)
                .collect(),
            lows: (0..n)
                .map(|i| 100.0 + (i as f64).sin() * 5.0 + i as f64 * 0.05 - 1.0)
                .collect(),
            volume: vec![1000; n],
        }
    }

    #[test]
    fn test_normalization_uses_train_split_only() {
        let features: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64]).collect();
        let labels = vec![0.0; 10];
        let dataset = Dataset {
            features,
            labels,
            returns: vec![0.0; 10],
            timestamps: vec![],
        };
        let model = train(&dataset);
        // Train split is 8 samples (0..7); mean = 3.5, not 4.5 from full dataset
        assert!((model.feature_mean[0] - 3.5).abs() < 1e-10);
    }

    #[test]
    fn test_build_dataset_feature_count() {
        let data = make_price_data(100);
        let dataset = build_dataset(&data);
        assert!(!dataset.features.is_empty());
        assert_eq!(dataset.features[0].len(), FEATURE_COUNT);
        assert_eq!(dataset.labels.len(), dataset.features.len());
    }

    #[test]
    fn test_build_dataset_labels_up_when_close_rises() {
        let n = 100;
        let data = PriceData {
            timestamps: (0..n).map(|i| i as i64).collect(),
            closes: (0..n).map(|i| 100.0 + i as f64).collect(),
            highs: (0..n).map(|i| 100.0 + i as f64 + 1.0).collect(),
            lows: (0..n).map(|i| 100.0 + i as f64 - 1.0).collect(),
            volume: vec![1000; n],
        };
        let dataset = build_dataset(&data);
        assert!(!dataset.labels.is_empty());
        assert!(dataset.labels.iter().all(|&l| l == 1.0));
    }

    #[test]
    fn test_latest_features_returns_thirteen_features() {
        let data = make_price_data(100);
        let feats = latest_features(&data).expect("enough data for features");
        assert_eq!(feats.len(), FEATURE_COUNT);
    }

    #[test]
    fn test_train_returns_model_with_matching_weights() {
        let data = make_price_data(100);
        let dataset = build_dataset(&data);
        let model = train(&dataset);
        assert_eq!(model.weights.len(), FEATURE_COUNT);
        assert_eq!(model.feature_mean.len(), FEATURE_COUNT);
        assert_eq!(model.feature_std.len(), FEATURE_COUNT);
    }

    fn step_dataset(return_size: f64) -> Dataset {
        let n = 60;
        Dataset {
            features: (0..n).map(|i| vec![i as f64]).collect(),
            labels: (0..n).map(|i| if i >= n / 2 { 1.0 } else { 0.0 }).collect(),
            returns: (0..n)
                .map(|i| {
                    if i >= n / 2 {
                        return_size
                    } else {
                        -return_size
                    }
                })
                .collect(),
            timestamps: (0..n as i64).collect(),
        }
    }

    #[test]
    fn test_walk_forward_scores_cost_aware_edge() {
        let with_edge = train(&step_dataset(0.01));
        assert!(with_edge.samples > 0);
        assert!(with_edge.accuracy >= 0.5);
        assert_eq!(with_edge.net_edge, with_edge.accuracy);

        let below_cost = train(&step_dataset(0.000001));
        assert_eq!(below_cost.net_edge, 0.0);
    }
}
