"""Season-held-out UCL high-scoring-match modeling (challenge goal).

Run after collecting all 13 seasons: python model.py
No test-set evaluation occurs until train/validation choices are fixed.

Authors: Rodrigo Li and Larry Zhang
Course: CSE 163, Autumn 2026
Section: AC (Rodrigo Li)
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from eda import add_prematch_form


ROOT = Path(__file__).resolve().parent
FEATURES = ['home_gf_prior', 'home_ga_prior', 'away_gf_prior',
            'away_ga_prior', 'stage']
NUMERIC = FEATURES[:-1]


def get_partitions(frame: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Split frame into chronological train, validation and test sets.

        Return three season-disjoint DataFrames; reject missing partitions."""
    earlier = frame[frame['season'] <= '2019-20']
    validation = frame[(frame['season'] >= '2020-21') &
                       (frame['season'] <= '2021-22')]
    test = frame[frame['season'] >= '2022-23']
    if min(len(earlier), len(validation), len(test)) == 0:
        raise ValueError('Need 2011/12-2023/24 data; run '
                         'collect_openfootball.py first')
    return earlier, validation, test


def make_estimator(name: str, parameter: float | int | None) -> Pipeline:
    """Construct a pipeline for model name and its hyperparameter.

        Use parameter as logistic C or forest max depth; return a
        preprocessing-plus-classifier Pipeline, or reject unknown names."""
    preprocess = ColumnTransformer([
        ('num', StandardScaler(), NUMERIC),
        ('stage', OneHotEncoder(handle_unknown='ignore'), ['stage'])
    ])
    if name == 'logistic':
        classifier = LogisticRegression(C=parameter, max_iter=2000,
                                        random_state=163)
    elif name == 'forest':
        classifier = RandomForestClassifier(n_estimators=200,
                                            max_depth=parameter,
                                            min_samples_leaf=3,
                                            random_state=163,
                                            n_jobs=1)
    else:
        raise ValueError('Unknown model')
    return Pipeline([('preprocess', preprocess), ('model', classifier)])


def classification_metrics(actual: pd.Series, predicted: np.ndarray,
                           probabilities: np.ndarray) -> dict[str, Any]:
    """Score binary fixture predictions with class 1 denoting 3+ goals."""
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        'accuracy': float(accuracy_score(actual, predicted)),
        'precision': float(precision_score(actual, predicted,
                                           zero_division=0)),
        'recall': float(recall_score(actual, predicted, zero_division=0)),
        'f1': float(f1_score(actual, predicted, zero_division=0)),
        'roc_auc': (float(roc_auc_score(actual, probabilities))
                    if actual.nunique() == 2 else None),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'specificity': float(tn / (tn + fp)) if tn + fp else None,
        'predicted_high': int(tp + fp),
        'predicted_lower': int(tn + fn),
        'predicted_high_share': float((tp + fp) / len(actual)),
    }


def scores(fitted: Pipeline, data: pd.DataFrame) -> dict[str, Any]:
    """Evaluate a fitted classifier on the supplied labeled fixtures."""
    return classification_metrics(data['high_scoring'],
                                  fitted.predict(data[FEATURES]),
                                  fitted.predict_proba(data[FEATURES])[:, 1])


def training_form_summary(train: pd.DataFrame) -> pd.DataFrame:
    """Describe prior form by eventual outcome in training fixtures only."""
    rows = []
    for outcome, group in train.groupby('high_scoring'):
        for feature in NUMERIC:
            values = group[feature]
            rows.append({'high_scoring': int(outcome), 'feature': feature,
                         'n': len(values), 'mean': values.mean(),
                         'q1': values.quantile(.25), 'median': values.median(),
                         'q3': values.quantile(.75)})
    return pd.DataFrame(rows)


def run_model() -> dict[str, Any]:
    """Select a model on validation seasons and evaluate it on test.

        Read match data, save outputs/model_metrics.json and return
        selection details, validation results and held-out metrics."""
    path = ROOT / 'data/matches_2011_2024.csv'
    if not path.exists():
        raise FileNotFoundError('Run collect_openfootball.py before model.py')
    data = pd.read_csv(path)
    features = add_prematch_form(data)
    features = features.dropna(subset=NUMERIC).copy()
    train, valid, test = get_partitions(features)
    choices = [('logistic', 0.1), ('logistic', 1.0),
               ('logistic', 10.0), ('forest', 4),
               ('forest', 8), ('forest', None)]
    best = None
    best_f1 = -1.0
    validations = []
    for name, parameter in choices:
        estimator = make_estimator(name, parameter)
        estimator.fit(train[FEATURES], train['high_scoring'])
        measures = scores(estimator, valid)
        validations.append({'model': name, 'parameter': parameter,
                            **measures})
        if measures['f1'] > best_f1:
            best_f1 = measures['f1']
            best = (name, parameter)
    name, parameter = best
    combined = pd.concat([train, valid], ignore_index=True)
    fitted = make_estimator(name, parameter)
    fitted.fit(combined[FEATURES], combined['high_scoring'])
    predicted = fitted.predict(test[FEATURES])
    probability = fitted.predict_proba(test[FEATURES])[:, 1]
    test_scores = classification_metrics(test['high_scoring'], predicted,
                                         probability)
    baseline_class = int(combined['high_scoring'].mean() >= 0.5)
    baseline = np.full(len(test), baseline_class)
    baseline_scores = classification_metrics(test['high_scoring'], baseline,
                                             baseline)
    test_scores['baseline_majority_accuracy'] = baseline_scores['accuracy']
    test_scores['baseline_majority_f1'] = baseline_scores['f1']
    result = {'selected': {'name': name, 'parameter': parameter},
              'validation_results': validations, 'test_results': test_scores,
              'baseline_class': baseline_class,
              'baseline_results': baseline_scores,
              'sample_sizes': {'train': len(train), 'validation': len(valid),
                               'test': len(test)}}
    out = ROOT / 'outputs/model_metrics.json'
    out.parent.mkdir(exist_ok=True)
    columns = ['season', 'date', 'home_team', 'away_team', 'high_scoring']
    predictions = test[columns].assign(predicted_high=predicted,
                                       probability_high=probability,
                                       baseline_high=baseline)
    predictions.to_csv(out.parent / 'test_predictions.csv', index=False)
    training_form_summary(train).to_csv(
        out.parent / 'training_form_by_outcome.csv', index=False)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    """Run the multi-season machine-learning evaluation."""
    run_model()


if __name__ == '__main__':
    main()
