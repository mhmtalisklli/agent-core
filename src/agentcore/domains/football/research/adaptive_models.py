"""Fit chronological full-feature count models and optional local corrections."""

from collections.abc import Sequence
from datetime import date
from math import log
from statistics import mean
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from agentcore.domains.football.research.factor_models import Array, Fitted, Point, Stump, fit

type TimePolicy = Literal["uniform", "decay_120", "window_365"]


def measurement_matrix(model: Fitted, rows: Sequence[Point]) -> Array:
    return np.array(
        [[point.values.get(name, np.nan) for name in model.names] for point in rows],
        dtype=np.float64,
    ).reshape(len(rows), len(model.names))


def predict_many(
    model: Fitted,
    rows: Sequence[Point],
    raw: Array | None = None,
    *,
    neutral: Sequence[int] = (),
) -> Array:
    if not rows:
        return np.empty(0, dtype=np.float64)
    raw = measurement_matrix(model, rows) if raw is None else raw
    absent = np.isnan(raw)
    normalized = np.where(
        absent,
        0,
        np.clip(
            (raw - np.array(model.centers)) / np.array(model.scales),
            -5,
            5,
        ),
    )
    if neutral:
        normalized[:, list(neutral)] = 0
    league = [p.league for p in rows]
    effect = (
        model.intercept
        + model.calibration_offset
        + normalized @ np.array(model.weights)
        + absent @ np.array(model.missing)
        + np.array([model.league_offsets.get(name, 0.0) for name in league])
    )
    for name, slopes in model.league_slopes.items():
        membership = np.array([key == name for key in league], dtype=np.bool_)
        effect[membership] += normalized[membership] @ np.array(slopes)
    columns = {name: index for index, name in enumerate(model.names)}
    for stump in model.stumps:
        column = columns[stump.column]
        values = model.centers[column] if column in neutral else raw[:, column]
        effect += model.boost_share * np.where(
            absent[:, column],
            stump.absent,
            np.where(values <= stump.threshold, stump.lower, stump.upper),
        )
    offset = np.log(np.array([p.reference for p in rows]))
    return np.asarray(np.exp(np.clip(offset + effect, -5, 5)), dtype=np.float64)


def league_corrections(
    model: Fitted,
    train: Sequence[Point],
    weights: Array,
    raw: Array,
) -> dict[str, tuple[float, ...]]:
    """One shrunk contextual update on the shared model's Poisson loss."""
    normalized = np.where(
        np.isnan(raw),
        0,
        np.clip((raw - np.array(model.centers)) / np.array(model.scales), -5, 5),
    )
    mu = predict_many(model, train, raw)
    actual = np.array([p.target for p in train])
    result = {}
    for league in sorted({p.league for p in train}):
        selector = np.array([p.league == league for p in train]) & (weights > 0)
        if selector.sum() < 50:
            continue
        weight = weights[selector]
        features = normalized[selector]
        rate = mu[selector]
        # The diagonal is a damped Newton approximation. Validation must confirm this step.
        gradient = features.T @ (weight * (actual[selector] - rate))
        curvature = (features**2).T @ (weight * rate) + weights.sum() * model.penalty
        result[league] = tuple(float(value) for value in gradient / curvature)
    return result


def boost(model: Fitted, train: Sequence[Point], weights: Array, raw: Array) -> tuple[Stump, ...]:
    """Fit greedy nonlinear count-loss splits with an explicit missing leaf."""
    partitions: list[tuple[str, float, NDArray[np.int64]]] = []
    for index, name in enumerate(model.names):
        values = raw[:, index]
        present = values[np.isfinite(values) & (weights > 0)]
        if len(present) < 32:
            continue
        for boundary in np.unique(np.quantile(present, (0.25, 0.50, 0.75))):
            buckets = np.asarray(
                np.where(np.isnan(values), 2, (values > boundary).astype(int)), dtype=np.int64
            )
            if min((weights[buckets == k] > 0).sum() for k in (0, 1)) >= 16:
                partitions.append((name, float(boundary), buckets))
    if not partitions:
        return ()
    actual = np.array([p.target for p in train])
    mu = predict_many(model, train, raw)
    stumps = []
    for _ in range(10):
        residual = weights * (actual - mu)
        potential = weights * mu
        best: tuple[str, float, NDArray[np.int64], Array] | None = None
        best_gain = 0.0
        for name, threshold, buckets in partitions:
            gradient = np.bincount(buckets, residual, minlength=3)
            curvature = np.bincount(buckets, potential, minlength=3) + weights.sum() * 0.03
            gain = float(np.sum(gradient**2 / curvature))
            if gain > best_gain:
                best_gain = gain
                best = name, threshold, buckets, gradient / curvature
        if best is None:
            break
        name, threshold, buckets, effect = best
        leaves = np.clip(0.2 * effect, -0.5, 0.5)
        stumps.append(
            Stump(
                column=name,
                threshold=threshold,
                lower=float(leaves[0]),
                upper=float(leaves[1]),
                absent=float(leaves[2]),
            )
        )
        mu *= np.exp(leaves[buckets])
    return tuple(stumps)


def choose(
    train: Sequence[Point],
    train_days: Sequence[date],
    selection: Sequence[Point],
    calibration: Sequence[Point],
    category: str,
) -> tuple[Fitted, dict[str, float], str]:
    from agentcore.domains.football.daily.advanced import nll

    last = max(train_days)
    age = np.array([(last - value).days for value in train_days], dtype=np.float64)
    policies: dict[TimePolicy, Array] = {
        "uniform": np.ones(len(train)),
        "decay_120": np.exp2(-age / 120),
        "window_365": np.where(age <= 365, 1.0, 0.0),
    }
    models: dict[str, Fitted] = {}
    ranking: dict[str, float] = {}

    def score(model: Fitted, rows: Sequence[Point]) -> float:
        return mean(
            nll(r.target, float(mu), model.dispersion)
            for r, mu in zip(rows, predict_many(model, rows), strict=True)
        )

    for policy, weights in policies.items():
        if (weights > 0).sum() < 80:
            continue
        # Exclude zero-weight rows from feature support in the rolling-window candidate.
        eligible = [point for point, weight in zip(train, weights, strict=True) if weight > 0]
        model = fit(
            eligible,
            category,
            0.30,
            complete_features=True,
            importance=weights[weights > 0],
        ).model_copy(update={"time_policy": policy})
        models[policy] = model
        ranking[policy] = score(model, selection)
    best = min(models, key=ranking.__getitem__)
    base = models[best]
    weights = policies[base.time_policy]
    raw = measurement_matrix(base, train)
    slopes = league_corrections(base, train, weights, raw)
    pooled = base.model_copy(update={"league_slopes": slopes})
    models["competition_slopes"] = pooled
    ranking["competition_slopes"] = score(pooled, selection)
    best = min(models, key=ranking.__getitem__)
    base = models[best]
    stumps = boost(base, train, weights, raw)
    for label, share in (("boosted_ensemble", 0.5), ("boosted", 1.0)):
        model = base.model_copy(update={"stumps": stumps, "boost_share": share})
        models[label] = model
        ranking[label] = score(model, selection)
    best = min(models, key=ranking.__getitem__)
    base = models[best]
    # Dispersion is estimated on the training population. Selection decides if it generalizes.
    mu = predict_many(base, train, raw)
    target = np.array([point.target for point in train])
    denominator = float(weights @ (mu * mu))
    dispersion = max(0.0, float(weights @ ((mu - target) ** 2 - mu)) / denominator)
    if dispersion > 0:
        alternative = base.model_copy(update={"dispersion": dispersion})
        ranking["negative_binomial"] = score(alternative, selection)
        if ranking["negative_binomial"] < ranking[best]:
            best, base = f"{best}+negative_binomial", alternative
    expected = float(predict_many(base, calibration).sum())
    actual = sum(point.target for point in calibration)
    offset = log((actual + 1) / (expected + 1))
    model = base.model_copy(update={"calibration_offset": offset})
    return model, ranking, best
