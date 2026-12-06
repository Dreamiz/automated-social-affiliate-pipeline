"""Gaussian Naive Bayes channel status without GPU-worker dependencies."""

from collections import defaultdict
from math import log, pi
from statistics import mean, pvariance


def _predict_binary(features, column):
    """Fit on the lower/upper thirds and predict a binary reach label."""
    n = len(features)
    third = n // 3
    ranked = sorted(range(n), key=lambda index: (features[index][column], index))
    training = [(index, 0) for index in ranked[:third]]
    training += [(index, 1) for index in ranked[-third:]]
    maximum_variance = max(pvariance(values) for values in zip(*features))
    smoothing = max(maximum_variance * 1e-9, 1e-12)
    parameters = {}
    for label in (0, 1):
        examples = [features[index] for index, target in training if target == label]
        parameters[label] = [
            (mean(values), pvariance(values) + smoothing)
            for values in zip(*examples)
        ]

    def score(example, label):
        return sum(
            -0.5 * (log(2 * pi * variance) + (value - center) ** 2 / variance)
            for value, (center, variance) in zip(example, parameters[label])
        )

    return [int(score(example, 1) > score(example, 0)) for example in features]


def classify_channels(rows):
    """Return channel_id -> status relative to the same channel category."""
    groups = defaultdict(list)
    for row in rows:
        views = int(row.get("views") or 0)
        subs = int(row.get("subscribers") or 0)
        category = str(row.get("category") or "").strip().lower()
        if category and views > 0 and subs > 0:
            groups[category].append((str(row["channel_id"]), views, subs))

    result = {}
    for group in groups.values():
        if len(group) < 6:
            continue
        features = [(float(views), float(subs)) for _, views, subs in group]
        view_labels = _predict_binary(features, 0)
        sub_labels = _predict_binary(features, 1)
        for index, (channel_id, _, _) in enumerate(group):
            high_view = bool(view_labels[index])
            high_sub = bool(sub_labels[index])
            result[channel_id] = (
                "Viral" if high_view and high_sub else
                "Trend" if high_view else
                "Developing" if high_sub else "NotViral"
            )
    return result
