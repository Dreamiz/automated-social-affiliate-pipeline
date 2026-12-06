"""Classify channel reach relative to channels of the same category."""

from collections import defaultdict

import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler


def classify_channels(rows):
    """Return channel_id -> status using quantile pseudo-labels and GaussianNB."""
    groups = defaultdict(list)
    for row in rows:
        views = int(row.get("views") or 0)
        subs = int(row.get("subscribers") or 0)
        category = str(row.get("category") or "").strip().lower()
        if category and views > 0 and subs > 0:
            groups[category].append((str(row["channel_id"]), views, subs))

    result = {}
    for group in groups.values():
        n = len(group)
        third = n // 3
        if n < 6 or third < 2:
            continue
        features = np.asarray([[views, subs] for _, views, subs in group], dtype=float)
        scaled = StandardScaler().fit_transform(features)
        predictions = []
        for column in (0, 1):
            ranked = np.argsort(features[:, column], kind="stable")
            labelled_indices = np.concatenate((ranked[:third], ranked[-third:]))
            labels = np.array([0] * third + [1] * third)
            model = GaussianNB().fit(scaled[labelled_indices], labels)
            predictions.append(model.predict(scaled))
        for index, (channel_id, _, _) in enumerate(group):
            high_view = bool(predictions[0][index])
            high_sub = bool(predictions[1][index])
            result[channel_id] = (
                "Viral" if high_view and high_sub else
                "Trend" if high_view else
                "Developing" if high_sub else "NotViral"
            )
    return result
