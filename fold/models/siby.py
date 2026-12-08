"""Siby et al. (NDSS 2020): a random forest over n-grams of the packet sequence.

Each trace becomes a bag of uni- and bi-grams of two token streams: the packet
size signed by direction (negative for responses), as in the original on DoH,
and the packet role.  The role stream has no counterpart in DoH; it is kept
separate from the sizes so that the vocabulary stays small with a few dozen
traces per website.  Tri-grams are left out, as the original found them not
worth their cost.
"""
from __future__ import annotations

from typing import List

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from fold.data import QUERY_ROLES
from fold.models.forest import RandomForest


def ngram_tokens(trace) -> List[str]:
    sizes = [int(size) if int(role) in QUERY_ROLES else -int(size) for _, size, role in trace]
    roles = [int(role) for _, _, role in trace]
    return ([f"s1:{s}" for s in sizes] + [f"s2:{a}_{b}" for a, b in zip(sizes, sizes[1:])]
            + [f"r1:{r}" for r in roles] + [f"r2:{a}_{b}" for a, b in zip(roles, roles[1:])])


class Siby:
    """Vocabulary fitted on the training traces only; an n-gram must appear in
    at least two of them, which drops the noise of single traces."""

    def __init__(self, num_classes: int, seed: int = 42, min_df: int = 2):
        self.vectorizer = CountVectorizer(analyzer=ngram_tokens, min_df=min_df)
        self.forest = RandomForest(num_classes, seed)

    def fit(self, traces, labels) -> "Siby":
        self.forest.fit(self.vectorizer.fit_transform(traces), np.asarray(labels))
        return self

    def predict_proba(self, traces) -> np.ndarray:
        return self.forest.predict_proba(self.vectorizer.transform(traces))
