"""Bushart and Rossow, "Padding Ain't Enough" (FOCI 2020): k-NN over DNS Sequences.

Ported from the official Rust implementation
(github.com/jonasbb/padding-aint-enough, crate ``sequences``).  A trace becomes
a sequence of tokens built from the responses only: ``Size(n)`` for each
response, with ``n`` its quantised size, and ``Gap(g)`` before it, with
``g = floor(log2(ms since the previous response))``; gaps of a millisecond or
less are dropped.  Sequences are compared with a Damerau-Levenshtein distance
whose costs are the paper's tuned ones, and a trace takes the plurality label
of its k nearest training sequences.

One deviation: the original quantises sizes in blocks of 468 bytes, which
presupposes EDNS(0) padding.  Our traces are mostly unpadded, so sizes go into
quantile buckets fitted on the training responses instead.

Tokens are int64: ``Size(n)`` is ``n >= 1`` and ``Gap(g)`` is ``-(g + 1)``, so
that the distance compiles with numba.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np
from numba import njit, prange

from fold.data import RESPONSE_ROLES, fit_size_vocab

# "Phase 2 optimization" costs of sequences/src/constants.rs, the ones behind
# the paper's results.
SIZE_INSERT_COST = 12
GAP_INSERT_COST_MULTIPLIER = 1
SIZE_SUBSTITUTE_COST_DIVIDER = 4
GAP_SUBSTITUTE_COST_MULTIPLIER = 3
SWAP_COST = 3


def _gap(elapsed_ms: float):
    """``load_sequence::gap_size`` in its log2 mode; None for a dropped gap."""
    if elapsed_ms <= 1.0:
        return None
    out = math.ceil(elapsed_ms) - 1
    g = int(math.floor(math.log2(out))) if out >= 1 else 0
    return g or None


def sequence(trace, edges: np.ndarray, roles=RESPONSE_ROLES) -> np.ndarray:
    tokens, last = [], None
    for t, size, role in trace:
        if int(role) not in roles:
            continue
        if last is not None:
            g = _gap((t - last) * 1000.0)
            if g is not None:
                tokens.append(-(g + 1))
        tokens.append(int(np.digitize(size, edges)) + 1)
        last = t
    return np.asarray(tokens, dtype=np.int64)


@njit(cache=True)
def _insert(tok):
    return SIZE_INSERT_COST if tok >= 0 else (-tok - 1) * GAP_INSERT_COST_MULTIPLIER


@njit(cache=True)
def _substitute(a, b):
    if a == b:
        return 0
    if a >= 0 and b >= 0:
        return (_insert(a) + _insert(b)) // SIZE_SUBSTITUTE_COST_DIVIDER
    if a < 0 and b < 0:
        return abs(a - b) * GAP_SUBSTITUTE_COST_MULTIPLIER
    return _insert(a) + _insert(b)


@njit(cache=True)
def distance(a, b):
    """``Sequence::distance_with_limit`` without its early exits, which only
    save time.  Insertion and deletion cost the same, so it is symmetric."""
    n, m = a.shape[0], b.shape[0]
    before = np.zeros(m + 1, dtype=np.int64)
    prev = np.zeros(m + 1, dtype=np.int64)
    for j in range(m):
        prev[j + 1] = prev[j] + _insert(b[j])
    if n == 0:
        return prev[m]
    cur = np.zeros(m + 1, dtype=np.int64)
    for i in range(n):
        cur[0] = prev[0] + _insert(a[i])
        for j in range(m):
            best = min(prev[j + 1] + _insert(a[i]), cur[j] + _insert(b[j]),
                       prev[j] + _substitute(a[i], b[j]))
            if i > 0 and j > 0 and a[i] == b[j - 1] and a[i - 1] == b[j]:
                best = min(best, before[j - 1] + (0 if a[i] == b[j] else SWAP_COST))
            cur[j + 1] = best
        before, prev, cur = prev, cur, before
    return prev[m]


@njit(parallel=True, cache=True)
def _matrix(xs, x_off, ys, y_off):
    out = np.zeros((x_off.shape[0] - 1, y_off.shape[0] - 1), dtype=np.int64)
    for i in prange(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = distance(xs[x_off[i]:x_off[i + 1]], ys[y_off[j]:y_off[j + 1]])
    return out


def _packed(seqs: Sequence[np.ndarray]):
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
    return np.concatenate(seqs).astype(np.int64) if len(seqs) else np.empty(0, np.int64), offsets


class DnsSequence:
    """k-NN with k = 1, as in the paper.

    :meth:`predict` returns the label and the length-normalised distance to
    the closest neighbour; the open world thresholds that distance, which is
    the paper's own rejection mechanism.
    """

    def __init__(self, num_classes: int, k: int = 1, n_buckets: int = 32,
                 roles=RESPONSE_ROLES):
        self.num_classes, self.k, self.n_buckets, self.roles = num_classes, k, n_buckets, roles

    def _sequences(self, traces) -> List[np.ndarray]:
        return [sequence(t, self.edges, self.roles) for t in traces]

    def fit(self, traces, labels) -> "DnsSequence":
        self.edges = fit_size_vocab(
            [[p for p in t if int(p[2]) in self.roles] for t in traces], self.n_buckets)
        self.train = self._sequences(traces)
        self.labels = np.asarray(labels)
        return self

    def distances(self, traces):
        seqs = self._sequences(traces)
        d = _matrix(*_packed(seqs), *_packed(self.train))
        lengths = np.array([len(s) for s in seqs])[:, None]
        norm = d / np.maximum(np.maximum(lengths, [len(s) for s in self.train]), 1)
        return d, norm

    def predict(self, traces):
        d, norm = self.distances(traces)
        labels = np.empty(len(d), dtype=np.int64)
        best = np.empty(len(d))
        for i in range(len(d)):
            nearest = np.argsort(d[i], kind="stable")[:self.k]
            votes = {}
            for t in nearest:
                count, total = votes.get(self.labels[t], (0, 0.0))
                votes[self.labels[t]] = (count + 1, total + norm[i, t])
            # plurality, ties broken by the smaller summed distance
            labels[i] = max(votes, key=lambda c: (votes[c][0], -votes[c][1]))
            best[i] = norm[i, nearest].min()
        return labels, best

    def predict_proba(self, traces):
        labels, best = self.predict(traces)
        probs = np.zeros((len(labels), self.num_classes), dtype=np.float32)
        probs[np.arange(len(labels)), labels] = 1.0
        return probs, best

    def threshold(self, traces, labels, percentile: float = 90.0) -> float:
        """The open-world cut, from validation only: the 90th percentile of each
        validation trace's distance to its closest training trace of the same
        website.  Genuine matches mostly fall under it; background has no
        match to be close to."""
        d, norm = self.distances(traces)
        same = []
        for i, y in enumerate(labels):
            idx = np.flatnonzero(self.labels == y)
            if idx.size:
                same.append(norm[i, idx[np.argmin(d[i, idx])]])
        return float(np.percentile(same, percentile)) if same else 1.0
