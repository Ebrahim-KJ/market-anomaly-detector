from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    test_year: int
    train_idx: np.ndarray
    test_idx: np.ndarray


def walk_forward_years(index: pd.DatetimeIndex, first_test_year: int, horizon: int = 21,
                       last_test_year: int | None = None) -> list[Fold]:
    """Expanding-window folds, one test year each.

    Training rows end `horizon` trading days before the test year starts, so no
    training label (which looks `horizon` days ahead) overlaps the test period.
    """
    years = index.year
    last = last_test_year or int(years.max())
    folds = []
    pos = np.arange(index.size)
    for y in range(first_test_year, last + 1):
        test = pos[years == y]
        if test.size == 0:
            continue
        cutoff = test[0] - horizon
        train = pos[:max(cutoff, 0)]
        folds.append(Fold(y, train, test))
    return folds


def leaky_shuffled_folds(n: int, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Plain shuffled K-fold. Here only to measure how much it flatters the model."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    parts = np.array_split(perm, k)
    return [(np.sort(np.concatenate(parts[:i] + parts[i + 1:])), np.sort(parts[i])) for i in range(k)]
