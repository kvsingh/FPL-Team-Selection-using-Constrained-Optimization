"""Exponential decay utilities for points DataFrame.

This module provides a function to compute an exponentially decayed sum across gameweek
columns for each player (row) in a pandas DataFrame.

Assumptions based on user input:
- DataFrame `points` has shape (n_players, n_gameweeks).
- Columns are ordered oldest -> newest (left -> right).
- Recent gameweeks should be weighted more heavily.
- Default decay parameter is halflife (in gameweeks), default 4.

The weight for a column at index t (0-based, leftmost oldest) is
    weight_t = 0.5 ** ((m-1 - t) / halflife)
so the newest column (t = m-1) has weight 1.0.

The function treats missing values as zero by default.
"""
from typing import Optional

import numpy as np
import pandas as pd


def exp_decay_points(points: pd.DataFrame, halflife: float = 4.0, fillna: float = 0.0) -> pd.Series:
    """Compute an exponentially decayed sum of points for each player.

    Parameters
    - points: pd.DataFrame
        Rows are players, columns are gameweeks ordered oldest->newest (left->right).
    - halflife: float
        Halflife in gameweeks. Smaller values make the decay faster. Default 4.0.
    - fillna: float
        Value to use for NaNs in the DataFrame before weighting (default 0.0).

    Returns
    - pd.Series
        Index matches points.index; values are the weighted sum across columns.

    Example
    >>> import pandas as pd
    >>> df = pd.DataFrame([[1,2,3],[0,5,0]], index=['a','b'])
    >>> exp_decay_points(df, halflife=1.0)
    a    4.25
    b    2.50
    Name: exp_decay, dtype: float64

    """
    if not isinstance(points, pd.DataFrame):
        raise TypeError("points must be a pandas DataFrame")

    if points.shape[1] == 0:
        # No gameweeks: return zeros for each player
        return pd.Series(0.0, index=points.index, name="exp_decay")

    if halflife <= 0:
        raise ValueError("halflife must be positive")

    m = points.shape[1]
    # indices 0..m-1 for columns; newest is m-1
    idxs = np.arange(m)
    # distance from newest: 0 for newest, increasing for older columns
    deltas = (m - 1) - idxs
    weights = 0.5 ** (deltas / float(halflife))

    # align weights with columns; multiplication broadcasts along columns
    weighted = points.fillna(fillna) * weights
    result = weighted.sum(axis=1)
    result = pd.Series(result, index=points.index, name="exp_decay")
    return result
