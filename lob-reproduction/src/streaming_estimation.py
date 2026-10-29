"""Two-pass pooled OLS/HAC with memory bounded by a stock/day design matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .design_matrix import STATE_VARIABLES
from .estimation import OLSResult
from .variables import SLOPE_VARIABLES


def system_blocks(data: pd.DataFrame, lags: int = 5):
    """Yield two shared designs covering all six equations of paper (5).

    Invalid rows remain in place until AFTER shifting, so missing 20-level
    snapshots cannot make formerly distant trades become adjacent observations.
    """
    groups = ["symbol", "date"] + (["session"] if "session" in data else [])
    grouped = data.groupby(groups, sort=False)
    features = {
        f"{name}_lag{lag}": grouped[name].shift(lag)
        for name in STATE_VARIABLES for lag in range(1, lags + 1)
    }
    lagged = pd.DataFrame(features, index=data.index)
    base_keep = np.isfinite(lagged.to_numpy()).all(axis=1)
    if "book_valid" in data:
        base_keep &= data["book_valid"].to_numpy(dtype=bool)
    targets = ["return", *SLOPE_VARIABLES]
    contemporaneous = lagged.copy()
    # Match the column order of build_equation_matrix for direct equivalence tests.
    contemporaneous.insert(lags, "trade_direction_lag0", data["trade_direction"])
    keep = base_keep & np.isfinite(data[targets].to_numpy()).all(axis=1)
    X = contemporaneous.loc[keep]
    Y = data.loc[keep, targets]
    yield "contemporaneous", X, Y, _continuous_run_ids(data.loc[keep])
    keep = base_keep & np.isfinite(data["trade_direction"].to_numpy())
    X = lagged.loc[keep]
    Y = data.loc[keep, ["trade_direction"]]
    yield "direction", X, Y, _continuous_run_ids(data.loc[keep])


def _continuous_run_ids(data: pd.DataFrame) -> np.ndarray:
    if data.empty:
        return np.array([], dtype=np.int64)
    group_columns = ["symbol", "date"] + (["session"] if "session" in data else [])
    breaks = data["trade_seq"].diff().ne(1)
    for col in group_columns:
        breaks |= data[col].ne(data[col].shift())
    return breaks.cumsum().to_numpy(dtype=np.int64)


class StreamingOLS:
    """Store only the small QR factor, then re-read chunks for HAC scores.

    Several equations sharing a design use a multiresponse QR. Columns are
    rescaled before the final solve; no ill-conditioned X'X inverse is used.
    HAC scores reset at each update (a full stock/day), and at session/gap breaks.
    """

    def __init__(self, bandwidth: int = 5):
        if bandwidth < 0:
            raise ValueError("HAC bandwidth must be nonnegative")
        self.bandwidth = bandwidth
        self.names: list[str] = []
        self.targets: list[str] = []
        self.r = None
        self.nobs = 0
        self.sum_squares = None
        self.sum_y = None
        self.sum_y_squared = None
        self.beta = None
        self.meat = None
        self.sse = None
        self.hac_nobs = 0

    def update_ols(self, X: pd.DataFrame, Y: pd.DataFrame) -> None:
        if len(X) == 0:
            return
        names = ["const", *X.columns]
        targets = list(Y.columns)
        if self.names and (names != self.names or targets != self.targets):
            raise ValueError("Feature/target columns changed between chunks")
        self.names, self.targets = names, targets
        x = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
        y = Y.to_numpy(dtype=float)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Streaming OLS inputs must be finite")
        augmented = np.column_stack([x, y])
        # TSQR preserves a stable least-squares problem independent of chunk sizes.
        current_r = np.linalg.qr(augmented, mode="r")
        self.r = current_r if self.r is None else np.linalg.qr(
            np.vstack([self.r, current_r]), mode="r"
        )
        sx = np.einsum("ij,ij->j", x, x)
        sy = y.sum(axis=0)
        syy = np.einsum("ij,ij->j", y, y)
        if self.sum_squares is None:
            self.sum_squares, self.sum_y, self.sum_y_squared = sx, sy, syy
        else:
            self.sum_squares += sx
            self.sum_y += sy
            self.sum_y_squared += syy
        self.nobs += len(X)

    def solve(self) -> None:
        p = len(self.names)
        if self.nobs <= p:
            raise ValueError(f"Insufficient observations: {self.nobs} for {p} parameters")
        self.scales = np.sqrt(self.sum_squares / self.nobs)
        self.scales[self.scales == 0] = 1.0
        r_x = self.r[:p, :p] / self.scales[None, :]
        r_y = self.r[:p, p:]
        self.beta_scaled, _, self.rank, singular = np.linalg.lstsq(r_x, r_y, rcond=None)
        if self.rank != p:
            raise ValueError(f"Rank-deficient streaming design: {self.rank}/{p}")
        self.condition_number = float(singular[0] / singular[-1])
        self.beta = self.beta_scaled / self.scales[:, None]
        inverse_r = np.linalg.solve(r_x, np.eye(p))
        self.bread_scaled = inverse_r @ inverse_r.T
        self.meat = np.zeros((len(self.targets), p, p))
        self.sse = np.zeros(len(self.targets))

    def update_hac(self, X: pd.DataFrame, Y: pd.DataFrame, runs: np.ndarray) -> None:
        if len(X) == 0:
            return
        if list(X.columns) != self.names[1:] or list(Y.columns) != self.targets:
            raise ValueError("HAC design differs from fitted OLS design")
        x = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
        y = Y.to_numpy(dtype=float)
        residual = y - x @ self.beta
        self.sse += np.einsum("ij,ij->j", residual, residual)
        x /= self.scales
        boundaries = np.r_[0, np.flatnonzero(runs[1:] != runs[:-1]) + 1, len(X)]
        for j in range(len(self.targets)):
            scores = x * residual[:, j, None]
            # Bartlett HAC equals the Gram matrix of zero-padded rolling score
            # sums, divided by B+1. A pair distance l occurs in B+1-l windows.
            # This replaces B cross-products with one per continuous run and
            # uses direct short sums (no long-prefix cancellation). Padding at
            # BOTH edges preserves the diagonal, even for runs shorter than B.
            width = self.bandwidth + 1
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                run = scores[start:end]
                rolling = np.zeros((len(run) + self.bandwidth, x.shape[1]))
                for offset in range(width):
                    rolling[offset:offset + len(run)] += run
                self.meat[j] += (rolling.T @ rolling) / width
        self.hac_nobs += len(X)

    def results(self, symbol: str) -> dict[str, OLSResult]:
        if self.hac_nobs != self.nobs:
            raise ValueError(f"OLS/HAC row mismatch: {self.nobs} != {self.hac_nobs}")
        p = len(self.names)
        result = {}
        for j, target in enumerate(self.targets):
            covariance = self.bread_scaled @ self.meat[j] @ self.bread_scaled
            covariance /= self.scales[:, None] * self.scales[None, :]
            covariance *= self.nobs / (self.nobs - p)
            covariance = (covariance + covariance.T) / 2.0
            se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
            t = np.divide(self.beta[:, j], se, out=np.full(p, np.nan), where=se > 0)
            tss = self.sum_y_squared[j] - self.sum_y[j] ** 2 / self.nobs
            result[target] = OLSResult(
                equation=target, symbol=symbol,
                params=pd.Series(self.beta[:, j], index=self.names, name="coefficient"),
                covariance=pd.DataFrame(covariance, index=self.names, columns=self.names),
                standard_errors=pd.Series(se, index=self.names),
                t_values=pd.Series(t, index=self.names),
                p_values=pd.Series(2 * stats.norm.sf(np.abs(t)), index=self.names),
                fitted_values=pd.Series(dtype=float), residuals=pd.Series(dtype=float),
                nobs=self.nobs, r_squared=float(1 - self.sse[j] / tss) if tss > 0 else np.nan,
                hac_bandwidth=self.bandwidth,
            )
        return result
