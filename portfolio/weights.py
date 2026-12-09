# portfolio/weights.py
# ─────────────────────────────────────────────────────────────────────────────
# Transforme un signal (dates × titres, [-1, 1]) en poids long-only cibles,
# UNIQUEMENT aux dates de rebalancement (dernier jour de bourse du mois ou du
# trimestre) :
#   1. softmax(température × score) sur les titres ayant un score ;
#   2. plafond par titre (water-filling exact, excédent redistribué) ;
#   3. pas de rebalancement si moins de 80 % des membres ont un score ;
#   4. exposition optionnelle (ciblage de volatilité), le reste en cash.
# L'équipondéré de référence est construit sur le même univers point-in-time,
# aux mêmes dates.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from config import SOFTMAX_TEMPERATURE, MAX_WEIGHT_PER_ASSET


def cap_weights(w: np.ndarray, cap: float) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    n = len(w)
    if n * cap <= 1.0:
        return np.full(n, 1.0 / n)
    out, capped = w / w.sum(), np.zeros(n, dtype=bool)
    while True:
        over = (out > cap + 1e-12) & ~capped
        if not over.any():
            return out
        capped |= over
        out = np.where(capped, cap, 0.0)
        out[~capped] = w[~capped] / w[~capped].sum() * (1.0 - cap * capped.sum())


def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Dernier jour de bourse réel de chaque mois ('M') ou trimestre ('Q')."""
    period = {"M": "M", "Q": "Q"}[freq]
    last = pd.Series(index, index=index).groupby(index.to_period(period)).last()
    return pd.DatetimeIndex(last.to_numpy())


class PortfolioConstructor:

    def __init__(self, freq: str, temperature=SOFTMAX_TEMPERATURE, cap=MAX_WEIGHT_PER_ASSET):
        self.freq, self.T, self.cap = freq, temperature, cap

    def compute_weights(self, signal: pd.DataFrame, exposure: pd.Series | None = None,
                        universe: pd.DataFrame | None = None, min_coverage: float = 0.8) -> pd.DataFrame:
        """universe : membres investissables (dates × sociétés). Si moins de `min_coverage`
        d'entre eux ont un score, on ne rebalance pas (on garde le portefeuille précédent)."""
        rebal = rebalance_dates(signal.index, self.freq)
        expo = pd.Series(1.0, index=rebal) if exposure is None else exposure.reindex(rebal).fillna(1.0)
        rows = {}
        for d in rebal:
            row = signal.loc[d].dropna()
            n_univ = int(universe.loc[d].sum()) if universe is not None else len(row)
            if len(row) < 2 or len(row) < min_coverage * n_univ:
                continue                                   # trop peu de scores : pas de rebalancement
            z = self.T * row.to_numpy()
            w = pd.Series(np.exp(z - z.max()), index=row.index)
            w /= w.sum()
            w = pd.Series(cap_weights(w.clip(lower=1e-12).to_numpy(), self.cap), index=row.index)
            rows[d] = w * expo.loc[d]
        out = pd.DataFrame(rows).T.reindex(columns=signal.columns).fillna(0.0)
        out.index.name = "date"
        return out

    @staticmethod
    def equal_weight(available: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        a = available.reindex(dates, fill_value=False).astype(float)
        return a.div(a.sum(axis=1), axis=0).fillna(0.0)
