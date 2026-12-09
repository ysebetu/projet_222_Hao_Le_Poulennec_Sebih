# data/universe.py
# ─────────────────────────────────────────────────────────────────────────────
# Univers investissable à partir de la composition RÉELLE du CAC 40 à chaque
# fin de mois (data/cac40_composition_mensuelle.csv, voir cac40_history.py).
# Règle : pendant le mois M, on n'utilise que les membres de l'indice à la fin
# du mois M-1. C'est une information connue au moment de la décision.
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
from data.cac40_history import COMPO_PATH
_compo = pd.read_csv(COMPO_PATH, parse_dates=["fin_de_mois"])
_snap = pd.crosstab(_compo["fin_de_mois"].dt.to_period("M"), _compo["societe"]).astype(bool)


def investable_mask(index: pd.DatetimeIndex, columns) -> pd.DataFrame:
    """Booléen (dates × sociétés) : membre du CAC 40 à la fin du mois précédent."""
    prev_month = index.to_period("M") - 1
    m = _snap.reindex(prev_month).reindex(columns=list(columns)).fillna(False).astype(bool)
    m.index = index
    return m


def coverage(prices: pd.DataFrame) -> pd.Series:
    """Part des membres de l'indice pour lesquels on dispose d'un prix, par fin de mois."""
    names = _snap.columns
    has = prices.reindex(columns=names).notna()
    month_end = has.groupby(has.index.to_period("M")).tail(1)
    month_end.index = month_end.index.to_period("M")
    snap = _snap.reindex(month_end.index)
    n = snap.sum(axis=1).astype(float)
    return ((month_end & snap).sum(axis=1) / n.where(n > 0)).dropna()
