# models/vol_target.py
# ─────────────────────────────────────────────────────────────────────────────
# Ciblage de volatilité par le VIX . Chaque jour, le VIX (volatilité implicite du marché actions
# américain, cours de la veille car il clôture après Paris) est comparé à son
# niveau « normal » = médiane de tous les VIX passés (fenêtre croissante, donc
# connue à la date t) :
#   exposition = min(1, VIX normal / VIX du jour)
# Marché calme → 100 % investi ; VIX élevé → exposition réduite, le reste est
# rémunéré au taux sans risque (2 % par an, config.py). Pas d'effet de levier.
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd


def vol_target_exposure(vix: pd.Series) -> pd.Series:
    normal = vix.expanding(min_periods=250).median()
    return (normal / vix).clip(upper=1.0).fillna(1.0)
