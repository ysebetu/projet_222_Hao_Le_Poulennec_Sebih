# signals/combine.py
# ─────────────────────────────────────────────────────────────────────────────
# Combinaison des signaux (moyenne simple), lissage temporel et IC.
# Lissage : moyenne des h derniers scores combinés (portefeuille de « cohortes »
# chevauchantes, cohérent avec une cible à h jours) ; n'utilise que le passé.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from features.build_features import xs_rank


def daily_ic(signal: pd.DataFrame, fwd: pd.DataFrame, min_assets: int = 5) -> pd.Series:
    """IC de rang (Spearman) par date entre un signal et le rendement futur réalisé."""
    s, f = signal.align(fwd, join="inner")
    ok = s.notna() & f.notna()
    s, f = s.where(ok), f.where(ok)
    return s.rank(axis=1).corrwith(f.rank(axis=1), axis=1).where(ok.sum(axis=1) >= min_assets)


def combine(signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Moyenne simple des signaux disponibles pour chaque action, remise en rang [-1, 1]."""
    idx = sorted(set().union(*[s.index for s in signals.values()]))
    cols = sorted(set().union(*[s.columns for s in signals.values()]))
    sig = [s.reindex(index=idx, columns=cols) for s in signals.values()]
    num = sum(s.fillna(0.0) for s in sig)
    den = sum(s.notna().astype(float) for s in sig)
    return 2 * xs_rank(num / den.where(den > 0))


def smooth(signal: pd.DataFrame, window: int) -> pd.DataFrame:
    """Moyenne des `window` derniers scores (passé uniquement), puis rang transversal.
    Un titre sans score à t (non membre) reste NaN à t."""
    m = signal.rolling(window, min_periods=1).mean().where(signal.notna())
    return 2 * xs_rank(m)
