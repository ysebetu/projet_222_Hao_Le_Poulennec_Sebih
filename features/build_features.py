# features/build_features.py
# ─────────────────────────────────────────────────────────────────────────────
# Construit le panel (date, société) utilisé par les modèles. Chaque variable à
# la date t n'utilise que des données connues à la clôture de t.
#
# Variables par action — calculées, puis comparées à la MÉDIANE DE LEUR SECTEUR
# (on retire l'effet secteur), puis classées en rang entre -0.5 et +0.5 :
#   prix      : ret1, mom5, mom20, mom60, mom12_1 (12 mois sans le dernier),
#               high52 (écart au plus haut sur 1 an)
#   risque    : vol20, vol60, vol_ratio, beta60, idio60, max20, skew60
#   liquidité : amihud20 (illiquidité), liq60 (montant échangé moyen, taille),
#               volshock (montant échangé 5 j / 60 j)
#   séance    : range20 (plus haut − plus bas), overnight20, intraday20
#   dividende : divyield (dividendes des 12 derniers mois / cours)
# Variables de marché (identiques pour toutes les actions) : rendement,
#   volatilité, momentum, drawdown et dispersion du marché ; VIX (niveau et
#   variation sur 20 jours), variation du taux US 10 ans sur 20 jours.
# Cible : rang du rendement des h jours SUIVANTS relatif au secteur (sert
#   uniquement à l'entraînement, jamais comme variable).
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from config import START_DATE as START
from data import cac40_history as cac

TICKER_FEATURES = ["ret1", "mom5", "mom20", "mom60", "mom12_1", "high52",
                   "vol20", "vol60", "vol_ratio", "beta60", "idio60", "max20", "skew60",
                   "amihud20", "liq60", "volshock", "range20", "overnight20", "intraday20", "divyield"]
MARKET_FEATURES = ["mkt_ret", "mkt_vol20", "mkt_mom20", "mkt_dd60", "mkt_disp20"] + cac.MARKET_EXTRA


def xs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Rang de chaque société à chaque date, ramené entre -0.5 et 0.5 (NaN ignorés)."""
    n = df.notna().sum(axis=1)
    return (df.rank(axis=1) - 0.5).div(n.where(n > 0), axis=0) - 0.5


def sector_neutral(df: pd.DataFrame) -> pd.DataFrame:
    """Écart à la médiane du secteur, date par date (une société seule dans son secteur → 0)."""
    out = df.copy()
    sector = cac.sector_of()
    for s in sorted({sector[c] for c in df.columns}):
        cols = [c for c in df.columns if sector[c] == s]
        out[cols] = df[cols].sub(df[cols].median(axis=1), axis=0)
    return out


def raw_features(data: dict, members: pd.DataFrame) -> dict:
    r, p = data["ret"], data["price"]
    mkt = r.where(members).mean(axis=1)                         # marché = membres du jour
    f = {"ret1": r, "mom5": p / p.shift(5) - 1, "mom20": p / p.shift(20) - 1, "mom60": p / p.shift(60) - 1,
         "mom12_1": p.shift(20) / p.shift(250) - 1, "high52": p / p.rolling(250, min_periods=200).max() - 1,
         "vol20": r.rolling(20, min_periods=16).std(), "vol60": r.rolling(60, min_periods=48).std()}
    f["vol_ratio"] = f["vol20"] / f["vol60"]
    m_var = mkt.rolling(60, min_periods=48).var()
    R = lambda x: x.rolling(60, min_periods=48)
    cov = (R(r.mul(mkt, axis=0)).mean() - R(r).mean().mul(R(mkt).mean(), axis=0)) * 60 / 59
    f["beta60"] = cov.div(m_var, axis=0)
    f["idio60"] = np.sqrt((r.rolling(60, min_periods=48).var() - f["beta60"].pow(2).mul(m_var, axis=0)).clip(lower=0))
    f["max20"] = r.rolling(20, min_periods=16).max()
    f["skew60"] = r.rolling(60, min_periods=48).skew()
    ev = data["eurovol"].where(data["eurovol"] > 0)
    f["amihud20"] = (r.abs() / ev).rolling(20, min_periods=10).mean()
    f["liq60"] = np.log(ev.rolling(60, min_periods=30).mean())
    f["volshock"] = np.log(ev.rolling(5, min_periods=3).mean() / ev.rolling(60, min_periods=30).mean())
    f["range20"] = data["range"].rolling(20, min_periods=10).mean()
    f["overnight20"] = data["overnight"].rolling(20, min_periods=10).sum()
    f["intraday20"] = data["intraday"].rolling(20, min_periods=10).sum()
    f["divyield"] = data["divyield"].rolling(250, min_periods=200).sum()
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in f.items()}, mkt


def market_features(data: dict, mkt: pd.Series, members: pd.DataFrame) -> pd.DataFrame:
    level = (1 + mkt.fillna(0.0)).cumprod()
    mac = data["macro"]
    m = pd.DataFrame({
        "mkt_ret": mkt, "mkt_vol20": mkt.rolling(20).std(),
        "mkt_mom20": level / level.shift(20) - 1, "mkt_dd60": level / level.rolling(60).max() - 1,
        "mkt_disp20": data["ret"].where(members).std(axis=1).rolling(20).mean(),
    })
    if "vix" in mac:
        m["vix"], m["vix_chg20"] = mac["vix"], mac["vix"] - mac["vix"].shift(20)
    for k in mac.columns:
        if k not in ("vix", "us10y"):
            m[f"{k}_mom20"] = mac[k] / mac[k].shift(20) - 1
    if "us10y" in mac:
        m["us10y_chg20"] = mac["us10y"] - mac["us10y"].shift(20)
    return m


def build_panel(data: dict, horizon: int, ticker_features: list | None = None, use_market: bool = True,
                verbose: bool = True, neutral: bool = True) -> tuple[pd.DataFrame, list]:
    """Panel (date, société) : variables + fwd_ret (rendement à h jours) + target ; et la liste des variables.
    ticker_features : sous-ensemble des variables par action (toutes par défaut) ;
    use_market : ajouter ou non les variables de marché ;
    neutral : comparer au secteur (True) ou à tout l'indice (False, test d'ablation)."""
    sn = sector_neutral if neutral else (lambda x: x)
    tf = ticker_features or TICKER_FEATURES
    p = data["price"]
    members = data["members"]
    raw, mkt = raw_features(data, members)
    market = market_features(data, mkt, members)
    # variable de marché gardée seulement si disponible dès le début de l'étude (sinon le panel
    # commencerait plus tard)
    market = market[[c for c in MARKET_FEATURES if c in market and market[c].loc[START:].notna().mean() > 0.98]]
    if not use_market:
        market = market.iloc[:, :0]
    features = list(tf) + list(market.columns)

    fwd = (p.shift(-horizon) / p - 1).where(members)
    keep = np.flatnonzero(members.to_numpy().ravel())          # lignes (date, société) de l'univers
    cols = {k: xs_rank(sn(raw.pop(k).where(members))).to_numpy().ravel()[keep] for k in tf}
    for k in market.columns:
        cols[k] = np.repeat(market[k].to_numpy(), p.shape[1])[keep]
    cols["fwd_ret"] = fwd.to_numpy().ravel()[keep]
    cols["target"] = xs_rank(sn(fwd)).to_numpy().ravel()[keep]

    idx = pd.MultiIndex.from_product([p.index, p.columns], names=["date", "ticker"])[keep]
    panel = pd.DataFrame(cols, index=idx).dropna(subset=features)
    if verbose:
        d = panel.index.get_level_values("date")
        print(f"[Panel] h={horizon} : {len(panel):,} obs | {d.nunique()} dates "
              f"({d.min().date()} → {d.max().date()}) | {len(features)} variables")
    return panel, features
