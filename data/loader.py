# data/loader.py
# ─────────────────────────────────────────────────────────────────────────────
# Charge les données (et les télécharge d'abord si besoin) et construit, pour
# chaque SOCIÉTÉ, des séries journalières (dates × sociétés) :
#   ret       rendement total du jour (clôture ajustée des dividendes)
#   price     indice de prix total reconstruit à partir de ret
#   overnight rendement de la clôture de la veille à l'ouverture
#   intraday  rendement de l'ouverture à la clôture
#   range     (plus haut − plus bas) / clôture
#   eurovol   montant échangé (clôture × volume, dans la devise de cotation)
#   divyield  dividende versé ce jour / cours (0 les autres jours)
# Une société qui a changé de cotation (Peugeot → Stellantis…) enchaîne ses
# lignes successives. Calendrier : jours où la majorité des sociétés cotent
# (jours de bourse de Paris pour le CAC 40 ; une place étrangère fermée ce
# jour-là → rendement 0 %). Nettoyage : prix <= 0 invalides, 20 jours de prix
# identiques = données manquantes, opérations sur titres non ajustées
# neutralisées (voir data/cac40_history.py), et pics aberrants corrigés
# automatiquement (hausse > 100 % ou baisse > 50 % annulée le lendemain).
# Les séries macro sont décalées d'un jour quand elles clôturent après le marché.
# Univers (data["members"]) : membres du CAC 40 à la fin du mois précédent qui
# ont un prix. data["rf"] : rendement journalier du cash, taux sans risque constant de
# RISK_FREE_RATE (2 % par an, config.py), utilisé comme proxy.
# ─────────────────────────────────────────────────────────────────────────────

import os
import shutil
import numpy as np
import pandas as pd
from config import START_DATE, END_DATE, FORCE_RELOAD, RISK_FREE_RATE
from data import cac40_history as cac
from data.download import telecharger, START as DL_START, DONE_PATH
from data.universe import investable_mask

TICKERS, SWITCH, VALID_FROM, CORPORATE_ACTIONS = cac.TICKERS, cac.SWITCH, cac.VALID_FROM, cac.CORPORATE_ACTIONS
OHLCV_PATH, MACRO_PATH = cac.OHLCV_PATH, cac.MACRO_PATH

FIELDS = ["ret", "overnight", "intraday", "range", "eurovol", "divyield"]
_reloaded = False                     # un seul téléchargement par exécution


def _stale(p: pd.Series, n: int = 20) -> pd.Series:
    """True sur les séquences d'au moins n prix identiques (valeur de remplissage)."""
    same = p.diff().eq(0)
    run_len = same.groupby((~same).cumsum()).transform("sum") + 1
    return run_len >= n


def _spikes(r: pd.Series) -> pd.Series:
    """True les jours d'un pic aberrant : hausse > 100 % ou baisse > 50 %, annulée le lendemain."""
    nxt = r.shift(-1)
    spike = ((r > 1.0) | (r < -0.5)) & ((1 + r) * (1 + nxt)).between(0.67, 1.5)
    return spike | spike.shift(1, fill_value=False)


def _ticker_fields(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Séries dérivées pour un ticker (index = dates)."""
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    ok = (df["close"] > 0) & (df["adj_close"] > 0) & ~_stale(df["adj_close"])
    if ticker in VALID_FROM:
        ok &= df.index >= pd.Timestamp(VALID_FROM[ticker])
    df = df[ok]
    factor = df["adj_close"] / df["close"]
    out = pd.DataFrame({
        "ret": df["adj_close"].pct_change(fill_method=None),
        "overnight": (df["open"] * factor) / df["adj_close"].shift(1) - 1.0,
        "intraday": df["close"] / df["open"] - 1.0,
        "range": (df["high"] - df["low"]) / df["close"],
        "eurovol": df["close"] * df["volume"],
        "divyield": df.get("dividend", 0.0) / df["close"],
    })
    out = out.replace([np.inf, -np.inf], np.nan)
    out.loc[df["open"] <= 0, ["overnight", "intraday", "range"]] = np.nan
    for d0, d1 in CORPORATE_ACTIONS.get(ticker, []):
        out.loc[d0:d1, ["ret", "overnight", "intraday"]] = 0.0
    out.loc[_spikes(out["ret"]), ["ret", "overnight", "intraday"]] = 0.0
    return out


def _company(per_ticker: dict, name: str) -> pd.DataFrame | None:
    """Enchaîne les lignes de cotation successives d'une société."""
    out = None
    for t in TICKERS[name]:
        f = per_ticker.get(t)
        if f is None or f["ret"].notna().sum() == 0:
            continue
        if t in SWITCH.get(name, {}):
            f = f.loc[:SWITCH[name][t]]
        if out is None:
            out = f
        else:
            out = pd.concat([out, f.loc[f.index > out.index.max()]])
    return out


def _read_all():
    ohlcv = pd.read_csv(OHLCV_PATH, parse_dates=["date"])
    macro = pd.read_csv(MACRO_PATH, index_col=0, parse_dates=True).sort_index()
    if ohlcv.empty or macro.empty:
        raise ValueError("fichier vide")
    return ohlcv, macro


def _members(data: dict) -> pd.DataFrame:
    """Membres investissables (dates × sociétés), connus au moment de la décision."""
    p = data["price"]
    return investable_mask(p.index, p.columns) & p.notna()   # membres à la fin du mois précédent


def _historique_ok() -> bool:
    """Les fichiers couvrent-ils bien la période voulue ? (sinon : nouveau téléchargement)"""
    if os.path.exists(DONE_PATH):
        return open(DONE_PATH).read().strip() <= DL_START
    try:                                                      # données d'une ancienne version du code
        first = pd.read_csv(OHLCV_PATH, usecols=["date"], parse_dates=["date"])["date"].min()
    except Exception:
        return False
    return first <= pd.Timestamp(DL_START) + pd.Timedelta(days=400)


def load_data(end: str | None = None, verbose: bool = True) -> dict:
    """Renvoie {"ret", "price", …, "macro", "indice", "members"} ; `end` coupe les données."""
    global _reloaded
    present = os.path.exists(OHLCV_PATH) and os.path.exists(MACRO_PATH)
    trop_court = present and not _reloaded and not _historique_ok()
    if not present or trop_court or (FORCE_RELOAD and not _reloaded):
        if trop_court:
            print(f"[Loader] Les données ne remontent pas jusqu'en {DL_START[:4]} : nouveau téléchargement")
        if FORCE_RELOAD and not _reloaded:
            shutil.rmtree(cac.LOTS_DIR, ignore_errors=True)       # repart de zéro
        telecharger()
        _reloaded = True
    try:
        ohlcv, macro = _read_all()
    except Exception as e:                                   # fichier abîmé : on retélécharge
        print(f"[Loader] Données illisibles ({e}) → nouveau téléchargement")
        telecharger()
        ohlcv, macro = _read_all()

    per_ticker = {t: _ticker_fields(g.set_index("date"), t) for t, g in ohlcv.groupby("ticker")}
    comp, missing = {}, []
    for name in TICKERS:
        c = _company(per_ticker, name)
        if c is None or c["ret"].notna().sum() < 20:
            missing.append(name)
        else:
            comp[name] = c
    # calendrier de Paris : jours où la majorité des sociétés cotent
    all_dates = pd.DatetimeIndex(sorted(set().union(*[c.index for c in comp.values()])))
    quoted = pd.DataFrame({n: c["ret"].notna() for n, c in comp.items()}).reindex(all_dates, fill_value=False)
    n_q = quoted.sum(axis=1)
    dates = all_dates[n_q >= 0.5 * n_q.rolling(250, min_periods=1).max()]
    data = {f: pd.DataFrame({n: c[f] for n, c in comp.items()}).reindex(dates) for f in FIELDS if f != "ret"}

    # indice de prix total sur tous les jours, lu les jours de Paris : un jour où la
    # place étrangère est fermée donne un rendement de 0 %, rattrapé le jour suivant
    r_all = pd.DataFrame({n: c["ret"] for n, c in comp.items()}).reindex(all_dates)
    price = (1 + r_all.fillna(0.0)).cumprod().reindex(dates)
    first = {n: c["ret"].first_valid_index() for n, c in comp.items()}
    last = {n: c.index.max() for n, c in comp.items()}
    for n in price:                                           # pas de prix hors de la période cotée
        price.loc[(price.index < first[n]) | (price.index > last[n]), n] = np.nan
    data["price"] = price
    data["ret"] = price.pct_change(fill_method=None)
    data["divyield"] = data["divyield"].fillna(0.0).where(price.notna())

    macro = macro.rename(columns={"cac40": "indice"}).reindex(dates).ffill()
    for k in cac.MACRO_LAG_1D:                                  # clôturent après le marché
        if k in macro:
            macro[k] = macro[k].shift(1)
    data["indice"] = macro.pop("indice") if "indice" in macro else pd.Series(np.nan, index=dates)
    data["macro"] = macro
    data["members"] = _members(data)
    data["rf"] = pd.Series((1 + RISK_FREE_RATE) ** (1 / 252) - 1, index=dates)   # cash : 2 % par an (proxy)

    keep = (dates >= pd.Timestamp(START_DATE) - pd.DateOffset(years=1))
    keep &= dates <= pd.Timestamp(END_DATE) if END_DATE else True
    if end is not None:
        keep &= dates <= pd.Timestamp(end)
    data = {k: v.loc[keep] for k, v in data.items()}
    if verbose:
        d = data["price"].index
        print(f"[Loader] {len(d)} dates | {len(comp)} sociétés avec des prix | {d[0].date()} → {d[-1].date()}")
        if missing:
            print(f"[Loader] Sans données (exclues) : {', '.join(missing)}")
    return data
