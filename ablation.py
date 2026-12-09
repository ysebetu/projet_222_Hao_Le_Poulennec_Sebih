# ablation.py
# ─────────────────────────────────────────────────────────────────────────────
# Test d'ablation, appelé à la fin de main.py. On part de la stratégie complète
# et on change UN SEUL élément à la fois (on le retire, on le remplace ou on en
# ajoute un) pour mesurer ce qu'il apporte. Blocs :
#   A. Signaux      : sans Ridge / sans XGBoost / sans momentum / + réseau de
#                     neurones ; chaque signal seul
#   B. Overlay      : sans overlay ; K-Means à la place du VIX
#   C. Construction : sans lissage, sans bande, sans coûts, trimestriel
#   D. Variables    : Ridge et XGBoost réentraînés sans un groupe de variables
#                     (momentum, risque, liquidité, dividende) ou avec toutes
#   E. Secteur      : tout recalculé sans comparaison au secteur
# Tous les paramètres sont ceux de config.py ; aucun n'est réglé ici.
# Sorties : results/ablation.csv, results/fig_ablation.png et results/app_donnees.pkl
# (signaux, expositions et rendements utilisés par l'application : streamlit run app.py)
# ─────────────────────────────────────────────────────────────────────────────

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import (TARGET_HORIZON, FEATURES, WF_MIN_TRAIN, WF_STEP, WF_VAL_DAYS,
                    RESULTS_PATH)
from data import cac40_history as cac
from features.build_features import build_panel, sector_neutral, TICKER_FEATURES
from models.linear import RidgePanelSignal
from models.supervised import XGBoostPanelSignal
from models.neural import MLPPanelSignal
from models.unsupervised import MarketRegimeModel
from signals.combine import combine, smooth, daily_ic
from portfolio.weights import rebalance_dates
from strategy import backtest_score, equal_weight
from utils.metrics import performance_table, ic_summary, long_short_spread, ls_summary
from utils.walkforward import make_folds, panel_positions

H = TARGET_HORIZON
MOM = "Momentum 12-1"
REF = "Stratégie complète"
BASE = ["Ridge", "XGBoost", MOM]
GROUPS = {"momentum": ["mom12_1", "high52", "mom20"], "risque": ["vol60", "idio60", "beta60", "max20"],
          "liquidité": ["liq60", "amihud20"], "dividende": ["divyield"]}


def _entrainer(data, features, use_market=False, neutral=True):
    """Ridge et XGBoost réentraînés sur un autre jeu de variables (+ momentum de ce panel)."""
    panel, feats = build_panel(data, H, ticker_features=features, use_market=use_market, neutral=neutral,
                               verbose=False)
    sig = {"Ridge": RidgePanelSignal(H, verbose=False).generate_signal(panel, feats),
           "XGBoost": XGBoostPanelSignal(H, verbose=False).generate_signal(panel, feats)}
    if "mom12_1" in panel:
        sig[MOM] = 2 * panel["mom12_1"].unstack("ticker").reindex(sig["Ridge"].index)
    print(f"  [Ablation] modèles réentraînés ({len(feats)} variables)")
    return sig


def _donnees_app(data, jeux, sans_secteur, vix, km, tab, path):
    """Tout ce dont l'application a besoin pour refaire un backtest sans réentraîner les modèles."""
    f32 = lambda d: {k: v.astype("float32") for k, v in d.items()}
    pd.to_pickle({
        "signaux": {k: f32(v) for k, v in jeux.items()},          # jeu de variables → {signal: dates × sociétés}
        "sans_secteur": f32(sans_secteur),                          # Ridge, XGBoost, momentum sans secteur
        "expositions": {"VIX": vix, "K-Means": km},
        "ret": data["ret"].astype("float32"), "members": data["members"], "rf": data["rf"],
        "vix": data["macro"]["vix"], "secteurs": cac.sector_of(), "ablation": tab,
    }, path)
    print(f"[Application] données enregistrées → {path}")


def lancer(data: dict, s: dict) -> pd.DataFrame:
    """s : sortie de strategy.compute_signals (signaux de la stratégie déjà calculés)."""
    R = RESULTS_PATH
    sig = dict(s["signals"])
    vix = s["exposure"]
    score = lambda keys, sg=sig, lisser=True: smooth(combine({k: sg[k] for k in keys}), H) if lisser \
        else combine({k: sg[k] for k in keys})
    full = s["score"]

    print("\n[Ablation] réseau de neurones…")
    sig["Réseau de neurones"] = MLPPanelSignal(H, verbose=False).generate_signal(s["panel"], s["features"])

    V = [("Référence", REF, full, {"exposure": vix})]               # (bloc, variante, score, options)
    # A. signaux
    for k, lab in (("Ridge", "Sans Ridge"), ("XGBoost", "Sans XGBoost"), (MOM, "Sans momentum (ML seul)")):
        V.append(("A. Signaux", lab, score([x for x in BASE if x != k]), {"exposure": vix}))
    V.append(("A. Signaux", "+ réseau de neurones", score(BASE + ["Réseau de neurones"]), {"exposure": vix}))
    for k in ("Ridge", "XGBoost", "Réseau de neurones", MOM):
        V.append(("A. Signaux", f"{k} seul", score([k]), {"exposure": vix}))
    # B. overlay
    dates = panel_positions(s["panel"])[0]
    folds = make_folds(len(dates), WF_MIN_TRAIN, WF_STEP, H, WF_VAL_DAYS)
    km = MarketRegimeModel(H).exposure(data["ret"], data["members"], dates, folds)
    V.append(("B. Overlay", "Sans overlay", full, {"exposure": None}))
    V.append(("B. Overlay", "K-Means au lieu du VIX", full, {"exposure": km}))
    # C. construction du portefeuille
    V.append(("C. Construction", "Sans lissage", score(BASE, lisser=False), {"exposure": vix}))
    V.append(("C. Construction", "Sans bande de non-transaction", full, {"exposure": vix, "band": 0.0}))
    V.append(("C. Construction", "Sans coûts de transaction", full, {"exposure": vix, "cost": 0.0}))
    V.append(("C. Construction", "Rebalancement trimestriel", full, {"exposure": vix, "freq": "Q"}))
    # D. variables (le signal momentum 12-1 reste celui de la stratégie)
    print("[Ablation] réentraînements…")
    jeux = {"Les 10 variables": sig}                                # signaux gardés pour l'application
    for g, cols in GROUPS.items():
        s2 = {**_entrainer(data, [f for f in FEATURES if f not in cols]), MOM: sig[MOM]}
        jeux[f"Sans variables de {g}"] = s2
        V.append(("D. Variables", f"Sans variables de {g}", score(BASE, s2), {"exposure": vix}))
    s2 = {**_entrainer(data, TICKER_FEATURES, use_market=True), MOM: sig[MOM]}
    jeux["Toutes les variables"] = s2
    V.append(("D. Variables", "Avec toutes les variables", score(BASE, s2), {"exposure": vix}))
    # E. secteur
    sans_secteur = _entrainer(data, FEATURES, neutral=False)
    V.append(("E. Secteur", "Sans comparaison au secteur", score(BASE, sans_secteur), {"exposure": vix}))

    # ── Backtests sur une période commune ────────────────────────────────────
    print(f"[Ablation] {len(V)} variantes : backtests…")
    res = {nom: backtest_score(data, sc, **opt)[1] for _, nom, sc, opt in V}
    _, res["Équipondéré"] = equal_weight(data, rebalance_dates(full.index, "M"))
    start = max(r.index[0] for r in res.values())
    end = min(r.index[-1] for r in res.values())
    rets = {k: r["portfolio_return"].loc[start:end] for k, r in res.items()}
    perf = performance_table(rets, rets["Équipondéré"], results={k: r.loc[start:end] for k, r in res.items()},
                             benchmark_label="Équipondéré", risk_free=data["rf"]).T
    fwd_rel = sector_neutral(s["fwd"])
    rebal = rebalance_dates(full.loc[start:end].index, "M")
    rows = []
    for bloc, nom, sc, _ in V + [("Référence", "Équipondéré", None, None)]:
        p = perf.loc[nom]
        row = {"bloc": bloc, "variante": nom,
               "Rendement (%)": p["Rendement annualisé (%)"], "Volatilité (%)": p["Volatilité annualisée (%)"],
               "Sharpe": p["Sharpe Ratio"], "Perte max (%)": p["Max Drawdown (%)"],
               "Ratio d'info vs EW": p["Information Ratio vs Équipondéré"],
               "Rotation (x/an)": p["Turnover annuel (x)"], "Coûts (%/an)": p["Coûts (%/an)"]}
        if sc is not None:
            ic = ic_summary(daily_ic(sc.loc[start:end], fwd_rel), H)
            ls = ls_summary(long_short_spread(sc.loc[start:end], data["price"], rebal))
            row.update({"IC": ic["IC moyen"], "t IC": ic["t-stat"], "Long-short (%/an)": ls["Annualisé (%)"],
                        "t long-short": ls["t-stat"]})
        rows.append(row)
    tab = pd.DataFrame(rows)
    ref = tab.set_index("variante").loc[REF]
    var = tab["bloc"] != "Référence"
    for col, k in (("Δ rendement (pts)", "Rendement (%)"), ("Δ Sharpe", "Sharpe"),
                   ("Δ perte max (pts)", "Perte max (%)"), ("Δ IC", "IC")):
        tab[col] = np.where(var, tab[k] - ref[k], np.nan)
    tab.to_csv(os.path.join(R, "ablation.csv"), index=False)
    _donnees_app(data, jeux, sans_secteur, vix, km, tab, os.path.join(R, "app_donnees.pkl"))

    # ── Affichage ────────────────────────────────────────────────────────────
    pd.set_option("display.width", 250)
    show = ["variante", "Rendement (%)", "Volatilité (%)", "Sharpe", "Perte max (%)", "IC", "t IC",
            "Long-short (%/an)", "Δ rendement (pts)", "Δ Sharpe"]
    print(f"\n── Test d'ablation ({start.date()} → {end.date()}, nets de coûts ; Δ = écart avec la "
          f"stratégie complète) ──")
    for b, g in tab.groupby("bloc", sort=False):
        print(f"\n{b}\n{g[show].round(3).to_string(index=False)}")

    # ── Graphique ────────────────────────────────────────────────────────────
    g = tab[var].iloc[::-1]
    col = {"A. Signaux": "#1f4e9c", "B. Overlay": "#e69f00", "C. Construction": "#2e8b57",
           "D. Variables": "#8e6cc0", "E. Secteur": "#c0504d"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 0.32 * len(g) + 1.4), sharey=True)
    y = np.arange(len(g))
    for a, c, t in ((ax[0], "Δ Sharpe", "Écart de Sharpe avec la stratégie complète"),
                    (ax[1], "Δ rendement (pts)", "Écart de rendement annuel (points)")):
        a.barh(y, g[c], color=[col[b] for b in g["bloc"]])
        a.axvline(0, color="black", lw=0.6)
        a.set_title(t, fontsize=9)
    ax[0].set_yticks(y, g["variante"])
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig_ablation.png"), dpi=200)
    plt.close(fig)
    return tab
