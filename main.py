# main.py
# ─────────────────────────────────────────────────────────────────────────────
# Script principal (lancer : python main.py). Télécharge d'abord les données si
# data/ est vide, puis :
#   1. calcule la stratégie (Ridge + XGBoost + momentum, ciblage de volatilité VIX) ;
#   2. la compare, sur la même période, à la même stratégie sans overlay, à un
#      portefeuille construit sur le seul momentum 12-1, à l'équipondéré et à l'indice ;
#   3. qualité des prévisions : IC et écart long-short (20 % meilleurs − 20 % pires) ;
#   4. test d'ablation : un élément de la stratégie changé à la fois (ablation.py) ;
#   5. enregistre tableaux et graphiques dans results/ et affiche les résultats.
# ─────────────────────────────────────────────────────────────────────────────

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "1"   # évite un avertissement joblib sous Windows (sans effet sur les calculs)

# se placer dans le dossier du projet, d'où que le script soit lancé (VS Code, terminal…)
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ablation
from config import TARGET_HORIZON, START_DATE, RESULTS_PATH
from data import cac40_history as cac
from data.loader import load_data
from data.universe import coverage
from features.build_features import sector_neutral
from signals.combine import daily_ic, smooth
from strategy import compute_signals, backtest_score, equal_weight
from utils.metrics import performance_table, drawdown_series, ic_summary, long_short_spread, ls_summary
from portfolio.weights import rebalance_dates

R = RESULTS_PATH
os.makedirs(R, exist_ok=True)
H = TARGET_HORIZON
STRAT, NO_OV, MOM, EW = "Stratégie", "Stratégie sans overlay", "Momentum 12-1 seul", "Équipondéré"

# ── 1. Signaux ───────────────────────────────────────────────────────────────
data = load_data()
print(f"[Univers] CAC 40 — en moyenne {data['members'].sum(axis=1).loc[START_DATE:].mean():.0f} titres par jour")
s = compute_signals(data)

# ── 2. Portefeuilles ─────────────────────────────────────────────────────────
mom_score = smooth(s["momentum"], H)
runs = {STRAT: (s["score"], s["exposure"]), NO_OV: (s["score"], None), MOM: (mom_score, None)}
weights, bt = {}, {}
for name, (score, expo) in runs.items():
    weights[name], bt[name] = backtest_score(data, score, expo, name=name, verbose=True)
_, bt[EW] = equal_weight(data, weights[STRAT].index, verbose=True)

start = max(b.index[0] for b in bt.values())                 # même période pour tous
end = min(b.index[-1] for b in bt.values())
rets = {n: b["portfolio_return"].loc[start:end] for n, b in bt.items()}
res = {n: b.loc[start:end] for n, b in bt.items()}
IDX = "CAC 40 (prix)"
idx = data["indice"].pct_change(fill_method=None).reindex(rets[EW].index)
if idx.notna().mean() > 0.95:
    rets[IDX] = idx.fillna(0.0)
    rets[IDX].iloc[0] = 0.0
perf = performance_table(rets, rets[EW], results=res, benchmark_label=EW, risk_free=data["rf"])
perf.to_csv(os.path.join(R, "performance.csv"))
print(f"\n── Performance ({start.date()} → {end.date()}) ──\n{perf.round(3).to_string()}")

yearly = pd.DataFrame({n: (1 + r).groupby(r.index.year).prod() - 1 for n, r in rets.items()}) * 100
yearly.to_csv(os.path.join(R, "performance_annuelle.csv"))
print(f"\n── Rendements annuels (%) ──\n{yearly.round(1).to_string()}")

# ── 3. Qualité des prévisions ────────────────────────────────────────────────
fwd_rel = sector_neutral(s["fwd"])
sigs = {"Ridge": s["signals"]["Ridge"], "XGBoost": s["signals"]["XGBoost"],
        "Momentum 12-1": s["momentum"], "Score combiné": s["score"]}
ic = {k: daily_ic(v.loc[start:end], fwd_rel) for k, v in sigs.items()}
ic_tab = pd.DataFrame({k: ic_summary(v, H) for k, v in ic.items()}).T
ic_tab.to_csv(os.path.join(R, "signal_ic.csv"))
pd.DataFrame({k: v.groupby(v.index.year).mean() for k, v in ic.items()}).to_csv(os.path.join(R, "signal_ic_annuel.csv"))
print(f"\n── IC des signaux (h = {H} j, relatif au secteur) ──\n{ic_tab.round(3).to_string()}")

rebal = rebalance_dates(s["score"].loc[start:end].index, "M")
ls = {k: long_short_spread(v.loc[start:end], data["price"], rebal)
      for k, v in {"Score combiné": s["score"], "Momentum 12-1": mom_score}.items()}
ls_tab = pd.DataFrame({k: ls_summary(v) for k, v in ls.items()}).T
ls_tab.to_csv(os.path.join(R, "long_short.csv"))
print(f"\n── Écart long-short 20 % / 20 % (brut, mensuel) ──\n{ls_tab.round(3).to_string()}")

# ── 4. Diagnostics ───────────────────────────────────────────────────────────
w = weights[STRAT]
inv = w.sum(axis=1)
sect = pd.Series(cac.sector_of())
w_sect = w.T.groupby(sect.reindex(w.columns)).sum().T.div(inv.where(inv > 0), axis=0)
avail = data["members"].reindex(index=w.index, columns=w.columns, fill_value=False)
ew_sect = avail.T.groupby(sect.reindex(w.columns)).sum().T.div(avail.sum(axis=1), axis=0)
tilt = (w_sect - ew_sect).mean().sort_values() * 100
cov = coverage(data["price"]).loc[str(start.to_period("M")):]
cov.to_csv(os.path.join(R, "couverture_univers.csv"))
expo = s["exposure"].reindex(rets[EW].index).ffill()
inv_m = w.sum(axis=1).loc[start:end]
summary = {
    "taux_sans_risque_%": round(float(((1 + data["rf"].loc[start:end]) ** 252 - 1).mean() * 100), 2),
    "titres_par_jour_moy": round(float(data["members"].sum(axis=1).loc[start:end].mean()), 1),
    "periode": [str(start.date()), str(end.date())],
    "variables": s["features"],
    "couverture_min_moy": [round(float(cov.min()), 3), round(float(cov.mean()), 3)],
    "exposition_moyenne": round(float(inv_m.mean()), 3),
    "mois_exposition_reduite_%": round(100 * float((inv_m < 0.999).mean()), 1),
    "titres_detenus_moy": round(float((w > 1e-4).sum(axis=1).loc[start:].mean()), 1),
    "poids_max_moy": round(float(w.max(axis=1).loc[start:].mean()), 4),
    "surponderation_sectorielle_pts": tilt.round(2).to_dict(),
    "importance_xgb": s["models"]["XGBoost"].feature_importance_.round(4).to_dict(),
    "arbres_xgb": [l["n_trees"] for l in s["models"]["XGBoost"].log_],
    "alphas_ridge": [l["alpha"] for l in s["models"]["Ridge"].log_],
}
json.dump(summary, open(os.path.join(R, "summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)

# ── 5. Graphiques ────────────────────────────────────────────────────────────
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})
C = {STRAT: "#1f4e9c", NO_OV: "#7fa7d9", MOM: "#e69f00", EW: "#2e8b57", IDX: "#c0504d"}

fig, ax = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
for n, c in C.items():
    if n in rets:
        ax[0].plot((1 + rets[n]).cumprod() * 100, label=n, color=c, lw=1.2)
        ax[1].plot(drawdown_series(rets[n]) * 100, color=c, lw=0.8)
ax[0].set_ylabel("Valeur (base 100)")
ax[1].set_ylabel("Perte depuis le plus haut (%)")
ax[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(R, "fig_nav.png"), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(expo.loc[start:end] * 100, color=C[STRAT], lw=1.0, label="Ciblage de volatilité (VIX)")
ax.set_ylabel("Exposition actions (%)")
ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(R, "fig_exposition.png"), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
for k in ("Score combiné", "Ridge", "XGBoost", "Momentum 12-1"):
    ax.plot(ic[k].fillna(0).cumsum(), label=k, lw=1.2, ls="--" if k.startswith("Mom") else "-")
ax.axhline(0, color="black", lw=0.6)
ax.set_ylabel(f"IC cumulé (h = {H} j)")
ax.legend(frameon=False, ncol=4, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(R, "fig_ic.png"), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 4.0))
s["models"]["XGBoost"].feature_importance_.sort_values().plot.barh(ax=ax[0], color="#1f4e9c")
ax[0].set_title("XGBoost : importance des variables", fontsize=10)
tilt.plot.barh(ax=ax[1], color=["#c0504d" if v < 0 else "#2e8b57" for v in tilt])
ax[1].set_title("Écart de poids moyen vs équipondéré (pts)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(R, "fig_diagnostics.png"), dpi=200)
plt.close(fig)

# ── 6. Test d'ablation ───────────────────────────────────────────────────────
ablation.lancer(data, s)

print("\n✓ Terminé. Résultats dans", R)
