# tests/test_leakage.py
# ─────────────────────────────────────────────────────────────────────────────
# Trois tests simples (lancer : python -m tests.test_leakage).
#   1. Pas d'utilisation du futur : on refait tout le calcul de la stratégie en
#      supprimant les données après une date C. Le score et les rendements de la stratégie
#      doivent être identiques jusqu'à C. Si un calcul regardait le futur,
#      le résultat changerait.
#   2. Univers : aucun poids sur un titre qui n'était pas dans le CAC 40.
#   3. Moteur de backtest : exécution le lendemain, coûts et dérive des poids
#      vérifiés sur un petit exemple calculé à la main.
# Les folds walk-forward sont en plus vérifiés à chaque entraînement
# (utils/walkforward.py, fonction check_fold).
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import warnings
warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "1"   # évite un avertissement joblib sous Windows (sans effet sur les calculs)
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_DIR)                                   # chemins data/ et results/
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
from data.loader import load_data
from config import RESULTS_PATH
from strategy import compute_signals, backtest_score
from backtest.engine import BacktestEngine


def same_until(a, b, cut) -> bool:
    a, b = a.loc[:cut].align(b.loc[:cut], join="outer")
    return bool((a.isna() == b.isna()).all().all() and np.nanmax(np.abs((a - b).to_numpy())) < 1e-9)


def test_no_future(data, cut):
    """Score et rendements identiques jusqu'à C avec ou sans le futur."""
    trunc_data = load_data(end=str(cut.date()), verbose=False)
    full = compute_signals(data, verbose=False)
    trunc = compute_signals(trunc_data, verbose=False)
    wf, rf = backtest_score(data, full["score"], full["exposure"])
    _, rt = backtest_score(trunc_data, trunc["score"], trunc["exposure"])
    ok = same_until(full["score"], trunc["score"], cut) and same_until(rf["portfolio_return"], rt["portfolio_return"], cut)
    return ok, wf


def test_universe(data, w):
    inv = data["members"].reindex(index=w.index, columns=w.columns, fill_value=False)
    return int(((w > 0) & ~inv).to_numpy().sum()) == 0


def test_engine():
    d = pd.bdate_range("2024-01-01", periods=8)
    R = pd.DataFrame({"A": [0, 0, .10, 0, 0, 0, 0, 0.0], "B": [0.0] * 8}, index=d)
    W = pd.DataFrame({"A": [.5, .5], "B": [.5, .5]}, index=[d[0], d[2]])
    res = BacktestEngine(100.0, 0.001, 1).run(W, R, verbose=False)
    return (res.index[0] == d[1]                                    # exécution le lendemain
            and abs(res["portfolio_return"].iloc[0] + 0.001) < 1e-12  # coût de l'achat initial
            and abs(res["gross_return"].iloc[1] - 0.05) < 1e-12       # +10 % sur 50 % du portefeuille
            and abs(res["turnover"].iloc[2] - 2 * (0.5 * 1.1 / 1.05 - 0.5)) < 1e-9)  # dérive des poids


if __name__ == "__main__":
    data = load_data(verbose=False)
    cut = data["price"].index[-200]
    ok1, w = test_no_future(data, cut)
    results = {f"1. Aucune utilisation du futur (coupure au {cut.date()})": ok1,
               "2. Aucun poids hors CAC 40": test_universe(data, w),
               "3. Moteur de backtest vérifié à la main": test_engine()}
    lines = [f"[{'OK' if v else 'ÉCHEC'}] {k}" for k, v in results.items()]
    print("\n".join(lines))
    os.makedirs(RESULTS_PATH, exist_ok=True)
    open(os.path.join(RESULTS_PATH, "tests.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    sys.exit(0 if all(results.values()) else 1)
