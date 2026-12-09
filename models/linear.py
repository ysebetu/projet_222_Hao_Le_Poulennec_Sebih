# models/linear.py
# ─────────────────────────────────────────────────────────────────────────────
# Ridge « panel » en walk-forward (variables standardisées sur le train) : linéaire, robuste quand
# le rapport signal / bruit est faible. À chaque fold, la pénalité alpha est
# choisie par l'IC moyen sur la VALIDATION interne (antérieure au test, avec
# embargo) : aucun hyperparamètre n'est choisi en regardant la période de test.
# Signal rendu : rang transversal de la prédiction, dans [-1, 1].
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import RIDGE_ALPHAS, WF_MIN_TRAIN, WF_STEP, WF_VAL_DAYS
from features.build_features import xs_rank
from utils.walkforward import make_folds, in_range, panel_positions, mean_daily_ic


class RidgePanelSignal:

    def __init__(self, horizon: int, alphas=RIDGE_ALPHAS, min_train=WF_MIN_TRAIN,
                 step=WF_STEP, val_days=WF_VAL_DAYS, verbose=True):
        self.h, self.alphas, self.min_train, self.step, self.val_days = horizon, alphas, min_train, step, val_days
        self.verbose = verbose
        self.log_: list[dict] = []

    def generate_signal(self, panel: pd.DataFrame, features: list) -> pd.DataFrame:
        dates, pos = panel_positions(panel)
        X, y = panel[features].to_numpy(), panel["target"].to_numpy()
        pred = np.full(len(panel), np.nan)
        for k, f in enumerate(make_folds(len(dates), self.min_train, self.step, self.h, self.val_days)):
            has_y = ~np.isnan(y)
            tr, va = in_range(pos, f["train"]) & has_y, in_range(pos, f["val"]) & has_y
            te = in_range(pos, f["test"])
            best, best_ic, best_a = None, -np.inf, None
            for a in self.alphas:
                m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X[tr], y[tr])   # échelle apprise sur le train
                ic = mean_daily_ic(m.predict(X[va]), y[va], pos[va])
                if ic > best_ic:
                    best, best_ic, best_a = m, ic, a
            pred[te] = best.predict(X[te])
            self.log_.append({"fold": k + 1, "test_start": dates[f["test"][0]].date(),
                              "n_train": int(tr.sum()), "alpha": best_a, "val_ic": round(best_ic, 4)})
        wide = pd.Series(pred, index=panel.index).dropna().unstack("ticker")
        if self.verbose:
            print(f"[Ridge h={self.h}] {len(self.log_)} folds | alphas : "
                  f"{[l['alpha'] for l in self.log_]}")
        return 2 * xs_rank(wide)
