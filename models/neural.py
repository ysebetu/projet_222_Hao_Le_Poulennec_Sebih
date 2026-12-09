# models/neural.py
# ─────────────────────────────────────────────────────────────────────────────
# Réseau de neurones « panel » en walk-forward : même principe que Ridge et XGBoost.
#   - un seul réseau pour tous les titres, réentraîné tous les WF_STEP jours ;
#   - 2 couches cachées (32 puis 16 neurones, ReLU), pénalité L2, Adam ;
#   - variables standardisées sur le train ; au plus MLP_MAX_ROWS lignes tirées
#     au hasard dans le train (pour limiter le temps de calcul) ;
#   - nombre d'époques choisi par arrêt précoce sur l'IC de la VALIDATION interne
#     (antérieure au test, avec embargo) : on garde l'époque qui classe le mieux.
#   - plusieurs initialisations (MLP_SEEDS) moyennées pour stabiliser le résultat.
# Signal rendu : rang transversal de la prédiction, dans [-1, 1].
# ─────────────────────────────────────────────────────────────────────────────

import copy
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from config import MLP_PARAMS, MLP_MAX_EPOCHS, MLP_PATIENCE, MLP_MAX_ROWS, MLP_SEEDS, \
    WF_MIN_TRAIN, WF_STEP, WF_VAL_DAYS
from features.build_features import xs_rank
from utils.walkforward import make_folds, in_range, panel_positions, mean_daily_ic


class MLPPanelSignal:

    def __init__(self, horizon: int, min_train=WF_MIN_TRAIN, step=WF_STEP, val_days=WF_VAL_DAYS, verbose=True):
        self.h, self.min_train, self.step, self.val_days = horizon, min_train, step, val_days
        self.verbose = verbose
        self.log_: list[dict] = []

    def _fit_one(self, Xtr, ytr, Xva, yva, pva, seed):
        """Entraîne époque par époque ; garde l'état qui maximise l'IC de validation."""
        net = MLPRegressor(**MLP_PARAMS, random_state=seed)
        best, best_ic, best_ep, wait = None, -np.inf, 0, 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for ep in range(1, MLP_MAX_EPOCHS + 1):
                net.partial_fit(Xtr, ytr)                    # une époque (mini-lots mélangés)
                ic = mean_daily_ic(net.predict(Xva), yva, pva)
                if ic > best_ic + 1e-4:
                    best, best_ic, best_ep, wait = copy.deepcopy(net), ic, ep, 0
                else:
                    wait += 1
                    if wait >= MLP_PATIENCE:
                        break
        return best, best_ic, best_ep

    def generate_signal(self, panel: pd.DataFrame, features: list) -> pd.DataFrame:
        dates, pos = panel_positions(panel)
        X, y = panel[features].to_numpy(), panel["target"].to_numpy()
        pred = np.full(len(panel), np.nan)
        for k, f in enumerate(make_folds(len(dates), self.min_train, self.step, self.h, self.val_days)):
            has_y = ~np.isnan(y)
            tr = np.flatnonzero(in_range(pos, f["train"]) & has_y)
            va = in_range(pos, f["val"]) & has_y
            te = in_range(pos, f["test"])
            if len(tr) > MLP_MAX_ROWS:                      # sous-échantillon (graine fixe par fold)
                tr = np.sort(np.random.default_rng(1000 + k).choice(tr, MLP_MAX_ROWS, replace=False))
            sc = StandardScaler().fit(X[tr])                 # échelle apprise sur le train
            Xtr, Xva, Xte = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
            preds, ics, eps = [], [], []
            for s in MLP_SEEDS:
                net, ic, ep = self._fit_one(Xtr, y[tr], Xva, y[va], pos[va], s)
                preds.append(net.predict(Xte))
                ics.append(ic)
                eps.append(ep)
            pred[te] = np.mean(preds, axis=0)
            self.log_.append({"fold": k + 1, "test_start": dates[f["test"][0]].date(), "n_train": len(tr),
                              "epoques": eps, "val_ic": round(float(np.mean(ics)), 4)})
        wide = pd.Series(pred, index=panel.index).dropna().unstack("ticker")
        if self.verbose:
            print(f"[Réseau de neurones h={self.h}] {len(self.log_)} folds | époques retenues (1re graine) : "
                  f"{[l['epoques'][0] for l in self.log_]}")
        return 2 * xs_rank(wide)
