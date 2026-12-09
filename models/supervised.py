# models/supervised.py
# ─────────────────────────────────────────────────────────────────────────────
# XGBoost « panel » en walk-forward : un seul modèle pour tous les titres,
# réentraîné tous les WF_STEP jours sur tout le passé disponible.
# Le nombre d'arbres est fixé par early stopping sur la validation interne
# (antérieure au test, avec embargo). Aucun identifiant de titre en feature.
# Signal rendu : rang transversal de la prédiction, dans [-1, 1].
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from config import XGBOOST_PARAMS, WF_MIN_TRAIN, WF_STEP, WF_VAL_DAYS
from features.build_features import xs_rank
from utils.walkforward import make_folds, in_range, panel_positions


class XGBoostPanelSignal:

    def __init__(self, horizon: int, params=XGBOOST_PARAMS, min_train=WF_MIN_TRAIN,
                 step=WF_STEP, val_days=WF_VAL_DAYS, verbose=True):
        self.h, self.params, self.min_train, self.step, self.val_days = horizon, params, min_train, step, val_days
        self.verbose = verbose
        self.log_: list[dict] = []
        self.feature_importance_ = None

    def generate_signal(self, panel: pd.DataFrame, features: list) -> pd.DataFrame:
        dates, pos = panel_positions(panel)
        X, y = panel[features].to_numpy(), panel["target"].to_numpy()
        pred, imp = np.full(len(panel), np.nan), np.zeros(len(features))
        folds = make_folds(len(dates), self.min_train, self.step, self.h, self.val_days)
        for k, f in enumerate(folds):
            has_y = ~np.isnan(y)
            tr, va = in_range(pos, f["train"]) & has_y, in_range(pos, f["val"]) & has_y
            te = in_range(pos, f["test"])
            model = XGBRegressor(**self.params, early_stopping_rounds=20, eval_metric="rmse", verbosity=0)
            model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
            pred[te] = model.predict(X[te])
            imp += model.feature_importances_
            self.log_.append({"fold": k + 1, "test_start": dates[f["test"][0]].date(),
                              "n_train": int(tr.sum()), "n_trees": model.best_iteration + 1})
        self.feature_importance_ = pd.Series(imp / len(folds), index=features).sort_values(ascending=False)
        wide = pd.Series(pred, index=panel.index).dropna().unstack("ticker")
        if self.verbose:
            print(f"[XGBoost h={self.h}] {len(folds)} folds | arbres : {[l['n_trees'] for l in self.log_]}")
        return 2 * xs_rank(wide)
