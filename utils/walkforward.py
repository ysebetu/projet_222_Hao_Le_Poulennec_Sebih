# utils/walkforward.py
# ─────────────────────────────────────────────────────────────────────────────
# Découpage walk-forward à fenêtre expansive avec embargo, et VÉRIFICATION de
# chaque fold. Positions de dates (début inclus, fin exclue) :
#   train = [0, T - h - V - h[   val = [T - h - V, T - h[   test = [T, T + step[
# Une ligne à la position p a une cible qui se termine en p + h. On exige donc :
#   dernière cible du train  <  première date de validation
#   dernière cible de la val <  première date de test
# Les bornes des folds ne dépendent que de min_train et step, pas de la longueur
# totale : ajouter des données futures ne modifie pas les folds passés.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd


def make_folds(n_dates: int, min_train: int, step: int, horizon: int, val_days: int) -> list[dict]:
    folds, start = [], min_train
    while start < n_dates:
        stop = min(start + step, n_dates)
        fit_end = start - horizon
        val_start = fit_end - val_days
        train_end = val_start - horizon
        if train_end <= 0:
            raise ValueError("Historique trop court pour min_train / val_days / horizon.")
        fold = {"train": (0, train_end), "val": (val_start, fit_end), "test": (start, stop)}
        check_fold(fold, horizon)
        folds.append(fold)
        start = stop
    return folds


def check_fold(fold: dict, horizon: int) -> None:
    """Lève une erreur si une cible du train ou de la validation déborde sur la période suivante."""
    (_, tr_end), (va_start, va_end), (te_start, _) = fold["train"], fold["val"], fold["test"]
    last_train_target = (tr_end - 1) + horizon
    last_val_target = (va_end - 1) + horizon
    assert last_train_target < va_start, f"fuite train→val : {last_train_target} >= {va_start}"
    assert last_val_target < te_start, f"fuite val→test : {last_val_target} >= {te_start}"


def in_range(pos: np.ndarray, rng: tuple[int, int]) -> np.ndarray:
    return (pos >= rng[0]) & (pos < rng[1])


def panel_positions(panel: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Dates uniques triées du panel et position de chaque ligne sur cet axe."""
    d = panel.index.get_level_values("date")
    dates = pd.DatetimeIndex(d.unique()).sort_values()
    return dates, dates.get_indexer(d)


def mean_daily_ic(pred: np.ndarray, target: np.ndarray, date_pos: np.ndarray) -> float:
    """IC de rang moyen par date (sélection interne sur la validation)."""
    df = pd.DataFrame({"p": pred, "y": target, "d": date_pos}).dropna()
    ic = df.groupby("d").apply(lambda g: g["p"].rank().corr(g["y"].rank()) if len(g) > 4 else np.nan)
    return float(ic.mean())
