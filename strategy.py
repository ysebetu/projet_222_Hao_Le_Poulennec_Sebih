# strategy.py
# ─────────────────────────────────────────────────────────────────────────────
# La stratégie :
#   10 variables par action (comparées au secteur) → Ridge + XGBoost, réentraînés
#   tous les 3 mois sur le seul passé, + momentum 12-1 → moyenne des trois
#   signaux, lissée sur 20 jours → poids mensuels (softmax, plafond 5 %)
#   → exposition ajustée par le VIX (ciblage de volatilité) → backtest
#   (exécution le lendemain, bande de non-transaction, coûts 10 pb, cash au
#   taux sans risque de 2 %).
# Le test d'ablation (ablation.py) réutilise ces fonctions en changeant un
# élément à la fois.
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
from config import (TARGET_HORIZON, REBALANCE_FREQ, SOFTMAX_TEMPERATURE, FEATURES, NO_TRADE_BAND,
                    TRANSACTION_COST)
from features.build_features import build_panel
from models.linear import RidgePanelSignal
from models.supervised import XGBoostPanelSignal
from models.vol_target import vol_target_exposure
from signals.combine import combine, smooth
from portfolio.weights import PortfolioConstructor
from backtest.engine import BacktestEngine


def compute_signals(data: dict, h: int = TARGET_HORIZON, verbose: bool = True) -> dict:
    """Panel, signaux hors échantillon, score combiné et exposition (VIX)."""
    panel, features = build_panel(data, h, ticker_features=FEATURES, use_market=False, verbose=verbose)
    fwd = panel["fwd_ret"].unstack("ticker")
    models = {"Ridge": RidgePanelSignal(h, verbose=verbose), "XGBoost": XGBoostPanelSignal(h, verbose=verbose)}
    signals = {k: m.generate_signal(panel, features) for k, m in models.items()}
    # momentum 12-1 (rang relatif au secteur), sur les mêmes dates que les modèles
    signals["Momentum 12-1"] = 2 * panel["mom12_1"].unstack("ticker").reindex(signals["Ridge"].index)
    score = smooth(combine(signals), h)
    exposure = vol_target_exposure(data["macro"]["vix"])
    return {"panel": panel, "features": features, "fwd": fwd, "signals": signals,
            "momentum": signals["Momentum 12-1"], "score": score, "models": models, "exposure": exposure}


def backtest_score(data: dict, score: pd.DataFrame, exposure: pd.Series | None = None,
                   temperature: float = SOFTMAX_TEMPERATURE, freq: str = REBALANCE_FREQ,
                   band: float = NO_TRADE_BAND, cost: float = TRANSACTION_COST, name: str = "",
                   verbose: bool = False):
    """Poids à partir d'un score, puis backtest. Renvoie (poids, résultat)."""
    univ = data["members"].reindex(index=score.index, columns=score.columns, fill_value=False)
    w = PortfolioConstructor(freq, temperature=temperature).compute_weights(score, exposure, universe=univ)
    engine = BacktestEngine(transaction_cost=cost, band=band, cash_return=data["rf"])
    return w, engine.run(w, data["ret"], name, verbose=verbose)


def equal_weight(data: dict, dates: pd.DatetimeIndex, verbose: bool = False):
    w = PortfolioConstructor.equal_weight(data["members"], dates)
    return w, BacktestEngine(cash_return=data["rf"]).run(w, data["ret"], "Équipondéré", verbose=verbose)
