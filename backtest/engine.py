# backtest/engine.py
# ─────────────────────────────────────────────────────────────────────────────
# Moteur de backtest quotidien sur rendements SIMPLES, avec :
#   - poids cibles décidés à la clôture t, exécutés à la clôture t + EXECUTION_LAG ;
#   - dérive des poids entre deux rebalancements (pas de rebalancement implicite
#     quotidien gratuit) ;
#   - bande de non-transaction : une ligne dont l'écart à la cible est inférieur
#     à `band` n'est pas touchée (les autres absorbent la différence) ;
#   - coûts = turnover réel (cible − poids dérivés) × coût par unité échangée ;
#   - cash pour la part non investie ; actions sans rendement (NaN) = 0 %, signalé.
# Le résultat démarre à la 1re exécution : toutes les stratégies partageant les
# mêmes dates de rebalancement sont donc comparées sur exactement la même période.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from config import INITIAL_CAPITAL, TRANSACTION_COST, EXECUTION_LAG, NO_TRADE_BAND


class BacktestEngine:

    def __init__(
        self,
        initial_capital : float = INITIAL_CAPITAL,
        transaction_cost: float = TRANSACTION_COST,
        execution_lag   : int   = EXECUTION_LAG,
        cash_return     : float | pd.Series = 0.0,     # rendement JOURNALIER du cash (nombre ou série)
        band            : float = NO_TRADE_BAND,
    ):
        self.capital, self.cost, self.lag, self.cash_return, self.band = (
            initial_capital, transaction_cost, execution_lag, cash_return, band
        )

    def run(self, target_weights: pd.DataFrame, returns: pd.DataFrame, name: str = "Strategy",
            verbose: bool = True) -> pd.DataFrame:
        """
        target_weights : poids cibles aux dates de décision (index = dates de rebalancement)
        returns        : rendements simples journaliers (dates × tickers)
        Colonnes du résultat : portfolio_return (net), gross_return, transaction_costs,
        turnover, exposure, n_positions, nav.
        """
        tickers = [c for c in target_weights.columns if c in returns.columns]
        W, R    = target_weights[tickers].fillna(0.0), returns[tickers]
        dates   = R.index

        pos = dates.get_indexer(W.index)
        if (pos < 0).any():
            raise ValueError("Date de rebalancement absente de l'index des rendements.")
        exec_pos = pos + self.lag
        keep     = exec_pos < len(dates)
        if not keep.any():
            raise ValueError("Aucun rebalancement exécutable (décalage d'exécution trop grand).")
        targets = dict(zip(exec_pos[keep].tolist(), W.to_numpy()[keep]))

        Rv    = R.to_numpy(dtype=float)
        isnan = np.isnan(Rv)
        Rv    = np.where(isnan, 0.0, Rv)

        cash = (self.cash_return.reindex(dates).fillna(0.0).to_numpy() if isinstance(self.cash_return, pd.Series)
                else np.full(len(dates), float(self.cash_return)))
        start, T = int(exec_pos[keep].min()), len(dates)
        n = T - start
        gross, cost, turn, expo = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        npos  = np.zeros(n, dtype=int)
        w     = np.zeros(len(tickers))
        stuck = 0

        for i, t in enumerate(range(start, T)):
            g = float(w @ Rv[t]) + (1.0 - w.sum()) * cash[t]         # part non investie : taux sans risque
            stuck += int(((w > 0) & isnan[t]).sum())
            if g > -1.0:
                w = w * (1.0 + Rv[t]) / (1.0 + g)               # dérive des poids
            gross[i] = g
            if t in targets:
                tw      = self._apply_band(targets[t], w)
                turn[i] = np.abs(tw - w).sum()
                cost[i] = turn[i] * self.cost
                w       = tw.copy()
            expo[i], npos[i] = w.sum(), int((w > 1e-4).sum())

        net = (1.0 + gross) * (1.0 - cost) - 1.0
        nav = self.capital * np.cumprod(1.0 + net)
        out = pd.DataFrame({
            "portfolio_return" : net,
            "gross_return"     : gross,
            "transaction_costs": cost,
            "turnover"         : turn,
            "exposure"         : expo,
            "n_positions"      : npos,
            "nav"              : nav,
        }, index=dates[start:])

        msg = (f"[Backtest] '{name}' | {n} jours ({out.index[0].date()} → {out.index[-1].date()}) | "
               f"NAV finale {nav[-1]:,.0f} € | turnover {turn.sum() / n * 252:.1f}x/an | "
               f"coûts {cost.sum() / n * 252:.2%}/an")
        if verbose:
            print(msg)
        if stuck and verbose:
            print(f"[Backtest]   ⚠ {stuck} jours-positions détenues sans rendement disponible (traitées à 0 %)")
        return out

    def _apply_band(self, target: np.ndarray, current: np.ndarray) -> np.ndarray:
        """Garde les lignes proches de leur cible ; les lignes échangées absorbent l'écart
        pour que l'exposition totale reste celle de la cible."""
        if self.band <= 0:
            return target.copy()
        keep = (np.abs(target - current) < self.band) & (target > 0)
        out = np.where(keep, current, target)
        traded = ~keep & (target > 0)
        gap = target.sum() - out.sum()
        if traded.any() and out[traded].sum() > 0:
            out[traded] *= 1 + gap / out[traded].sum()
        return np.clip(out, 0.0, None)
