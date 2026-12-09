# utils/metrics.py
# ─────────────────────────────────────────────────────────────────────────────
# Métriques de performance (sur rendements SIMPLES journaliers) et de qualité de
# signal (IC). Sharpe et Sortino sont calculés sur les rendements excédentaires
# journaliers (définition standard ; taux sans risque constant de 2 % par an,
# le même que celui du cash) ; le Sharpe est accompagné d'un intervalle de
# confiance à 95 % (Lo 2002) pour mesurer l'incertitude d'un échantillon court.
# IC = corrélation de rang, par date, entre le signal et le rendement futur réalisé.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from config import RISK_FREE_RATE

TRADING_DAYS = 252


def _daily_rf(rf: float) -> float:
    return (1.0 + rf) ** (1.0 / TRADING_DAYS) - 1.0


def _excess(returns: pd.Series, rf) -> pd.Series:
    """Rendement excédentaire : rf est un taux annuel constant, ou une série de taux JOURNALIERS."""
    if isinstance(rf, pd.Series):
        return returns - rf.reindex(returns.index).ffill().fillna(0.0)
    return returns - _daily_rf(rf)


# ── Performance ───────────────────────────────────────────────────────────────
def annualized_return(returns: pd.Series) -> float:
    n = len(returns)
    return float((1.0 + returns).prod() ** (TRADING_DAYS / n) - 1.0) if n > 0 else np.nan


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    ex = _excess(returns, risk_free)
    sd = ex.std()
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def sharpe_ci(returns: pd.Series, risk_free: float = RISK_FREE_RATE, z: float = 1.96) -> tuple[float, float]:
    sr, n = sharpe_ratio(returns, risk_free), len(returns)
    if np.isnan(sr) or n < 2:
        return np.nan, np.nan
    sr_d = sr / np.sqrt(TRADING_DAYS)
    se   = np.sqrt(TRADING_DAYS) * np.sqrt((1.0 + 0.5 * sr_d ** 2) / n)
    return sr - z * se, sr + z * se


def sortino_ratio(returns: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    ex = _excess(returns, risk_free)
    dd = np.sqrt((np.minimum(ex, 0.0) ** 2).mean())          # semi-déviation sur toutes les dates
    return float(ex.mean() / dd * np.sqrt(TRADING_DAYS)) if dd > 0 else np.nan


def drawdown_series(returns: pd.Series) -> pd.Series:
    cum = (1.0 + returns).cumprod()
    return cum / cum.cummax() - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())


def calmar_ratio(returns: pd.Series) -> float:
    mdd = max_drawdown(returns)
    return float(annualized_return(returns) / abs(mdd)) if mdd != 0 else np.nan


def win_rate(returns: pd.Series) -> float:
    return float((returns > 0).mean())


def information_ratio(strategy: pd.Series, benchmark: pd.Series) -> float:
    common = strategy.index.intersection(benchmark.index)
    active = strategy.loc[common] - benchmark.loc[common]
    te = active.std() * np.sqrt(TRADING_DAYS)
    return float(active.mean() * TRADING_DAYS / te) if te > 1e-12 else np.nan


def compute_all_metrics(
    returns          : pd.Series,
    benchmark_returns: pd.Series | None = None,
    risk_free        : float = RISK_FREE_RATE,
    name             : str = "Strategy",
    result           : pd.DataFrame | None = None,
    benchmark_label  : str = "benchmark",
) -> pd.Series:
    lo, hi = sharpe_ci(returns, risk_free)
    m = {
        "Jours"                    : len(returns),
        "Rendement annualisé (%)"  : annualized_return(returns) * 100,
        "Volatilité annualisée (%)": annualized_volatility(returns) * 100,
        "Sharpe Ratio"             : sharpe_ratio(returns, risk_free),
        "Sharpe IC95% bas"         : lo,
        "Sharpe IC95% haut"        : hi,
        "Sortino Ratio"            : sortino_ratio(returns, risk_free),
        "Max Drawdown (%)"         : max_drawdown(returns) * 100,
        "Calmar Ratio"             : calmar_ratio(returns),
        "Win Rate (%)"             : win_rate(returns) * 100,
    }
    if benchmark_returns is not None:
        m[f"Information Ratio vs {benchmark_label}"] = information_ratio(returns, benchmark_returns)
    if result is not None and "turnover" in result:
        n = len(result)
        m["Turnover annuel (x)"]  = result["turnover"].sum() / n * TRADING_DAYS
        m["Coûts (%/an)"]         = result["transaction_costs"].sum() / n * TRADING_DAYS * 100
    return pd.Series(m, name=name).round(3)


def performance_table(
    strategies       : dict[str, pd.Series],
    benchmark_returns: pd.Series | None = None,
    risk_free        : float = RISK_FREE_RATE,
    results          : dict[str, pd.DataFrame] | None = None,
    benchmark_label  : str = "benchmark",
) -> pd.DataFrame:
    rows = [
        compute_all_metrics(r, benchmark_returns, risk_free, name,
                            (results or {}).get(name), benchmark_label)
        for name, r in strategies.items()
    ]
    return pd.DataFrame(rows).T



# ── Qualité d'un signal ───────────────────────────────────────────────────────
def ic_summary(ic: pd.Series, horizon: int) -> pd.Series:
    """IC moyen et t-stat. Les rendements à h jours se chevauchent, donc on ne
    compte que n / h observations indépendantes : t = IC moyen / écart-type × √(n/h)."""
    x = ic.dropna()
    return pd.Series({
        "IC moyen": x.mean(),
        "t-stat": x.mean() / x.std() * np.sqrt(len(x) / horizon),
        "% dates IC > 0": 100 * (x > 0).mean(),
        "Nb dates": len(x),
    })


def long_short_spread(score: pd.DataFrame, prices: pd.DataFrame, rebal: pd.DatetimeIndex,
                      lag: int = 1, q: float = 0.2) -> pd.Series:
    """Rendement (brut, sans contrainte) des 20 % d'actions les mieux classées moins
    les 20 % les moins bien classées, d'une exécution à la suivante (≈ 1 mois)."""
    idx = prices.index
    ex = idx.get_indexer(rebal) + lag
    out = {}
    for d, e0, e1 in zip(rebal[:-1], ex[:-1], ex[1:]):
        if e1 >= len(idx) or e0 < 0:
            continue
        s = score.loc[d].dropna()
        k = max(1, int(round(q * len(s))))
        hold = prices.iloc[e1] / prices.iloc[e0] - 1.0
        out[idx[e1]] = hold[s.nlargest(k).index].mean() - hold[s.nsmallest(k).index].mean()
    return pd.Series(out, name="long_short")


def ls_summary(x: pd.Series) -> pd.Series:
    x = x.dropna()
    return pd.Series({
        "Moyenne par mois (%)": 100 * x.mean(),
        "Annualisé (%)": 100 * ((1 + x.mean()) ** 12 - 1),
        "t-stat": x.mean() / x.std() * np.sqrt(len(x)),
        "% mois > 0": 100 * (x > 0).mean(),
        "Nb mois": len(x),
    })
