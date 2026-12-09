# models/unsupervised.py
# ─────────────────────────────────────────────────────────────────────────────
# Régimes de marché par K-Means, utilisés comme OVERLAY d'exposition .
# À chaque fold : état du marché (volatilité 20 j, momentum 20 j, drawdown 60 j
# de la moyenne équipondérée des membres), standardisation et K-Means ajustés
# sur le passé seul ; un régime dont le rendement de marché à h jours a été
# négatif EN MOYENNE SUR LE PASSÉ reçoit l'exposition RISK_OFF_EXPOSURE.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from config import N_CLUSTERS, RISK_OFF_EXPOSURE, SEED


class MarketRegimeModel:

    def __init__(self, horizon: int, n_clusters=N_CLUSTERS, risk_off=RISK_OFF_EXPOSURE, min_obs=30):
        self.h, self.k, self.risk_off, self.min_obs = horizon, n_clusters, risk_off, min_obs

    def _state(self, returns, members):
        r = returns.where(members)
        mkt = r.mean(axis=1)
        level = (1 + mkt.fillna(0.0)).cumprod()
        state = pd.DataFrame({
            "vol": mkt.rolling(20).std(),
            "mom": np.expm1(np.log1p(mkt).rolling(20).sum()),
            "dd": level / level.rolling(60).max() - 1.0,
        })
        fwd = np.expm1(np.log1p(mkt).rolling(self.h).sum().shift(-self.h))   # t+1 … t+h
        return state, fwd

    def exposure(self, returns: pd.DataFrame, members: pd.DataFrame, dates: pd.DatetimeIndex,
                 folds: list[dict]) -> pd.Series:
        state, fwd = self._state(returns, members)
        state, fwd = state.reindex(dates), fwd.reindex(dates)
        out = pd.Series(1.0, index=dates[folds[0]["test"][0]:])
        for f in folds:
            fit = slice(0, f["val"][1])             # train + val : cibles terminées avant le test
            Xf, yf = state.iloc[fit], fwd.iloc[fit]
            ok = Xf.notna().all(axis=1) & yf.notna()
            sc = StandardScaler().fit(Xf[ok])
            km = KMeans(self.k, random_state=SEED, n_init=10).fit(sc.transform(Xf[ok]))
            st = pd.DataFrame({"c": km.labels_, "f": yf[ok].to_numpy()}).groupby("c")["f"].agg(["count", "mean"])
            expo = {c: 1.0 if (r["count"] < self.min_obs or r["mean"] > 0) else self.risk_off
                    for c, r in st.iterrows()}
            t0, t1 = f["test"]
            Xt = state.iloc[t0:t1]
            okt = Xt.notna().all(axis=1)
            e = pd.Series(1.0, index=Xt.index)
            if okt.any():
                e.loc[okt] = [expo[c] for c in km.predict(sc.transform(Xt[okt]))]
            out.loc[Xt.index] = e
        return out
