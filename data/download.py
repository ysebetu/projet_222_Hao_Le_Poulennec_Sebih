# data/download.py
# ─────────────────────────────────────────────────────────────────────────────
# Téléchargement des données Yahoo Finance (appelé automatiquement par
# data/loader.py si les fichiers n'existent pas, ou si FORCE_RELOAD = True).
# Fichiers produits :
#   data/ohlcv.csv       par ticker et par jour : ouverture, plus haut, plus bas,
#                        clôture, clôture ajustée (dividendes), volume, dividende
#   data/macro.csv       indice CAC 40, VIX, taux US 10 ans
#   data/couverture.csv  pour chaque ticker : statut, première / dernière date
# Téléchargement PAR LOTS de 50 tickers, chaque lot enregistré dès qu'il est
# fini : si Yahoo bloque ou si le PC s'éteint, relancer reprend où on s'était
# arrêté. Sociétés radiées absentes de Yahoo : notées « introuvable ».
# ─────────────────────────────────────────────────────────────────────────────

import glob
import logging
import os
import re
import time
import pandas as pd
from config import START_DATE
from data import cac40_history as cac

# un an avant le début de l'étude, pour calculer les premières variables
START = (pd.Timestamp(START_DATE) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
LOT = 50
FIELDS = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
          "Adj Close": "adj_close", "Volume": "volume", "Dividends": "dividend"}
RATE = ("rate limit", "rate-limit", "too many", "429", "timed out", "timeout", "connection", "curl", "ssl")   # Yahoo bloque
_yf_log = logging.getLogger("yfinance")      # messages de yfinance : capturés, pas affichés
_yf_log.setLevel(logging.ERROR)
_yf_log.propagate = False
_yf_log.addHandler(logging.NullHandler())
STATUS_PATH = os.path.join(cac.LOTS_DIR, "statut.csv")
META_PATH = os.path.join(cac.LOTS_DIR, "debut.txt")         # date de début des lots en cours
DONE_PATH = cac.OHLCV_PATH + ".debut"                         # date de début du fichier complet


def _write_csv(df: pd.DataFrame, path: str, index: bool = True) -> None:
    tmp = path + ".tmp"
    df.to_csv(tmp, index=index)
    os.replace(tmp, path)


class _Capture(logging.Handler):
    """Récupère les messages d'erreur de yfinance (« ['AAA', 'BBB']: YFRateLimitError(...) »)."""
    def __init__(self):
        super().__init__(logging.ERROR)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _download(tickers: list[str]) -> tuple[dict, dict]:
    """Un lot → ({ticker: DataFrame}, {ticker: message d'erreur Yahoo}).
    Un ticker témoin (toujours coté) est ajouté : s'il échoue, c'est que Yahoo bloque."""
    import yfinance as yf
    log = logging.getLogger("yfinance")
    cap = _Capture()
    log.addHandler(cap)
    query = list(dict.fromkeys(tickers + [cac.TEST_TICKER]))
    try:
        raw = yf.download(query, start=START, auto_adjust=False, actions=True, progress=False,
                          group_by="ticker", threads=True)
    except Exception as e:                                   # tout le lot a échoué
        return {}, {t: str(e) for t in tickers}
    finally:
        log.removeHandler(cap)
    errors = {t: str(e) for t, e in getattr(yf.shared, "_ERRORS", {}).items()}
    for msg in cap.messages:
        for line in msg.splitlines():
            m = re.match(r"\s*\[(.*?)\]:\s*(.*)", line)
            if m:
                for t in re.findall(r"'([^']+)'", m.group(1)):
                    errors[t] = m.group(2)
    out = {}
    for t in query:
        if isinstance(raw.columns, pd.MultiIndex):
            if t not in raw.columns.get_level_values(0):
                continue
            df = raw[t].copy()
        else:
            df = raw.copy()
        df = df.rename(columns=FIELDS)
        df = df[[c for c in FIELDS.values() if c in df.columns]]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.dropna(subset=["close"])
        if len(df):
            out[t] = df
    if cac.TEST_TICKER not in out:                             # le témoin échoue : Yahoo bloque
        errors.update({t: "rate limit (témoin sans données)" for t in tickers if t not in out})
    if cac.TEST_TICKER not in tickers:
        out.pop(cac.TEST_TICKER, None)
    return out, errors


def _status() -> pd.DataFrame:
    if os.path.exists(STATUS_PATH):
        return pd.read_csv(STATUS_PATH)
    return pd.DataFrame(columns=["ticker", "statut", "debut", "fin", "nb_jours", "lot"])


def _prices(tickers: list[str]) -> None:
    """Télécharge les tickers pas encore traités, lot par lot (reprise automatique)."""
    os.makedirs(cac.LOTS_DIR, exist_ok=True)
    st = _status()
    todo = [t for t in tickers if t not in set(st["ticker"])]
    if not todo:
        return
    n_lots = (len(todo) + LOT - 1) // LOT
    print(f"[Téléchargement] {len(todo)} tickers à télécharger en {n_lots} lots "
          f"({len(tickers) - len(todo)} déjà faits)…")
    for k in range(n_lots):
        lot = todo[k * LOT:(k + 1) * LOT]
        got, blocked = {}, list(lot)
        for attempt in range(3):                       # on ne réessaie que si Yahoo bloque
            data, errors = _download(blocked)
            got.update(data)
            blocked = [t for t in blocked if t not in data
                       and any(m in errors.get(t, "").lower() for m in RATE)]
            if not blocked:
                break
            time.sleep(30 * (attempt + 1))
        lot_id = len(glob.glob(os.path.join(cac.LOTS_DIR, "lot_*.csv"))) + 1
        if got:
            frames = [df.assign(ticker=t) for t, df in got.items()]
            _write_csv(pd.concat(frames).rename_axis("date").reset_index(),
                       os.path.join(cac.LOTS_DIR, f"lot_{lot_id:03d}.csv"), index=False)
        rows = []
        for t in lot:
            if t in blocked:                           # sera retenté au prochain lancement
                continue
            df = got.get(t)
            rows.append({"ticker": t, "statut": "ok" if df is not None else "introuvable (radiée ?)",
                         "debut": df.index.min().date() if df is not None else None,
                         "fin": df.index.max().date() if df is not None else None,
                         "nb_jours": len(df) if df is not None else 0, "lot": lot_id})
        st = pd.concat([st, pd.DataFrame(rows)], ignore_index=True)
        _write_csv(st, STATUS_PATH, index=False)
        print(f"  lot {k + 1}/{n_lots} : {len(got)}/{len(lot)} tickers avec des données")
        if blocked:
            raise RuntimeError(
                "Yahoo Finance limite les requêtes. Ce qui est fait est enregistré :\n"
                "  attends 15-30 minutes puis relance `python main.py`, le téléchargement reprendra ici.\n"
                "  Si ça persiste : pip install -U yfinance")
        time.sleep(2)


def telecharger() -> None:
    import yfinance as yf
    tickers = sorted({t for lst in cac.TICKERS.values() for t in lst})
    print(f"[Téléchargement] CAC 40 — yfinance {yf.__version__} — test de connexion ({cac.TEST_TICKER})…")
    if not _download([cac.TEST_TICKER])[0]:
        raise RuntimeError(
            f"Yahoo Finance ne renvoie aucune donnée, même pour {cac.TEST_TICKER}.\n"
            "  1) Mets yfinance à jour :  pip install -U yfinance\n"
            "  2) Si ça persiste, Yahoo limite tes requêtes : attends 15-30 minutes puis relance.")
    if os.path.exists(cac.LOTS_DIR) and (not os.path.exists(META_PATH) or open(META_PATH).read().strip() != START):
        import shutil                                         # lots d'une autre période : on repart de zéro
        shutil.rmtree(cac.LOTS_DIR, ignore_errors=True)
    os.makedirs(cac.LOTS_DIR, exist_ok=True)
    open(META_PATH, "w").write(START)
    _prices(tickers)

    st = _status()
    ok = set(st.loc[st["statut"] == "ok", "ticker"])
    current = [t for n in cac.CURRENT for t in cac.TICKERS[n]]
    share = sum(t in ok for t in current) / len(current)
    absents = [n for n in cac.CURRENT if not any(t in ok for t in cac.TICKERS[n])]
    if absents:
        # des membres actuels sans données : Yahoo a sans doute mal répondu → on les retentera
        retry = {t for n in absents for t in cac.TICKERS[n]}
        _write_csv(st[~st["ticker"].isin(retry)], STATUS_PATH, index=False)
        raise RuntimeError(f"Téléchargement incomplet ({len(absents)} membres actuels sans données : "
                           f"{', '.join(absents[:10])}…). Yahoo limite sans doute tes requêtes :\n"
                           "  attends 15-30 minutes puis relance (reprise automatique). "
                           "Sinon : pip install -U yfinance")

    macro = {}
    for name, t in {**cac.INDEX_TICKERS, **cac.MACRO_TICKERS}.items():         # CAC 40 et marchés
        got, _ = _download([t])
        print(f"  [marché] {name:9s} {t:10s} {'ok' if got else 'échec'}")
        if got:
            macro[name] = got[t]["close"]
    lots = sorted(glob.glob(os.path.join(cac.LOTS_DIR, "lot_*.csv")))
    ohlcv = pd.concat([pd.read_csv(f) for f in lots], ignore_index=True)
    ohlcv = ohlcv.drop_duplicates(["ticker", "date"], keep="last")
    _write_csv(ohlcv, cac.OHLCV_PATH, index=False)
    _write_csv(pd.DataFrame(macro).sort_index().rename_axis("date"), cac.MACRO_PATH)
    _write_csv(st.set_index("ticker"), cac.COVER_PATH)
    open(DONE_PATH, "w").write(START)
    print(f"[Téléchargement] ✓ {len(ok)} tickers sur {len(tickers)} avec des données "
          f"({share:.0%} des membres actuels) → {cac.OHLCV_PATH}")


if __name__ == "__main__":                                    # python -m data.download : force la mise à jour
    import shutil
    shutil.rmtree(cac.LOTS_DIR, ignore_errors=True)            # repart de zéro
    telecharger()
