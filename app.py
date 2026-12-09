# app.py
# ─────────────────────────────────────────────────────────────────────────────
# Application interactive, après python main.py. Lancer : streamlit run app.py
# (ou python app.py, ou le bouton Exécuter de VS Code).
# Dans le panneau de gauche, on coche ou décoche les éléments de la stratégie
# (signaux, jeu de variables, comparaison au secteur, lissage, overlay,
# paramètres du portefeuille, période), puis on clique sur « Lancer le backtest ».
# Le portefeuille et le backtest sont recalculés à partir des signaux déjà
# calculés par main.py (results/app_donnees.pkl) : les modèles ne sont pas
# réentraînés. Le bouton « Relancer tous les calculs » relance main.py
# (téléchargement si besoin, modèles, ablation) puis recharge l'application.
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import subprocess
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

import pandas as pd
import altair as alt
import streamlit as st

# Lancé avec « python app.py » (bouton Exécuter de VS Code) : on relance avec Streamlit,
# ce qui ouvre l'application dans le navigateur.
if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
        sys.exit(stcli.main())

from config import (TARGET_HORIZON, SOFTMAX_TEMPERATURE, MAX_WEIGHT_PER_ASSET, NO_TRADE_BAND,
                    TRANSACTION_COST, RISK_FREE_RATE, RESULTS_PATH)
from signals.combine import combine, smooth
from portfolio.weights import PortfolioConstructor, rebalance_dates
from backtest.engine import BacktestEngine
from utils.metrics import compute_all_metrics
from utils.metrics import compute_all_metrics, drawdown_series

H = TARGET_HORIZON
PATH = os.path.join(RESULTS_PATH, "app_donnees.pkl")
LOGO = os.path.join("assets", "logo_dauphine.png")

# Palette (bleu Dauphine + couleurs d'accompagnement)
BLEU, BLEU_CLAIR, VERT, ORANGE, ROUGE, GRIS = "#314488", "#9AAAD8", "#2E9E6B", "#E8963A", "#D1495B", "#5B6478"
ENCRE = "#1B2340"
COULEURS = {"Votre stratégie": BLEU, "Stratégie de référence": BLEU_CLAIR, "Équipondéré": VERT,
            "Momentum 12-1 seul": ORANGE, "VIX (veille)": BLEU, "VIX normal": ORANGE,
            "VIX": BLEU, "K-Means": ORANGE, "Stratégie": BLEU}

MOM, NN = "Momentum 12-1", "Réseau de neurones"
SIGNAUX = ["Ridge", "XGBoost", MOM, NN]
OVERLAYS = {"VIX — ciblage de volatilité": "VIX", "K-Means — régimes de marché": "K-Means", "Aucun": None}
COLS = {"Rendement annualisé (%)": "Rendement (%)", "Volatilité annualisée (%)": "Volatilité (%)",
        "Sharpe Ratio": "Sharpe", "Max Drawdown (%)": "Perte max. (%)",
        "Information Ratio vs Équipondéré": "Ratio d'info. vs EW", "Turnover annuel (x)": "Rotation (x/an)",
        "Coûts (%/an)": "Coûts (%/an)"}

st.set_page_config(page_title="Sélection d'actions — CAC 40", layout="wide")

# ── Style ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
  #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{display: none;}}
  .stApp {{background: #F6F7FB;}}
  .block-container {{padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1400px;}}
  h1, h2, h3, h4 {{color: {ENCRE}; letter-spacing: -0.01em;}}
  /* panneau latéral */
  [data-testid="stSidebar"] {{background: #FFFFFF; border-right: 1px solid #E4E7F0;}}
  [data-testid="stSidebar"] [data-testid="stForm"] {{border: none; padding: 0;}}
  .etiquette {{font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
               color: {GRIS}; margin: 1.1rem 0 .35rem 0;}}
  [data-testid="stFormSubmitButton"] button, .stButton button {{width: 100%; border-radius: 10px;
               font-weight: 600; padding: .55rem 0;}}
  /* en-tête */
  .entete {{display: flex; align-items: center; gap: 1.2rem; margin-bottom: .2rem;}}
  .titre {{font-size: 1.65rem; font-weight: 750; color: {ENCRE}; line-height: 1.2;}}
  .soustitre {{color: {GRIS}; font-size: .92rem; margin-top: .15rem;}}
  /* puces de configuration */
  .puces {{display: flex; flex-wrap: wrap; gap: .4rem; margin: .9rem 0 1.1rem 0;}}
  .puce {{background: #FFFFFF; border: 1px solid #E4E7F0; border-radius: 999px; padding: .2rem .75rem;
          font-size: .82rem; color: {ENCRE};}}
  .puce b {{color: {BLEU}; font-weight: 600;}}
  /* cartes d'indicateurs */
  .cartes {{display: grid; grid-template-columns: repeat(5, 1fr); gap: .9rem; margin-bottom: 1.2rem;}}
  .carte {{background: #FFFFFF; border: 1px solid #E4E7F0; border-radius: 14px; padding: .95rem 1.1rem;
           box-shadow: 0 1px 2px rgba(27,35,64,.04);}}
  .carte .lab {{font-size: .72rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; color: {GRIS};}}
  .carte .val {{font-size: 1.75rem; font-weight: 750; color: {ENCRE}; margin: .25rem 0 .3rem 0;}}
  .carte .delta {{display: inline-block; font-size: .78rem; font-weight: 600; border-radius: 999px; padding: .08rem .55rem;}}
  .bon {{background: #E6F5EE; color: #1E7D52;}} .mauvais {{background: #FBE9EC; color: #B23A4B;}}
  .neutre {{background: #EEF0F6; color: {GRIS};}}
  /* onglets */
  .stTabs [data-baseweb="tab-list"] {{gap: 1.6rem; border-bottom: 1px solid #E4E7F0;}}
  .stTabs [data-baseweb="tab"] {{background: transparent; padding: .5rem 0; font-weight: 600; color: {GRIS};}}
  .stTabs [aria-selected="true"] {{color: {BLEU} !important;}}
  .stTabs [data-baseweb="tab-highlight"] {{background-color: {BLEU}; height: 2px;}}
  /* blocs */
  [data-testid="stDataFrame"] {{border: 1px solid #E4E7F0; border-radius: 12px; overflow: hidden;}}
  .note {{color: {GRIS}; font-size: .85rem; line-height: 1.45;}}
  .soustitre-bloc {{font-size: 1.02rem; font-weight: 700; color: {ENCRE}; margin: 1rem 0 .3rem 0;}}
</style>""", unsafe_allow_html=True)


# ── Données et calculs (gardés en mémoire) ───────────────────────────────────
@st.cache_resource(show_spinner="Chargement des données…")
def charger():
    D = pd.read_pickle(PATH)
    D["ret"] = D["ret"].astype(float)
    return D


def relancer_main():
    """Relance python main.py et affiche son journal en direct. Renvoie True si tout s'est bien passé."""
    st.markdown("<div class='soustitre-bloc'>Relance de tous les calculs</div>", unsafe_allow_html=True)
    st.caption("Téléchargement des données si nécessaire, entraînement des modèles, backtests et étude "
               "d'ablation. Comptez plusieurs dizaines de minutes ; ne fermez pas cette page.")
    zone = st.empty()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}
    proc = subprocess.Popen([sys.executable, "-u", "main.py"], cwd=PROJECT_DIR, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
    lignes = []
    for ligne in proc.stdout:
        lignes.append(ligne.rstrip())
        zone.code("\n".join(lignes[-22:]), language=None)
    proc.wait()
    return proc.returncode == 0


if st.session_state.pop("relancer", False):
    with st.spinner("Calcul en cours…"):
        ok = relancer_main()
    if ok:
        st.cache_resource.clear()
        st.session_state.clear()
        st.session_state["message"] = "Calculs terminés : l'application utilise les nouveaux résultats."
        st.rerun()
    st.error("Le calcul s'est arrêté avec une erreur : voir le journal ci-dessus.")
    st.stop()

if not os.path.exists(PATH):
    st.warning("Les données de l'application n'existent pas encore. Lancez tous les calculs "
               "(python main.py) : cela peut prendre plusieurs dizaines de minutes.")
    if st.button("Lancer tous les calculs", type="primary"):
        st.session_state["relancer"] = True
        st.rerun()
    st.stop()
D = charger()


def sources(variables: str, secteur: bool) -> dict:
    return D["sans_secteur"] if not secteur else D["signaux"][variables]


@st.cache_resource(show_spinner="Calcul du portefeuille et du backtest…", max_entries=40)
def backtest(signaux: tuple, variables: str, secteur: bool, lissage: bool, overlay, freq: str,
             T: float, cap: float, band: float, cost: float):
    src = sources(variables, secteur)
    score = combine({k: src[k].astype(float) for k in signaux})
    if lissage:
        score = smooth(score, H)
    expo = D["expositions"][overlay] if overlay else None
    univ = D["members"].reindex(index=score.index, columns=score.columns, fill_value=False)
    w = PortfolioConstructor(freq, temperature=T, cap=cap).compute_weights(score, expo, universe=univ)
    res = BacktestEngine(transaction_cost=cost, band=band, cash_return=D["rf"]).run(w, D["ret"], "x", verbose=False)
    return score, w, res


@st.cache_resource(show_spinner=False)
def equipondere():
    dates = rebalance_dates(backtest(**REF)[0].index, "M")
    w = PortfolioConstructor.equal_weight(D["members"], dates)
    return w, BacktestEngine(cash_return=D["rf"]).run(w, D["ret"], "EW", verbose=False)


REF = dict(signaux=("Ridge", "XGBoost", MOM), variables="Les 10 variables", secteur=True, lissage=True,
           overlay="VIX", freq="M", T=SOFTMAX_TEMPERATURE, cap=MAX_WEIGHT_PER_ASSET, band=NO_TRADE_BAND,
           cost=TRANSACTION_COST)
MOM_SEUL = dict(signaux=(MOM,), variables="Les 10 variables", secteur=True, lissage=True, overlay=None, freq="M",
                T=SOFTMAX_TEMPERATURE, cap=MAX_WEIGHT_PER_ASSET, band=NO_TRADE_BAND, cost=TRANSACTION_COST)


# ── Mise en forme ────────────────────────────────────────────────────────────
def texte(df: pd.DataFrame, dec: int) -> pd.DataFrame:
    """Nombres mis en forme (« — » pour une valeur manquante)."""
    f = lambda x: "—" if pd.isna(x) else f"{x:.{dec}f}"
    return df.map(f) if hasattr(df, "map") else df.applymap(f)


def style(chart):
    return (chart.configure_axis(grid=True, gridColor="#ECEEF5", domain=False, tickColor="#ECEEF5",
                                 labelColor=GRIS, titleColor=GRIS, labelFontSize=11, titleFontSize=11,
                                 titleFontWeight="normal")
            .configure_view(strokeWidth=0)
            .configure_legend(labelColor=ENCRE, labelFontSize=12, symbolType="circle", symbolSize=70))


def courbes(df: pd.DataFrame, titre_y: str, hauteur: int = 300, pointilles: tuple = ()):
    long = df.rename_axis("Date").reset_index().melt("Date", var_name="Série", value_name="v").dropna()
    noms = list(df.columns)
    ch = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y")),
        y=alt.Y("v:Q", title=titre_y, scale=alt.Scale(zero=False)),
        color=alt.Color("Série:N", sort=noms, scale=alt.Scale(domain=noms, range=[COULEURS.get(n, ROUGE) for n in noms]),
                        legend=alt.Legend(orient="top", title=None, direction="horizontal")),
        strokeDash=alt.StrokeDash("Série:N", sort=noms, legend=None,
                                  scale=alt.Scale(domain=noms, range=[[5, 4] if n in pointilles else [1, 0] for n in noms])),
        tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), "Série:N", alt.Tooltip("v:Q", format=".1f")],
    ).properties(height=hauteur, width="container")
    return style(ch)


def barres_h(serie: pd.Series, titre_x: str):
    d = serie.rename("v").rename_axis("nom").reset_index()
    ch = alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=14).encode(
        y=alt.Y("nom:N", sort=None, title=None),
        x=alt.X("v:Q", title=titre_x),
        color=alt.condition(alt.datum.v >= 0, alt.value(BLEU), alt.value(ROUGE)),
        tooltip=["nom:N", alt.Tooltip("v:Q", format="+.3f")],
    ).properties(height=max(160, 24 * len(d)), width="container")
    return style(ch)


def carte(label, valeur, delta=None, sens=+1, unite=""):
    """Carte d'indicateur ; sens = +1 si une hausse est bonne, -1 si une baisse est bonne."""
    pastille = ""
    if delta is not None:
        cls = "neutre" if abs(delta) < 1e-9 else ("bon" if delta * sens > 0 else "mauvais")
        pastille = f"<span class='delta {cls}'>{delta:+.2f}{unite} vs référence</span>"
    return f"<div class='carte'><div class='lab'>{label}</div><div class='val'>{valeur}</div>{pastille}</div>"


def bloc(titre):
    st.markdown(f"<div class='soustitre-bloc'>{titre}</div>", unsafe_allow_html=True)


# ── En-tête ──────────────────────────────────────────────────────────────────
e1, e2 = st.columns([1, 6])
if os.path.exists(LOGO):
    e1.image(LOGO)
e2.markdown("""<div class='titre'>Sélection d'actions du CAC 40 par apprentissage automatique</div>
<div class='soustitre'>Master 222 Gestion d'Actifs · Université Paris Dauphine-PSL ·
Yanis Sebih, Victor Hao, Nathan Le Poulennec</div>""", unsafe_allow_html=True)
if "message" in st.session_state:
    st.success(st.session_state.pop("message"))

# ── Panneau de gauche ────────────────────────────────────────────────────────
_, w_ref, res_ref = backtest(**REF)
deb_max, fin_max = res_ref.index[0].date(), res_ref.index[-1].date()
if "params" not in st.session_state:
    st.session_state.params = dict(REF, periode=(deb_max, fin_max),
                                   comparer=["Stratégie de référence", "Équipondéré"])

with st.sidebar:
    st.markdown("### Construire la stratégie")
    st.caption("Faites vos choix, puis lancez le backtest.")
    with st.form("parametres", border=False):
        st.markdown("<div class='etiquette'>Signaux</div>", unsafe_allow_html=True)
        choix = [k for k, defaut in zip(SIGNAUX, [True, True, True, False]) if st.checkbox(k, value=defaut)]
        st.markdown("<div class='etiquette'>Variables des modèles</div>", unsafe_allow_html=True)
        secteur = st.toggle("Comparer chaque action à son secteur", value=True)
        variables = st.selectbox("Jeu de variables", list(D["signaux"].keys()),
                                 help="Ridge et XGBoost réentraînés par main.py avec ce jeu de variables "
                                      "(avec la comparaison au secteur).")
        st.markdown("<div class='etiquette'>Combinaison</div>", unsafe_allow_html=True)
        lissage = st.toggle("Lisser le score sur 20 jours", value=True)
        st.markdown("<div class='etiquette'>Overlay</div>", unsafe_allow_html=True)
        overlay = OVERLAYS[st.radio("Exposition aux actions", list(OVERLAYS.keys()), index=0,
                                    label_visibility="collapsed")]
        st.markdown("<div class='etiquette'>Portefeuille</div>", unsafe_allow_html=True)
        freq = {"Mensuel": "M", "Trimestriel": "Q"}[st.radio("Rebalancement", ["Mensuel", "Trimestriel"],
                                                             horizontal=True)]
        T = st.slider("Température du softmax", 0.5, 6.0, float(SOFTMAX_TEMPERATURE), 0.5,
                      help="Plus elle est élevée, plus les paris sur les meilleures actions sont marqués.")
        cap = st.slider("Plafond par action (%)", 3, 20, int(round(MAX_WEIGHT_PER_ASSET * 100)), 1) / 100
        cost = st.slider("Coûts de transaction (pb)", 0, 30, int(round(TRANSACTION_COST * 1e4)), 1) / 1e4
        band = NO_TRADE_BAND if st.toggle(f"Bande de non-transaction ({NO_TRADE_BAND:.1%})", value=True) else 0.0
        st.markdown("<div class='etiquette'>Période et comparaisons</div>", unsafe_allow_html=True)
        periode = st.slider("Période", min_value=deb_max, max_value=fin_max, value=(deb_max, fin_max),
                            format="MM/YYYY")
        comparer = st.multiselect("Comparer avec", ["Stratégie de référence", "Équipondéré", "Momentum 12-1 seul"],
                                  default=["Stratégie de référence", "Équipondéré"])
        st.write("")
        lancer = st.form_submit_button("Lancer le backtest", type="primary")

    st.markdown("<div class='etiquette'>Données</div>", unsafe_allow_html=True)
    with st.expander("Relancer tous les calculs"):
        st.markdown("<p class='note'>Relance <code>main.py</code> : modèles, backtests et étude d'ablation. "
                    "Plusieurs dizaines de minutes.</p>", unsafe_allow_html=True)
        if st.button("Relancer main.py"):
            st.session_state["relancer"] = True
            st.rerun()
    st.markdown(f"<p class='note'>Taux sans risque : {RISK_FREE_RATE:.0%} par an (proxy). Les modèles ne sont "
                "pas réentraînés par le backtest : l'application recombine leurs prévisions.</p>",
                unsafe_allow_html=True)

if lancer:
    src = sources(variables, secteur)
    dispo = [k for k in choix if k in src]
    if not dispo:
        st.sidebar.error("Cochez au moins un signal disponible.")
    else:
        st.session_state.params = dict(signaux=tuple(dispo), variables=variables if secteur else "Les 10 variables",
                                       secteur=secteur, lissage=lissage, overlay=overlay, freq=freq, T=T, cap=cap,
                                       band=band, cost=cost, periode=periode, comparer=comparer)
        st.session_state.ignores = [k for k in choix if k not in src]
for k in st.session_state.get("ignores", []):
    st.sidebar.warning(f"{k} n'existe qu'avec les 10 variables comparées au secteur : ignoré.")

# ── Calculs ──────────────────────────────────────────────────────────────────
P = st.session_state.params
score, w, res = backtest(**{k: P[k] for k in REF})
series = {"Votre stratégie": res, "Stratégie de référence": res_ref, "Équipondéré": equipondere()[1],
          "Momentum 12-1 seul": backtest(**MOM_SEUL)[2]}
a, b = pd.Timestamp(P["periode"][0]), pd.Timestamp(P["periode"][1])
noms = ["Votre stratégie"] + P["comparer"]
rets = {n: series[n]["portfolio_return"].loc[a:b] for n in noms}
ew = series["Équipondéré"]["portfolio_return"].loc[a:b]

puces = [("Signaux", " + ".join(P["signaux"])),
         ("Variables", P["variables"] if P["secteur"] else "10, sans secteur"),
         ("Lissage", "oui" if P["lissage"] else "non"), ("Overlay", P["overlay"] or "aucun"),
         ("Rebalancement", "mensuel" if P["freq"] == "M" else "trimestriel"), ("Température", f"{P['T']:g}"),
         ("Plafond", f"{P['cap']:.0%}"), ("Coûts", f"{P['cost'] * 1e4:.0f} pb"),
         ("Période", f"{a:%m/%Y} → {b:%m/%Y}")]
st.markdown("<div class='puces'>" + "".join(f"<span class='puce'>{k} <b>{v}</b></span>" for k, v in puces)
            + "</div>", unsafe_allow_html=True)

m = {n: compute_all_metrics(rets[n], ew, RISK_FREE_RATE, n, series[n].loc[a:b], "Équipondéré") for n in noms}
v = m["Votre stratégie"]
ref = compute_all_metrics(res_ref["portfolio_return"].loc[a:b], ew, RISK_FREE_RATE, "ref", res_ref.loc[a:b],
                          "Équipondéré")
dlt = lambda k: v[k] - ref[k]
st.markdown("<div class='cartes'>"
            + carte("Rendement annualisé", f"{v['Rendement annualisé (%)']:.2f} %", dlt("Rendement annualisé (%)"), +1, " pt")
            + carte("Volatilité", f"{v['Volatilité annualisée (%)']:.1f} %", dlt("Volatilité annualisée (%)"), -1, " pt")
            + carte("Ratio de Sharpe", f"{v['Sharpe Ratio']:.3f}", dlt("Sharpe Ratio"), +1)
            + carte("Perte maximale", f"{v['Max Drawdown (%)']:.1f} %", dlt("Max Drawdown (%)"), +1, " pt")
            + carte("Coûts par an", f"{v['Coûts (%/an)']:.2f} %", dlt("Coûts (%/an)"), -1, " pt")
            + "</div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Performance", "Portefeuille", "Overlay", "Étude d'ablation"])

# ── 1. Performance ───────────────────────────────────────────────────────────
with tab1:
    t = pd.DataFrame(m).T.reindex(columns=list(COLS)).rename(columns=COLS).astype(float)
    st.dataframe(texte(t, 2))
    hebdo = lambda df, f: df.resample("W").agg(f)                       # moins de points : plus fluide
    nav = hebdo(pd.DataFrame({n: (1 + r).cumprod() * 100 for n, r in rets.items()}), "last")
    dd = hebdo(pd.DataFrame({n: drawdown_series(r) * 100 for n, r in rets.items()}), "min")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        bloc("Valeur du portefeuille (base 100)")
        st.altair_chart(courbes(nav, ""), theme=None)
    with g2:
        bloc("Drawdown (%)")
        st.altair_chart(courbes(dd, ""), theme=None)
    bloc("Rendements annuels (%)")
    an = pd.DataFrame({n: (1 + r).groupby(r.index.year).prod() - 1 for n, r in rets.items()}) * 100
    long = an.rename_axis("Année").reset_index().melt("Année", var_name="Série", value_name="v")
    long["Année"] = long["Année"].astype(str)
    st.altair_chart(style(alt.Chart(long).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("Année:N", title=None), xOffset=alt.XOffset("Série:N", sort=noms), y=alt.Y("v:Q", title=None),
        color=alt.Color("Série:N", sort=noms, scale=alt.Scale(domain=noms, range=[COULEURS[n] for n in noms]),
                        legend=alt.Legend(orient="top", title=None, direction="horizontal")),
        tooltip=["Année:N", "Série:N", alt.Tooltip("v:Q", format=".1f")],
    ).properties(height=280, width="container")), theme=None)

# ── 2. Portefeuille à une date ───────────────────────────────────────────────
with tab2:
    dates = [d for d in w.index if a <= d <= b] or list(w.index)
    d = st.selectbox("Date de rebalancement", dates[::-1], format_func=lambda x: x.strftime("%d/%m/%Y"))
    poids = w.loc[d]
    membres = D["members"].loc[d].reindex(w.columns, fill_value=False)
    sect = pd.Series(D["secteurs"]).reindex(w.columns)
    n_mb = int(membres.sum())
    port = pd.DataFrame({"Secteur": sect, "Poids (%)": poids * 100, "Score": score.loc[d].reindex(w.columns),
                         "Écart vs équipondéré (pts)": (poids - membres / max(n_mb, 1)) * 100})
    port = port[membres | (poids > 0)].sort_values("Poids (%)", ascending=False).rename_axis("Société")
    st.markdown("<div class='cartes' style='grid-template-columns: repeat(3, 1fr);'>"
                + carte("Exposition aux actions", f"{poids.sum():.0%}")
                + carte("Actions détenues", f"{int((poids > 1e-4).sum())}")
                + carte("Part en cash", f"{max(0.0, 1 - poids.sum()):.0%}") + "</div>", unsafe_allow_html=True)
    p1, p2 = st.columns([3, 2], gap="large")
    with p1:
        bloc("Composition")
        aff = port.copy()
        num = ["Poids (%)", "Score", "Écart vs équipondéré (pts)"]
        aff[num] = texte(aff[num], 2)
        st.dataframe(aff, height=470)
    with p2:
        bloc("Poids par secteur (%)")
        sec = pd.DataFrame({"Stratégie": port.groupby("Secteur")["Poids (%)"].sum(),
                            "Équipondéré": membres.groupby(sect).sum() / max(n_mb, 1) * 100}).fillna(0)
        long = sec.rename_axis("Secteur").reset_index().melt("Secteur", var_name="Série", value_name="v")
        st.altair_chart(style(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Secteur:N", title=None), yOffset=alt.YOffset("Série:N"), x=alt.X("v:Q", title=None),
            color=alt.Color("Série:N", scale=alt.Scale(domain=["Stratégie", "Équipondéré"], range=[BLEU, VERT]),
                            legend=alt.Legend(orient="top", title=None, direction="horizontal")),
            tooltip=["Secteur:N", "Série:N", alt.Tooltip("v:Q", format=".1f")],
        ).properties(height=430, width="container")), theme=None)
    bloc("Exposition aux actions dans le temps (%)")
    st.altair_chart(courbes((w.sum(axis=1).loc[a:b] * 100).rename("Votre stratégie").to_frame(), "", 200),
                    theme=None)

# ── 3. Overlay ───────────────────────────────────────────────────────────────
with tab3:
    st.markdown("<p class='note'>L'<b>overlay</b> est une couche ajoutée par-dessus la sélection : il ne change "
                "pas <i>quelles</i> actions sont détenues, seulement la <i>part du portefeuille investie en "
                f"actions</i>. Le reste est rémunéré au taux sans risque ({RISK_FREE_RATE:.0%}, proxy).</p>",
                unsafe_allow_html=True)
    vix = D["vix"].loc[a:b]
    normal = D["vix"].expanding(min_periods=250).median().loc[a:b]
    o1, o2 = st.columns(2, gap="large")
    with o1:
        bloc("VIX et son niveau normal (médiane passée)")
        st.altair_chart(courbes(pd.DataFrame({"VIX (veille)": vix, "VIX normal": normal}).resample("W").last(), "",
                                pointilles=("VIX normal",)), theme=None)
    with o2:
        bloc("Exposition proposée par chaque overlay (%)")
        ex = pd.DataFrame({k: s.reindex(vix.index).ffill() * 100 for k, s in D["expositions"].items()})
        st.altair_chart(courbes(ex.resample("W").last(), ""), theme=None)

# ── 4. Étude d'ablation ──────────────────────────────────────────────────────
with tab4:
    st.markdown("<p class='note'>Résultats calculés par <code>main.py</code> avec les paramètres de référence : "
                "on part de la stratégie complète et on change <b>un seul élément à la fois</b>.</p>",
                unsafe_allow_html=True)
    abl = D["ablation"]
    var = abl[abl["bloc"] != "Référence"]["variante"].tolist()
    sel = st.multiselect("Variantes à comparer", var, default=var)
    cols = ["bloc", "variante", "Rendement (%)", "Volatilité (%)", "Sharpe", "Perte max (%)", "IC",
            "Δ rendement (pts)", "Δ Sharpe"]
    vue = abl[abl["variante"].isin(sel) | (abl["bloc"] == "Référence")][[c for c in cols if c in abl]].copy()
    num = [c for c in vue.columns if c not in ("bloc", "variante")]
    vue[num] = texte(vue[num].astype(float), 3)
    st.dataframe(vue, hide_index=True)
    if sel:
        g = abl.set_index("variante").loc[sel]
        d1, d2 = st.columns(2, gap="large")
        with d1:
            bloc("Écart de Sharpe avec la stratégie complète")
            st.altair_chart(barres_h(g["Δ Sharpe"], ""), theme=None)
        with d2:
            bloc("Écart de rendement annuel (points)")
            st.altair_chart(barres_h(g["Δ rendement (pts)"], ""), theme=None)
