# data/cac40_history.py
# ─────────────────────────────────────────────────────────────────────────────
# Composition historique du CAC 40 et correspondance société → ticker Yahoo.
# Méthode : on part de la composition actuelle et on remonte les entrées et
# sorties une à une (dates d'effet). Le script génère la composition à chaque
# fin de mois (data/cac40_composition_mensuelle.csv) et vérifie qu'il y a bien
# 40 membres à chaque date depuis fin 2000 (41 pendant la cotation d'Euroapi en
# mai-juin 2022, 39 entre la fusion GDF-Suez et l'entrée de Suez Environnement en 2008).
# Sources : historique complet des avis SBF / Euronext recensé par bnains.org
# (archives/histocac), admissions / retraits d'abcbourse.com (depuis 2002),
# communiqués d'Euronext ; Alcatel-Lucent (absent de la liste abcbourse) :
# communiqué Euronext du 06/12/2012 et dépêches du 05/12/2013.
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd

COMPO_PATH = "data/cac40_composition_mensuelle.csv"
OHLCV_PATH, MACRO_PATH, COVER_PATH = "data/ohlcv.csv", "data/macro.csv", "data/couverture.csv"
LOTS_DIR = "data/lots"                               # téléchargement par lots (reprise)
TEST_TICKER = "MC.PA"                                # ticker témoin pour tester la connexion
INDEX_TICKERS = {"indice": "^FCHI"}                  # indice prix (sans dividendes)
MARKET_EXTRA = ["vix", "vix_chg20", "us10y_chg20"]   # séries de marché disponibles depuis 2001

# Composition en vigueur depuis le 22/12/2025 (aucun changement en 2026)
CURRENT = [
    "Accor", "Air Liquide", "Airbus", "ArcelorMittal", "AXA", "BNP Paribas", "Bouygues",
    "Bureau Veritas", "Capgemini", "Carrefour", "Crédit Agricole", "Danone", "Dassault Systèmes",
    "Eiffage", "Engie", "EssilorLuxottica", "Eurofins Scientific", "Euronext", "Hermès", "Kering",
    "L'Oréal", "Legrand", "LVMH", "Michelin", "Orange", "Pernod Ricard", "Publicis", "Renault",
    "Safran", "Saint-Gobain", "Sanofi", "Schneider Electric", "Société Générale", "Stellantis",
    "STMicroelectronics", "Thales", "TotalEnergies", "Unibail-Rodamco-Westfield", "Veolia", "Vinci",
]

# (date d'effet, entrées, sorties) — du plus récent au plus ancien
CHANGES = [
    ("2025-12-22", ["Eiffage"], ["Edenred"]),
    ("2025-09-22", ["Euronext"], ["Teleperformance"]),
    ("2024-12-23", ["Bureau Veritas"], ["Vivendi"]),
    ("2024-03-18", ["Accor"], ["Alstom"]),
    ("2023-12-18", ["Vivendi"], ["Worldline"]),
    ("2023-06-19", ["Edenred"], ["Vivendi"]),
    ("2022-06-20", [], ["Euroapi"]),                        # scission de Sanofi : 41 membres
    ("2022-05-06", ["Euroapi"], []),                        #   du 06/05 au 17/06/2022
    ("2021-09-20", ["Eurofins Scientific"], ["Atos"]),
    ("2020-09-21", ["Alstom"], ["Accor"]),
    ("2020-06-22", ["Teleperformance"], ["Sodexo"]),
    ("2020-03-23", ["Worldline"], ["TechnipFMC"]),
    ("2019-06-24", ["Thales"], ["Valeo"]),
    ("2018-09-24", ["Dassault Systèmes"], ["Solvay"]),
    ("2018-06-18", ["Hermès"], ["LafargeHolcim"]),
    ("2017-09-18", ["STMicroelectronics"], ["Nokia"]),
    ("2017-03-20", ["Atos"], ["Klépierre"]),
    ("2016-03-21", ["Sodexo"], ["Alstom"]),
    ("2016-01-07", ["Nokia"], ["Alcatel-Lucent"]),          # rachat d'Alcatel-Lucent par Nokia
    ("2015-12-21", ["Klépierre"], ["EDF"]),
    ("2015-03-23", ["Stellantis"], ["Gemalto"]),            # Peugeot (devenu Stellantis en 2021)
    ("2014-06-23", ["Valeo"], ["Vallourec"]),
    ("2013-12-23", ["Alcatel-Lucent"], ["STMicroelectronics"]),
    ("2012-12-24", ["Gemalto"], ["Alcatel-Lucent"]),
    ("2012-09-24", ["Solvay"], ["Stellantis"]),             # sortie de Peugeot
    ("2011-12-19", ["Legrand"], ["Suez Environnement"]),
    ("2011-09-19", ["Safran"], ["Natixis"]),
    ("2010-09-20", ["Natixis", "Publicis"], ["Dexia", "Lagardère"]),
    # ── 2000-2009 (sources : bnains.org, historique des avis SBF/Euronext ; abcbourse.com) ──
    ("2009-09-21", ["TechnipFMC"], ["Air France-KLM"]),      # entrée de Technip
    ("2008-09-22", ["Suez Environnement"], []),
    ("2008-07-22", [], ["Suez"]),                           # fusion GDF-Suez : 39 membres jusqu'au 22/09
    ("2007-06-18", ["Air France-KLM", "Unibail-Rodamco-Westfield"], ["Thomson", "AGF"]),  # Unibail ; AGF (OPE Allianz)
    ("2006-12-18", ["Vallourec"], ["Publicis"]),
    ("2006-09-18", ["ArcelorMittal"], ["Arcelor"]),         # OPA de Mittal Steel
    ("2006-07-31", ["Alstom"], ["Thales"]),
    ("2005-12-19", ["EDF"], ["TF1"]),
    ("2005-09-01", ["Engie"], ["Casino"]),                  # entrée de Gaz de France
    ("2005-01-03", ["EssilorLuxottica"], ["Sodexo"]),       # Essilor
    ("2004-10-01", ["Publicis"], ["Aventis"]),              # rachat d'Aventis par Sanofi
    ("2003-11-21", ["Arcelor"], ["Orange SA"]),             # OPR de France Télécom sur sa filiale Orange
    ("2003-07-11", ["Pernod Ricard"], ["Crédit Lyonnais"]), # OPE du Crédit Agricole
    ("2002-08-06", ["Crédit Agricole"], ["Dassault Systèmes"]),
    ("2002-04-03", ["Vinci"], ["Alstom"]),
    ("2001-08-08", ["Veolia"], ["Valeo"]),                  # Vivendi Environnement
    ("2001-05-04", ["Orange SA"], ["Equant"]),
    ("2000-12-21", ["Dassault Systèmes"], ["Canal+"]),      # fusion Vivendi-Canal+ (Vivendi Universal)
    ("2000-08-23", ["Thomson"], ["CCF"]),                   # Thomson Multimédia ; CCF (OPE de HSBC)
    ("2000-07-10", ["Airbus"], ["Aerospatiale Matra"]),     # EADS
    ("2000-05-10", ["TF1"], ["Legrand"]),
]
# Changements de nom sans changement de société (même ligne) : Total → TotalEnergies,
# GDF Suez → Engie, Essilor → EssilorLuxottica, PPR → Kering, EADS → Airbus,
# France Télécom → Orange, Lafarge → LafargeHolcim (2015), Technip → TechnipFMC (2017),
# Peugeot → Stellantis (2021), EADS → Airbus, Vivendi Environnement → Veolia, Gaz de France → Engie,
# Mittal Steel → ArcelorMittal, Thomson → Technicolor → Vantiva, Vivendi → Vivendi Universal → Vivendi.
# Ignorés : scissions restées un ou deux jours dans l'indice (Fnac en juin 2013, Edenred en juillet 2010).
# Suspensions avant une sortie (Crédit Lyonnais 2003, Aventis 2004, AGF 2007) : sortie datée du jour
# où le remplaçant entre, pour garder 40 membres.

# Tickers Yahoo Finance. Plusieurs lignes = cotations successives (date de bascule).
TICKERS = {
    "Accor": ["AC.PA"], "Air Liquide": ["AI.PA"], "Airbus": ["AIR.PA"], "ArcelorMittal": ["MT.AS"],
    "AXA": ["CS.PA"], "BNP Paribas": ["BNP.PA"], "Bouygues": ["EN.PA"], "Bureau Veritas": ["BVI.PA"],
    "Capgemini": ["CAP.PA"], "Carrefour": ["CA.PA"], "Crédit Agricole": ["ACA.PA"], "Danone": ["BN.PA"],
    "Dassault Systèmes": ["DSY.PA"], "Eiffage": ["FGR.PA"], "Engie": ["ENGI.PA"],
    "EssilorLuxottica": ["EL.PA"], "Eurofins Scientific": ["ERF.PA"], "Euronext": ["ENX.PA"],
    "Hermès": ["RMS.PA"], "Kering": ["KER.PA"], "L'Oréal": ["OR.PA"], "Legrand": ["LR.PA"],
    "LVMH": ["MC.PA"], "Michelin": ["ML.PA"], "Orange": ["ORA.PA"], "Pernod Ricard": ["RI.PA"],
    "Publicis": ["PUB.PA"], "Renault": ["RNO.PA"], "Safran": ["SAF.PA"], "Saint-Gobain": ["SGO.PA"],
    "Sanofi": ["SAN.PA"], "Schneider Electric": ["SU.PA"], "Société Générale": ["GLE.PA"],
    "Stellantis": ["UG.PA", "STLAP.PA"], "STMicroelectronics": ["STMPA.PA"], "Thales": ["HO.PA"],
    "TotalEnergies": ["TTE.PA"], "Unibail-Rodamco-Westfield": ["UL.PA", "URW.AS", "URW.PA"],
    "Veolia": ["VIE.PA"], "Vinci": ["DG.PA"],
    # anciens membres
    "Alcatel-Lucent": ["ALU.PA"], "Alstom": ["ALO.PA"], "Atos": ["ATO.PA"], "Dexia": ["DEXB.BR"],
    "EDF": ["EDF.PA"], "Edenred": ["EDEN.PA"], "Euroapi": ["EAPI.PA"], "Gemalto": ["GTO.AS", "GTO.PA"],
    "Klépierre": ["LI.PA"], "LafargeHolcim": ["LG.PA", "LHN.PA", "HOLN.SW"], "Lagardère": ["MMB.PA"],
    "Natixis": ["KN.PA"], "Nokia": ["NOKIA.HE"], "Sodexo": ["SW.PA"], "Solvay": ["SOLB.BR"],
    "Suez Environnement": ["SEV.PA"], "TechnipFMC": ["TEC.PA", "FTI.PA"],
    "Teleperformance": ["TEP.PA"], "Valeo": ["FR.PA"], "Vallourec": ["VK.PA"],
    "Vivendi": ["VIV.PA"], "Worldline": ["WLN.PA"],
    # membres de 2000 à 2009 (liste vide : plus de cours chez Yahoo)
    "Aerospatiale Matra": [], "AGF": [], "Air France-KLM": ["AF.PA"], "Arcelor": [], "Aventis": [],
    "Canal+": [], "Casino": ["CO.PA"], "CCF": [], "Crédit Lyonnais": [], "Equant": [],
    "Orange SA": [], "Suez": [], "TF1": ["TFI.PA"], "Thomson": ["VANTI.PA"],
}
# Secteurs (classification simplifiée, inspirée de l'ICB)
SECTORS = {
    "Consommation": ["LVMH", "Hermès", "Kering", "L'Oréal", "Pernod Ricard", "Danone",
                     "EssilorLuxottica", "Carrefour", "Accor", "Sodexo", "Casino"],
    "Industrie": ["Airbus", "Safran", "Thales", "Schneider Electric", "Legrand", "Alstom",
                  "Saint-Gobain", "Vinci", "Bouygues", "Eiffage", "Bureau Veritas", "Aerospatiale Matra",
                  "Air France-KLM"],
    "Matériaux": ["Air Liquide", "ArcelorMittal", "Solvay", "LafargeHolcim", "Vallourec", "Arcelor"],
    "Finance": ["BNP Paribas", "Crédit Agricole", "Société Générale", "AXA", "Natixis", "Dexia", "Euronext",
                "AGF", "CCF", "Crédit Lyonnais"],
    "Énergie & services publics": ["TotalEnergies", "Engie", "Veolia", "EDF", "Suez Environnement", "TechnipFMC",
                                   "Suez"],
    "Santé": ["Sanofi", "Eurofins Scientific", "Euroapi", "Aventis"],
    "Technologie": ["Capgemini", "Dassault Systèmes", "STMicroelectronics", "Atos", "Worldline",
                    "Alcatel-Lucent", "Nokia", "Gemalto", "Thomson"],
    "Télécoms, médias & services": ["Orange", "Publicis", "Vivendi", "Lagardère", "Teleperformance", "Edenred",
                                    "Canal+", "Equant", "Orange SA", "TF1"],
    "Automobile": ["Renault", "Stellantis", "Michelin", "Valeo"],
    "Immobilier": ["Unibail-Rodamco-Westfield", "Klépierre"],
}
SECTOR_OF = {c: s for s, cs in SECTORS.items() for c in cs}


def sector_of() -> dict:
    return SECTOR_OF

# Variables de marché (Yahoo). Les marchés américains et le change ferment après
# Paris : ces séries sont décalées d'un jour pour ne pas utiliser le futur.
MACRO_TICKERS = {"vix": "^VIX", "us10y": "^TNX"}      # VIX et taux américain à 10 ans
MACRO_LAG_1D = ["vix", "us10y"]                          # clôturent après Paris : décalés d'un jour

# Raccords entre cotations successives (dernier jour de l'ancienne ligne)
# Lignes à n'utiliser qu'à partir d'une date (avant : autre société)
VALID_FROM = {
    "HOLN.SW": "2015-07-15",     # avant : Holcim seul (avant la fusion) ; cotation en CHF
    "STLAP.PA": "2021-01-18",    # avant : prix figé à 3,307 chez Yahoo (pas d'historique Peugeot réel)
}
# Opérations sur titres non ajustées par Yahoo : rendements neutralisés (mis à 0)
CORPORATE_ACTIONS = {
    "VIV.PA": [("2024-12-09", "2024-12-16")],   # scission Canal+ / Havas / Louis Hachette : faux -78 %
}
SWITCH = {
    "Stellantis": {"UG.PA": "2021-01-15"},              # fusion PSA-FCA
    "LafargeHolcim": {"LG.PA": "2015-07-14"},           # fusion Lafarge-Holcim
    "TechnipFMC": {"TEC.PA": "2017-01-13"},             # fusion Technip-FMC
}


def membership_daily(start="2000-11-30", end=None) -> pd.DataFrame:
    """Booléen (jours ouvrés × sociétés) : membre du CAC 40 ce jour-là."""
    end = end or pd.Timestamp.today().normalize()
    days = pd.bdate_range(start, end)
    members = set(CURRENT)
    rows = {}
    changes = sorted(CHANGES, key=lambda c: c[0], reverse=True)
    k = 0
    for d in days[::-1]:                                 # on remonte le temps
        while k < len(changes) and d < pd.Timestamp(changes[k][0]):
            _, ins, outs = changes[k]
            members = (members - set(ins)) | set(outs)   # annule le changement
            k += 1
        rows[d] = set(members)
    names = sorted(set().union(*rows.values()))
    return pd.DataFrame({n: [n in rows[d] for d in days] for n in names}, index=days)


def monthly_composition(start="2000-11-30", end=None) -> pd.DataFrame:
    """Composition au dernier jour ouvré de chaque mois (format long : date, société, ticker)."""
    daily = membership_daily(start, end)
    month_end = daily.groupby(daily.index.to_period("M")).tail(1)
    out = [{"fin_de_mois": d.date(), "societe": n, "tickers_yahoo": " / ".join(TICKERS[n])}
           for d, row in month_end.iterrows() for n in row.index[row]]
    return pd.DataFrame(out)


if __name__ == "__main__":
    daily = membership_daily()
    n = daily.sum(axis=1)
    euroapi = (n == 41) & (n.index >= "2022-05-06") & (n.index < "2022-06-20")      # scission de Sanofi
    gdf_suez = (n == 39) & (n.index >= "2008-07-22") & (n.index < "2008-09-22")     # fusion GDF-Suez
    bad = n[(n != 40) & ~euroapi & ~gdf_suez]
    assert bad.empty, f"nombre de membres incorrect :\n{bad}"
    missing = set(daily.columns) - set(TICKERS)
    assert not missing, f"tickers manquants pour {missing}"
    assert set(SECTOR_OF) == set(TICKERS), f"secteur manquant : {set(TICKERS) ^ set(SECTOR_OF)}"
    m = monthly_composition()
    m.to_csv(COMPO_PATH, index=False)
    print(f"OK : 40 membres à chaque date (sauf exceptions documentées) ({daily.index[0].date()} → {daily.index[-1].date()}), "
          f"{daily.shape[1]} sociétés au total, {m['fin_de_mois'].nunique()} fins de mois.")
