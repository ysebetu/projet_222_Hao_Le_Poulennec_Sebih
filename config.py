# config.py
# ─────────────────────────────────────────────────────────────────────────────
# Tous les paramètres du projet.
#   Univers   : CAC 40, composition réelle à chaque fin de mois (décembre 2001 → aujourd'hui)
#   Variables : 10 variables par action issues de la littérature (FEATURES),
#               comparées à l'intérieur de chaque secteur
#   Cible     : rang du rendement des 20 jours suivants, relatif au secteur
#   Modèles   : moyenne Ridge + XGBoost + momentum 12-1, lissée sur 20 jours
#   Overlay   : ciblage de volatilité par le VIX (exposition ≤ 100 %)
#   Portefeuille : mensuel, softmax, plafond 5 %, bande de non-transaction, coûts
#   La part non investie est rémunérée à un taux sans risque constant de 2 % par an
#   (proxy), qui sert aussi au calcul du ratio de Sharpe.
# Le test d'ablation (ablation.py) utilise aussi le réseau de neurones, le K-Means
# et l'ensemble des variables (TICKER_FEATURES + variables de marché).
# ─────────────────────────────────────────────────────────────────────────────

# ── Données ───────────────────────────────────────────────────────────────────
START_DATE, END_DATE = "2001-12-01", None     # début de l'étude ; END_DATE None = jusqu'à aujourd'hui
                                    # (cours téléchargés un an plus tôt pour calculer les variables)
FORCE_RELOAD = False                # True = re-télécharge les données (sinon : fichiers de data/)
RESULTS_PATH = "results/"

# ── Cible et entraînement glissant (walk-forward) ────────────────────────────
TARGET_HORIZON = 20                 # rendement des 20 jours de bourse suivants (≈ 1 mois)
WF_MIN_TRAIN   = 504                # 2 ans d'historique avant le premier signal
WF_STEP        = 63                 # réentraînement tous les 3 mois
WF_VAL_DAYS    = 63                 # validation interne (choix des hyperparamètres)

# ── Modèles ───────────────────────────────────────────────────────────────────
RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1_000.0, 10_000.0]
XGBOOST_PARAMS = {
    "n_estimators": 400, "max_depth": 3, "learning_rate": 0.03,
    "subsample": 0.7, "colsample_bytree": 0.8, "min_child_weight": 100,
    "reg_lambda": 10.0, "random_state": 42, "n_jobs": 4,
}
# Réseau de neurones et K-Means : utilisés seulement dans le test d'ablation
MLP_PARAMS = {"hidden_layer_sizes": (32, 16), "activation": "relu", "alpha": 1e-3,
              "batch_size": 1024, "learning_rate_init": 1e-3}
MLP_MAX_EPOCHS = 20                 # au plus 20 passages sur les données d'entraînement
MLP_PATIENCE   = 3                  # arrêt si l'IC de validation ne progresse plus pendant 3 époques
MLP_MAX_ROWS   = 200_000            # lignes d'entraînement tirées au hasard (temps de calcul)
MLP_SEEDS      = [42, 43]           # deux initialisations moyennées
N_CLUSTERS        = 3               # régimes de marché (K-Means)
RISK_OFF_EXPOSURE = 0.5             # exposition en régime défavorable (reste au taux sans risque)

# ── Variables et overlay de la stratégie ─────────────────────────────────────
FEATURES = ["mom12_1", "high52", "mom20", "vol60", "idio60", "beta60",
               "max20", "liq60", "amihud20", "divyield"]
# Ciblage de volatilité : exposition = min(1, VIX normal / VIX de la veille), VIX normal =
# médiane de tous les VIX passés (connue à la date t) ; voir models/vol_target.py

# ── Portefeuille et backtest ─────────────────────────────────────────────────
REBALANCE_FREQ       = "M"          # rebalancement mensuel (dernier jour de bourse du mois)
SOFTMAX_TEMPERATURE  = 2.0
MAX_WEIGHT_PER_ASSET = 0.05         # plafond de 5 % par action
NO_TRADE_BAND        = 0.005        # on ne touche pas une ligne si l'écart à la cible < 0,5 %
INITIAL_CAPITAL      = 100_000
TRANSACTION_COST     = 0.001        # 10 pb par unité échangée
EXECUTION_LAG        = 1            # décision à la clôture t, exécution à la clôture t+1
RISK_FREE_RATE       = 0.02         # taux sans risque annuel (proxy) : cash et ratio de Sharpe
SEED = 42
