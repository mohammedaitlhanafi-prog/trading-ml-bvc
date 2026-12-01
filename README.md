# Trading par Machine Learning — Le Cas du Maroc

Pipeline complet de trading algorithmique par apprentissage automatique sur la Bourse des Valeurs de
Casablanca (BVC), appliqué à Attijariwafa Bank (ATW), développé dans le cadre d'un mini-projet
(Mini-Projet INE1).

Étude empirique : prédiction de la direction du prix à 5 jours et backtesting d'une stratégie
long/court, à partir de 31 indicateurs techniques et de 5 modèles de classification comparés.

## Résultats clés

| Indicateur | Valeur |
| --- | --- |
| Meilleur modèle | XGBoost |
| Précision hors-échantillon | 59,5 % (AUC-ROC ~0,61) |
| Rendement stratégie (test) | +24,8 % vs. −13,9 % (Buy & Hold) |
| Ratio de Sharpe | 1,35 |
| Drawdown maximal | −14,4 % |

## Structure du dépôt

```
1_generate_data.py          # Simulation de données OHLCV réalistes (2018-2024)
2_ml_pipeline.py             # Feature engineering (31 indicateurs) + 5 modèles ML + backtesting
3_generate_charts.py         # Génération des 5 figures (indicateurs, comparaison, ROC, backtest...)
trading_ml_etudiant.py       # Version autonome "tout-en-un" du pipeline (commentée en français)

analyse_trading_ml.R         # Version R du pipeline (caret, TTR, randomForest, pROC)
rapport_trading_ml_R.Rmd     # Rapport reproductible en RMarkdown (R)
preamble_R.tex               # Style LaTeX utilisé par le rapport RMarkdown

rapport_trading_ml_final.pdf      # Rapport académique complet (PDF)
rapport_sans_pages_blanches.docx  # Rapport académique complet (Word)
```

## Installation et exécution (Python)

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn ta

python 1_generate_data.py     # → atw_data.csv
python 2_ml_pipeline.py       # → y_prob.npy, backtest.json, feature_importance.csv, ...
python 3_generate_charts.py  # → fig1_price_indicators.png ... fig5_feature_importance.png
```

Avec des données réelles (Bloomberg Terminal ou flux BVC), remplacer `1_generate_data.py` par votre
propre chargeur de données et pointer `atw_data.csv` vers les prix réels.

## Exécution (R)

```r
install.packages(c("tidyverse", "lubridate", "TTR", "caret", "randomForest",
                    "xgboost", "e1071", "glmnet", "pROC", "rmarkdown", "knitr"))

source("analyse_trading_ml.R")              # affiche résultats et graphiques en console
rmarkdown::render("rapport_trading_ml_R.Rmd") # compile le rapport reproductible en PDF
```

`preamble_R.tex` doit rester dans le même dossier que le `.Rmd`.

## Méthodologie

1. **Génération des données** — simulation de 1 827 jours OHLCV par Mouvement Brownien Géométrique à
   changements de régime (haussier, baissier/COVID, reprise, neutre).
2. **Feature engineering** — 31 indicateurs techniques : tendance (MM5-MM200, MACD), oscillateurs
   (RSI, Bollinger, Stochastique), volatilité (ATR), volume (OBV).
3. **Modélisation** — Régression Logistique, Forêt Aléatoire, SVM, Gradient Boosting, XGBoost,
   comparés avec `TimeSeriesSplit` (5 plis) pour éviter toute fuite d'information.
4. **Backtesting** — stratégie long/court basée sur les probabilités prédites par XGBoost, évaluée
   hors-échantillon (ratio de Sharpe, drawdown, rendement vs. Buy & Hold).

## Auteurs

Réalisé par **AIT LHANAFI Mohamed** & **ESSOUILHI Younes** — École d'ingénieurs, Spécialité Data
Engineering.

## Tech stack

Python (pandas, scikit-learn, XGBoost, matplotlib) · R (caret, TTR, randomForest, pROC, RMarkdown)
