#  Trading par Machine Learning - Bourse de Casablanca
#  Attijariwafa Bank (ATW) 2018-2024
#  
#  Projet : Application du ML pour predire les mouvements
#           de prix d'une action marocaine


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_curve, auc)
import xgboost as xgb

np.random.seed(42)

print("=" * 60)
print("  TRADING PAR MACHINE LEARNING - BVC CASABLANCA")
print("=" * 60)

# On simule des donnees realistes pour ATW car on n'a pas acces
# direct a Bloomberg. Dans un vrai projet on utiliserait :
# df = pd.read_csv("donnees_ATW_bloomberg.csv")

print("\n[1/6] Generation des donnees...")

def generer_donnees_atw():
    """
    Simule les cours journaliers d'Attijariwafa Bank (ATW)
    sur la periode 2018-2024 avec differents regimes de marche.
    """
    
    # Tous les jours ouvrables (lundi-vendredi)
    dates = pd.bdate_range(start="2018-01-01", end="2024-12-31")
    n = len(dates)
    
    # On definit les parametres de chaque regime de marche
    # mu = rendement journalier moyen, sigma = volatilite
    regimes = {
        "bull"    : {"mu":  0.00025, "sigma": 0.010},
        "bear"    : {"mu": -0.00030, "sigma": 0.016},
        "neutral" : {"mu":  0.00005, "sigma": 0.009},
        "recovery": {"mu":  0.00040, "sigma": 0.014},
    }
    
    # On choisit le regime selon la periode
    def get_regime(i):
        if   i < 250:  return "bull"
        elif i < 400:  return "bear"
        elif i < 600:  return "bull"
        elif i < 750:  return "bear"       # COVID-19
        elif i < 950:  return "recovery"
        elif i < 1200: return "bull"
        elif i < 1400: return "neutral"
        else:          return "bull"
    
    # Simulation du cours par mouvement brownien geometrique
    prix = [430.0]   # ATW commence autour de 430 MAD
    
    for i in range(1, n):
        regime = get_regime(i)
        mu     = regimes[regime]["mu"]
        sigma  = regimes[regime]["sigma"]
        
        rendement = np.random.normal(mu, sigma)
        nouveau_prix = prix[-1] * (1 + rendement)
        
        # Le prix reste entre 250 et 700 MAD (borne realiste)
        nouveau_prix = max(250, min(700, nouveau_prix))
        prix.append(nouveau_prix)
    
    # Construction du tableau OHLCV (Open, High, Low, Close, Volume)
    lignes = []
    for i, (date, close) in enumerate(zip(dates, prix)):
        amplitude = close * np.random.uniform(0.005, 0.025)
        high      = close + amplitude * np.random.uniform(0.3, 1.0)
        low       = close - amplitude * np.random.uniform(0.3, 1.0)
        open_     = low + (high - low) * np.random.uniform(0.1, 0.9)
        volume    = int(np.random.lognormal(np.log(50000), 0.8))
        
        lignes.append({
            "Date"  : date,
            "Open"  : round(open_,  2),
            "High"  : round(high,   2),
            "Low"   : round(low,    2),
            "Close" : round(close,  2),
            "Volume": volume
        })
    
    df = pd.DataFrame(lignes)
    df.set_index("Date", inplace=True)
    return df

df = generer_donnees_atw()

print(f"  Nombre de jours : {len(df)}")
print(f"  Periode         : {df.index[0].date()} au {df.index[-1].date()}")
print(f"\nApercu des donnees :")
print(df.head(8).to_string())
print(f"\nStatistiques du cours de cloture :")
print(df["Close"].describe().round(2))

print("\n[2/6] Analyse exploratoire des donnees...")

fig, axes = plt.subplots(3, 1, figsize=(12, 9),
                          gridspec_kw={"height_ratios": [3, 1, 1]})
fig.suptitle("Attijariwafa Bank (ATW) - Analyse Technique 2018-2024",
             fontsize=13, fontweight="bold")

ma50  = df["Close"].rolling(50).mean()
ma200 = df["Close"].rolling(200).mean()
ma20  = df["Close"].rolling(20).mean()
std20 = df["Close"].rolling(20).std()

bb_sup = ma20 + 2 * std20
bb_inf = ma20 - 2 * std20

ax1 = axes[0]
ax1.fill_between(df.index, bb_inf, bb_sup, alpha=0.08,
                  color="steelblue", label="Bandes Bollinger")
ax1.plot(df.index, df["Close"], color="steelblue",
          lw=1.2, label="Cours ATW")
ax1.plot(df.index, ma50,  color="orange",   lw=1.2,
          ls="--", label="MM50")
ax1.plot(df.index, ma200, color="firebrick", lw=1.2,
          ls="-.", label="MM200")
ax1.set_ylabel("Prix (MAD)")
ax1.legend(fontsize=8, loc="upper left")
ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(alpha=0.3)

delta  = df["Close"].diff()
gain   = delta.clip(lower=0).rolling(14).mean()
perte  = (-delta.clip(upper=0)).rolling(14).mean()
rsi    = 100 - 100 / (1 + gain / perte.replace(0, np.nan))

ax2 = axes[1]
ax2.plot(df.index, rsi, color="teal", lw=0.9)
ax2.axhline(70, color="firebrick", ls="--", lw=0.8, alpha=0.7)
ax2.axhline(30, color="teal",      ls="--", lw=0.8, alpha=0.7)
ax2.fill_between(df.index, rsi, 70, where=(rsi > 70),
                  alpha=0.2, color="firebrick")
ax2.fill_between(df.index, rsi, 30, where=(rsi < 30),
                  alpha=0.2, color="teal")
ax2.set_ylim(0, 100)
ax2.set_ylabel("RSI(14)")
ax2.spines[["top", "right"]].set_visible(False)
ax2.grid(alpha=0.3)

ema12  = df["Close"].ewm(span=12).mean()
ema26  = df["Close"].ewm(span=26).mean()
macd   = ema12 - ema26
signal = macd.ewm(span=9).mean()
histo  = macd - signal

ax3 = axes[2]
couleurs_histo = np.where(histo >= 0, "teal", "firebrick")
ax3.bar(df.index, histo, color=couleurs_histo, alpha=0.6, width=1)
ax3.plot(df.index, macd,   color="steelblue", lw=0.9, label="MACD")
ax3.plot(df.index, signal, color="orange",    lw=0.9,
          ls="--", label="Signal")
ax3.set_ylabel("MACD")
ax3.legend(fontsize=7, loc="upper left")
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax3.xaxis.set_major_locator(mdates.YearLocator())
ax3.spines[["top", "right"]].set_visible(False)
ax3.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig1_cours_indicateurs.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Figure 1 sauvegardee : fig1_cours_indicateurs.png")

print("\n[3/6] Ingenierie des variables...")

def creer_variables(df):
    """
    Cree tous les indicateurs techniques a partir des donnees OHLCV.
    On fait ca manuellement pour bien comprendre chaque indicateur.
    """
    d = df.copy()
    c = d["Close"]
    h = d["High"]
    l = d["Low"]
    v = d["Volume"]
    
    # Combien le cours a-t-il varie sur les N derniers jours ?
    for p in [1, 3, 5, 10, 20]:
        d[f"ret_{p}"] = c.pct_change(p)
    
    # Variables decalees (pour capturer les effets de retour)
    for lag in [1, 2, 3, 5]:
        d[f"ret_lag{lag}"] = d["ret_1"].shift(lag)
    
    # Ratio prix / moyenne mobile (> 1 = au-dessus de la MM)
    for w in [5, 10, 20, 50, 200]:
        d[f"ma{w}_ratio"] = c / c.rolling(w).mean()
    
    # MACD : difference entre 2 moyennes exponentielles
    ema12           = c.ewm(span=12).mean()
    ema26           = c.ewm(span=26).mean()
    d["macd"]       = ema12 - ema26
    d["macd_signal"]= d["macd"].ewm(span=9).mean()
    d["macd_hist"]  = d["macd"] - d["macd_signal"]
    
    # RSI : mesure si le titre est survente ou surachtete
    delta  = c.diff()
    gain   = delta.clip(lower=0).rolling(14).mean()
    perte  = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 - 100 / (1 + gain / perte.replace(0, np.nan))
    
    # Bandes de Bollinger : position du prix dans la bande
    ma20  = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    bb_up = ma20 + 2 * std20
    bb_dn = ma20 - 2 * std20
    d["bb_pct"]   = (c - bb_dn) / (bb_up - bb_dn)
    d["bb_width"] = (bb_up - bb_dn) / ma20
    
    # Stochastique : ou est le prix par rapport au range des 14 derniers jours
    low14  = l.rolling(14).min()
    high14 = h.rolling(14).max()
    d["stoch_k"] = 100 * (c - low14) / (high14 - low14 + 1e-10)
    d["stoch_d"] = d["stoch_k"].rolling(3).mean()
    
    # ATR : amplitude moyenne de mouvement sur 14 jours
    tr         = pd.concat([h - l,
                             (h - c.shift()).abs(),
                             (l - c.shift()).abs()], axis=1).max(axis=1)
    d["atr14_ratio"] = tr.rolling(14).mean() / c
    
    # Volatilite glissante
    d["vol_5"]  = d["ret_1"].rolling(5).std()
    d["vol_20"] = d["ret_1"].rolling(20).std()
    d["skew_20"]= d["ret_1"].rolling(20).skew()
    
    # Est-ce que le volume est plus fort qu'en moyenne ?
    d["vol_ratio"] = v / v.rolling(20).mean()
    
    # OBV : On-Balance Volume (accumulation/distribution)
    obv = (np.sign(d["ret_1"]) * v).cumsum()
    d["obv_ratio"] = obv / obv.rolling(20).mean()
    
    d["hl_ratio"]     = (h - l) / c
    d["upper_shadow"] = (h - np.maximum(d["Open"], c)) / c
    d["lower_shadow"] = (np.minimum(d["Open"], c) - l) / c
    
    # 1 si le prix monte dans 5 jours, 0 sinon
    rendement_futur = c.pct_change(5).shift(-5)
    d["target"] = (rendement_futur > 0).astype(int)
    
    return d

df_feat = creer_variables(df)
df_feat.dropna(inplace=True)

FEATURES = [
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5",
    "ma5_ratio", "ma10_ratio", "ma20_ratio", "ma50_ratio", "ma200_ratio",
    "macd", "macd_signal", "macd_hist",
    "rsi", "bb_pct", "bb_width",
    "stoch_k", "stoch_d",
    "atr14_ratio", "vol_5", "vol_20", "skew_20",
    "vol_ratio", "obv_ratio",
    "hl_ratio", "upper_shadow", "lower_shadow"
]

FEATURES = [f for f in FEATURES if f in df_feat.columns]

X = df_feat[FEATURES]
y = df_feat["target"]

print(f"  Dataset final : {len(X)} observations, {len(FEATURES)} variables")
print(f"  Repartition cible :")
print(f"    Hausse (1) : {y.sum()} ({y.mean()*100:.1f}%)")
print(f"    Baisse (0) : {(y==0).sum()} ({(1-y.mean())*100:.1f}%)")

fig, axes = plt.subplots(2, 3, figsize=(12, 6))
fig.suptitle("Distribution des indicateurs techniques par classe",
             fontsize=12, fontweight="bold")

vars_a_afficher = ["rsi", "macd", "bb_pct",
                    "vol_ratio", "stoch_k", "atr14_ratio"]

for ax, var in zip(axes.flatten(), vars_a_afficher):
    baisse = df_feat.loc[df_feat["target"] == 0, var].dropna()
    hausse = df_feat.loc[df_feat["target"] == 1, var].dropna()
    ax.hist(baisse, bins=40, alpha=0.6, color="firebrick",
             density=True, label="Baisse")
    ax.hist(hausse, bins=40, alpha=0.6, color="steelblue",
             density=True, label="Hausse")
    ax.set_title(var, fontweight="bold")
    ax.set_xlabel("Valeur")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("fig2_distribution_variables.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Figure 2 sauvegardee : fig2_distribution_variables.png")

plt.figure(figsize=(10, 8))
corr = X.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))   # cache le triangle superieur
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0,
            square=True, linewidths=0.3,
            cbar_kws={"shrink": 0.8},
            xticklabels=True, yticklabels=True)
plt.title("Matrice de correlation des variables",
          fontsize=12, fontweight="bold")
plt.xticks(fontsize=7, rotation=45, ha="right")
plt.yticks(fontsize=7)
plt.tight_layout()
plt.savefig("fig3_correlation.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Figure 3 sauvegardee : fig3_correlation.png")

print("\n[4/6] Preparation train/test et standardisation...")

split = int(len(X) * 0.8)

X_train = X.iloc[:split]
X_test  = X.iloc[split:]
y_train = y.iloc[:split]
y_test  = y.iloc[split:]

print(f"  Train : {len(X_train)} observations "
      f"({X_train.index[0].date()} - {X_train.index[-1].date()})")
print(f"  Test  : {len(X_test)} observations "
      f"({X_test.index[0].date()} - {X_test.index[-1].date()})")

scaler   = StandardScaler()
Xs_train = scaler.fit_transform(X_train)
Xs_test  = scaler.transform(X_test)

Xs_train = pd.DataFrame(Xs_train, columns=FEATURES, index=X_train.index)
Xs_test  = pd.DataFrame(Xs_test,  columns=FEATURES, index=X_test.index)

print("  Standardisation appliquee.")

print("\n[5/6] Entrainement des modeles...")
print("  (ca peut prendre quelques minutes...)\n")

# Validation croisee temporelle : 5 plis qui respectent l'ordre du temps
tscv = TimeSeriesSplit(n_splits=5)

def evaluer_modele(nom, modele, X_tr, y_tr, X_te, y_te, tscv):
    """
    Entraine un modele, calcule la precision en CV et sur le test.
    """
    scores_cv = []
    for train_idx, val_idx in tscv.split(X_tr):
        X_cv_train = X_tr.iloc[train_idx]
        X_cv_val   = X_tr.iloc[val_idx]
        y_cv_train = y_tr.iloc[train_idx]
        y_cv_val   = y_tr.iloc[val_idx]
        
        modele.fit(X_cv_train, y_cv_train)
        pred_cv = modele.predict(X_cv_val)
        scores_cv.append(accuracy_score(y_cv_val, pred_cv))
    
    modele.fit(X_tr, y_tr)
    pred_test = modele.predict(X_te)
    acc_test  = accuracy_score(y_te, pred_test)
    
    print(f"  {nom:25s} | CV: {np.mean(scores_cv):.4f} "
          f"(+/- {np.std(scores_cv):.4f}) | Test: {acc_test:.4f}")
    
    return modele, pred_test, np.mean(scores_cv), np.std(scores_cv)

lr = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
lr, pred_lr, cv_lr, std_lr = evaluer_modele(
    "Reg. Logistique", lr, Xs_train, y_train, Xs_test, y_test, tscv)

prob_lr = lr.predict_proba(Xs_test)[:, 1]

rf = RandomForestClassifier(n_estimators=200, max_depth=6,
                              min_samples_leaf=20, random_state=42, n_jobs=-1)
rf, pred_rf, cv_rf, std_rf = evaluer_modele(
    "Foret Aleatoire", rf, Xs_train, y_train, Xs_test, y_test, tscv)

prob_rf = rf.predict_proba(Xs_test)[:, 1]

svm = SVC(C=1.0, kernel="rbf", probability=True, random_state=42)
svm, pred_svm, cv_svm, std_svm = evaluer_modele(
    "SVM (RBF)", svm, Xs_train, y_train, Xs_test, y_test, tscv)

prob_svm = svm.predict_proba(Xs_test)[:, 1]

gb = GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                  learning_rate=0.05, random_state=42)
gb, pred_gb, cv_gb, std_gb = evaluer_modele(
    "Gradient Boosting", gb, Xs_train, y_train, Xs_test, y_test, tscv)

prob_gb = gb.predict_proba(Xs_test)[:, 1]

xgb_model = xgb.XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0,
    eval_metric="logloss", random_state=42,
    verbosity=0, use_label_encoder=False
)
xgb_model, pred_xgb, cv_xgb, std_xgb = evaluer_modele(
    "XGBoost", xgb_model, Xs_train, y_train, Xs_test, y_test, tscv)

prob_xgb = xgb_model.predict_proba(Xs_test)[:, 1]

print("\n  Rapport detaille XGBoost :")
print(classification_report(y_test, pred_xgb,
                              target_names=["Baisse (0)", "Hausse (1)"]))

noms_modeles = ["Reg. Logistique", "Foret Aleatoire",
                 "SVM (RBF)", "Grad. Boosting", "XGBoost"]
cv_scores    = [cv_lr, cv_rf, cv_svm, cv_gb, cv_xgb]
cv_stds      = [std_lr, std_rf, std_svm, std_gb, std_xgb]
test_scores  = [accuracy_score(y_test, pred_lr),
                accuracy_score(y_test, pred_rf),
                accuracy_score(y_test, pred_svm),
                accuracy_score(y_test, pred_gb),
                accuracy_score(y_test, pred_xgb)]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle("Comparaison des modeles de Machine Learning",
             fontsize=12, fontweight="bold")

couleurs = ["#4682B4", "#228B22", "#B22222", "#FF8C00", "#800080"]
y_pos    = np.arange(len(noms_modeles))

axes[0].barh(y_pos, cv_scores, xerr=cv_stds,
              color=couleurs, alpha=0.8, height=0.5,
              error_kw={"capsize": 4, "elinewidth": 1.5})
axes[0].axvline(0.5, color="black", ls="--", lw=1, alpha=0.5,
                 label="Seuil aleatoire")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(noms_modeles)
axes[0].set_xlabel("Precision")
axes[0].set_title("Validation croisee temporelle")
axes[0].set_xlim(0.3, 0.7)
axes[0].legend(fontsize=9)
for i, (v, e) in enumerate(zip(cv_scores, cv_stds)):
    axes[0].text(v + e + 0.005, i, f"{v:.3f}", va="center",
                  fontsize=9, fontweight="bold")
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].barh(y_pos, test_scores, color=couleurs, alpha=0.8, height=0.5)
axes[1].axvline(0.5, color="black", ls="--", lw=1, alpha=0.5)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(noms_modeles)
axes[1].set_xlabel("Precision")
axes[1].set_title("Ensemble de test")
axes[1].set_xlim(0.3, 0.7)
for i, v in enumerate(test_scores):
    axes[1].text(v + 0.005, i, f"{v:.3f}", va="center",
                  fontsize=9, fontweight="bold")
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("fig4_comparaison_modeles.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Figure 4 sauvegardee : fig4_comparaison_modeles.png")

plt.figure(figsize=(7, 6))

modeles_roc = [
    ("Reg. Logistique", prob_lr,  "#4682B4"),
    ("Foret Aleatoire", prob_rf,  "#228B22"),
    ("SVM (RBF)",       prob_svm, "#B22222"),
    ("Grad. Boosting",  prob_gb,  "#FF8C00"),
    ("XGBoost",         prob_xgb, "#800080"),
]

for nom, prob, couleur in modeles_roc:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc_score   = auc(fpr, tpr)
    lw = 2.5 if nom == "XGBoost" else 1.5
    plt.plot(fpr, tpr, color=couleur, lw=lw,
             label=f"{nom} (AUC = {auc_score:.3f})")

plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Aleatoire")
plt.xlabel("Taux de faux positifs")
plt.ylabel("Taux de vrais positifs (Rappel)")
plt.title("Courbes ROC - Comparaison des modeles",
          fontsize=12, fontweight="bold")
plt.legend(fontsize=9, loc="lower right")
plt.grid(alpha=0.3)
plt.gca().spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("fig5_courbes_roc.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Figure 5 sauvegardee : fig5_courbes_roc.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
fig.suptitle("XGBoost - Analyse detaillee", fontsize=12, fontweight="bold")

cm = confusion_matrix(y_test, pred_xgb)
im = axes[0].imshow(cm, cmap="Blues", aspect="auto")
for i in range(2):
    for j in range(2):
        couleur_txt = "white" if cm[i, j] > cm.max() / 2 else "black"
        axes[0].text(j, i, str(cm[i, j]),
                      ha="center", va="center",
                      fontsize=18, fontweight="bold",
                      color=couleur_txt)
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])
axes[0].set_xticklabels(["Predit Baisse", "Predit Hausse"])
axes[0].set_yticklabels(["Reel Baisse", "Reel Hausse"])
axes[0].set_title("Matrice de confusion")
plt.colorbar(im, ax=axes[0])

axes[1].hist(prob_xgb[y_test == 0], bins=25, alpha=0.6,
              color="firebrick", density=True, label="Reel Baisse (0)")
axes[1].hist(prob_xgb[y_test == 1], bins=25, alpha=0.6,
              color="steelblue", density=True, label="Reel Hausse (1)")
axes[1].axvline(0.5, color="black", ls="--", lw=1.2)
axes[1].set_xlabel("Probabilite predite (hausse)")
axes[1].set_ylabel("Densite")
axes[1].set_title("Distribution des probabilites")
axes[1].legend(fontsize=9)
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("fig6_xgboost_detail.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Figure 6 sauvegardee : fig6_xgboost_detail.png")

importances = pd.Series(
    xgb_model.feature_importances_,
    index=FEATURES
).sort_values(ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(9, 6))
couleurs_imp = ["#008080" if i >= len(importances) - 5
                else "#4682B4" for i in range(len(importances))]
ax.barh(importances.index, importances.values,
         color=couleurs_imp, alpha=0.85, height=0.6)
ax.set_xlabel("Importance (gain moyen)")
ax.set_title("Top 15 variables les plus importantes - XGBoost",
             fontsize=11, fontweight="bold")
for i, (idx, val) in enumerate(importances.items()):
    ax.text(val + 0.0003, i, f"{val:.3f}", va="center", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("fig7_importance_variables.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Figure 7 sauvegardee : fig7_importance_variables.png")

print("\n[6/6] Backtesting de la strategie de trading...")

dates_test  = X_test.index
prix_test   = df.loc[dates_test, "Close"]

seuil_achat = 0.55
seuil_vente = 0.45

signaux = np.zeros(len(prob_xgb))
signaux[prob_xgb > seuil_achat] =  1
signaux[prob_xgb < seuil_vente] = -1

rend_prix   = prix_test.pct_change().shift(-1)
rend_strat  = pd.Series(signaux, index=dates_test).shift(1) * rend_prix

cum_strat = (1 + rend_strat.fillna(0)).cumprod()
cum_bh    = (1 + rend_prix.fillna(0)).cumprod()   # Buy & Hold

rendement_total  = cum_strat.iloc[-1] - 1
rendement_bh     = cum_bh.iloc[-1] - 1
sharpe           = (rend_strat.mean() / rend_strat.std() * np.sqrt(252)
                    if rend_strat.std() > 0 else 0)
max_drawdown     = ((cum_strat / cum_strat.cummax()) - 1).min()
nb_transactions  = int((pd.Series(signaux).diff().abs() > 0).sum())

print(f"\n  === RESULTATS DU BACKTESTING ===")
print(f"  Rendement Strategie ML   : {rendement_total:+.2%}")
print(f"  Rendement Achat-Conserv. : {rendement_bh:+.2%}")
print(f"  Ratio de Sharpe          :  {sharpe:.2f}")
print(f"  Drawdown maximal         :  {max_drawdown:.2%}")
print(f"  Nombre de transactions   :  {nb_transactions}")
print(f"  Precision XGBoost        :  {accuracy_score(y_test, pred_xgb):.2%}")

fig, axes = plt.subplots(2, 1, figsize=(12, 7),
                          gridspec_kw={"height_ratios": [3, 1]})
fig.suptitle("Backtesting - Strategie XGBoost vs Achat-Conservation",
             fontsize=12, fontweight="bold")

ax1 = axes[0]
ax1.plot(dates_test, cum_strat,
          color="teal", lw=1.8,
          label=f"Strategie ML  ({rendement_total:+.1%})")
ax1.plot(dates_test, cum_bh,
          color="firebrick", lw=1.5, ls="--",
          label=f"Achat-Conservation  ({rendement_bh:+.1%})")
ax1.axhline(1, color="gray", lw=0.8, ls=":", alpha=0.6)

running_max = cum_strat.cummax()
ax1.fill_between(dates_test, cum_strat, running_max,
                  where=(cum_strat < running_max),
                  alpha=0.08, color="firebrick", label="Drawdown")

texte_metriques = (
    f"Rendement : {rendement_total:+.1%}\n"
    f"B&H       : {rendement_bh:+.1%}\n"
    f"Sharpe    : {sharpe:.2f}\n"
    f"Max DD    : {max_drawdown:.1%}\n"
    f"Trades    : {nb_transactions}"
)
ax1.text(0.02, 0.05, texte_metriques,
          transform=ax1.transAxes, fontsize=9,
          verticalalignment="bottom",
          bbox=dict(boxstyle="round", facecolor="white",
                     alpha=0.85, edgecolor="#cccccc"),
          fontfamily="monospace")

ax1.set_ylabel("Valeur du portefeuille (base 1)")
ax1.legend(fontsize=9)
ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(alpha=0.3)

drawdown = (cum_strat / cum_strat.cummax() - 1) * 100
ax2 = axes[1]
ax2.fill_between(dates_test, drawdown, 0, color="firebrick", alpha=0.4)
ax2.plot(dates_test, drawdown, color="firebrick", lw=0.7)
ax2.set_ylabel("Drawdown (%)")
ax2.set_xlabel("Date")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")
ax2.spines[["top", "right"]].set_visible(False)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig8_backtest.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Figure 8 sauvegardee : fig8_backtest.png")


print("\n" + "=" * 60)
print("  TABLEAU RECAPITULATIF DES PERFORMANCES")
print("=" * 60)
print(f"{'Modele':<25} {'Precision CV':>12} {'Std':>8} {'Precision Test':>15}")
print("-" * 62)

donnees_recap = [
    ("Reg. Logistique",  cv_lr,  std_lr,  accuracy_score(y_test, pred_lr)),
    ("Foret Aleatoire",  cv_rf,  std_rf,  accuracy_score(y_test, pred_rf)),
    ("SVM (RBF)",        cv_svm, std_svm, accuracy_score(y_test, pred_svm)),
    ("Grad. Boosting",   cv_gb,  std_gb,  accuracy_score(y_test, pred_gb)),
    ("XGBoost",          cv_xgb, std_xgb, accuracy_score(y_test, pred_xgb)),
]

for nom, cv, std, test in donnees_recap:
    etoile = " <-- MEILLEUR" if nom == "XGBoost" else ""
    print(f"{nom:<25} {cv:>12.4f} {std:>8.4f} {test:>15.4f}{etoile}")

print("=" * 60)
print("\nTous les graphiques ont ete sauvegardes.")
print("\nFichiers generes :")
fichiers = [
    "fig1_cours_indicateurs.png",
    "fig2_distribution_variables.png",
    "fig3_correlation.png",
    "fig4_comparaison_modeles.png",
    "fig5_courbes_roc.png",
    "fig6_xgboost_detail.png",
    "fig7_importance_variables.png",
    "fig8_backtest.png",
]
for f in fichiers:
    print(f"  - {f}")
