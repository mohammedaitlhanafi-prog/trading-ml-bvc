import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import json, warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.5,
    'figure.dpi': 150,
})

BLUE = '#1a5276'; TEAL = '#0e6655'; RED = '#c0392b'; GRAY = '#7f8c8d'; GOLD = '#d4ac0d'

df = pd.read_csv('./atw_data.csv', index_col='Date', parse_dates=True)
c = df['Close']
ma50 = c.rolling(50).mean()
ma200 = c.rolling(200).mean()
bb_mid = c.rolling(20).mean()
bb_std = c.rolling(20).std()

fig, axes = plt.subplots(3, 1, figsize=(12, 9), gridspec_kw={'height_ratios': [3, 1, 1]})
fig.patch.set_facecolor('white')

ax1 = axes[0]
ax1.fill_between(df.index, bb_mid - 2*bb_std, bb_mid + 2*bb_std, alpha=0.08, color=BLUE, label='Bandes Bollinger')
ax1.plot(c, color=BLUE, linewidth=1.2, label='Cours ATW', alpha=0.9)
ax1.plot(ma50, color=GOLD, linewidth=1.2, linestyle='--', label='MA50', alpha=0.85)
ax1.plot(ma200, color=RED, linewidth=1.2, linestyle='-.', label='MA200', alpha=0.85)
ax1.set_ylabel('Prix (MAD)', fontsize=10)
ax1.legend(fontsize=8, loc='upper left')
ax1.set_title('Attijariwafa Bank (ATW) — Analyse Technique 2018–2024', fontsize=12, fontweight='bold', pad=10)
ax1.tick_params(labelbottom=False)

ax2 = axes[1]
delta = c.diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
ax2.plot(rsi, color=TEAL, linewidth=1.0)
ax2.axhline(70, color=RED, linestyle='--', linewidth=0.8, alpha=0.6)
ax2.axhline(30, color=TEAL, linestyle='--', linewidth=0.8, alpha=0.6)
ax2.fill_between(df.index, rsi, 70, where=(rsi > 70), alpha=0.2, color=RED)
ax2.fill_between(df.index, rsi, 30, where=(rsi < 30), alpha=0.2, color=TEAL)
ax2.set_ylim(0, 100); ax2.set_ylabel('RSI(14)', fontsize=9)
ax2.tick_params(labelbottom=False)

ax3 = axes[2]
ema12 = c.ewm(span=12).mean(); ema26 = c.ewm(span=26).mean()
macd = ema12 - ema26; signal = macd.ewm(span=9).mean(); hist = macd - signal
ax3.bar(df.index, hist, color=np.where(hist >= 0, TEAL, RED), alpha=0.6, width=1)
ax3.plot(macd, color=BLUE, linewidth=0.9, label='MACD')
ax3.plot(signal, color=GOLD, linewidth=0.9, linestyle='--', label='Signal')
ax3.set_ylabel('MACD', fontsize=9); ax3.legend(fontsize=7, loc='upper left')
ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax3.xaxis.set_major_locator(mdates.YearLocator())

fig.tight_layout(h_pad=0.4)
fig.savefig('./fig1_price_indicators.png', bbox_inches='tight', dpi=150)
plt.close()
print("Chart 1 done")

cv_df = pd.read_csv('./cv_results.csv', index_col=0)
with open('./backtest.json') as f: bt = json.load(f)

fig, ax = plt.subplots(figsize=(10, 4))
fig.patch.set_facecolor('white')

models_names = list(bt['results'].keys())
means = [bt['results'][m]['cv_mean'] for m in models_names]
stds = [bt['results'][m]['cv_std'] for m in models_names]
colors = [BLUE, TEAL, GOLD, RED, GRAY]
bars = ax.barh(models_names, means, xerr=stds, color=colors, alpha=0.8, height=0.5,
               error_kw={'elinewidth': 1.5, 'capsize': 4, 'ecolor': '#2c3e50'})
ax.axvline(0.5, color='black', linestyle='--', linewidth=1, alpha=0.5, label='Baseline 50%')
for bar, mean in zip(bars, means):
    ax.text(mean + 0.005, bar.get_y() + bar.get_height()/2,
            f'{mean:.3f}', va='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Accuracy (validation croisée temporelle)', fontsize=10)
ax.set_title('Comparaison des modèles ML — Accuracy (5-fold TimeSeriesCV)', fontsize=11, fontweight='bold')
ax.set_xlim(0.3, 0.7); ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig('./fig2_model_comparison.png', bbox_inches='tight', dpi=150)
plt.close()
print("Chart 2 done")

y_prob = np.load('./y_prob.npy')
y_pred = np.load('./y_pred.npy')
y_test = np.load('./y_test.npy')

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
fig.patch.set_facecolor('white')

im = axes[0].imshow(cm, cmap='Blues', aspect='auto')
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(cm[i,j]), ha='center', va='center',
                    fontsize=16, fontweight='bold',
                    color='white' if cm[i,j] > cm.max()/2 else 'black')
axes[0].set_xticks([0,1]); axes[0].set_yticks([0,1])
axes[0].set_xticklabels(['Prédit Baisse', 'Prédit Hausse'], fontsize=9)
axes[0].set_yticklabels(['Réel Baisse', 'Réel Hausse'], fontsize=9)
axes[0].set_title('Matrice de confusion — XGBoost', fontsize=11, fontweight='bold')

axes[1].hist(y_prob[y_test == 0], bins=25, alpha=0.6, color=RED, label='Réel Baisse (classe 0)', density=True)
axes[1].hist(y_prob[y_test == 1], bins=25, alpha=0.6, color=TEAL, label='Réel Hausse (classe 1)', density=True)
axes[1].axvline(0.5, color='black', linestyle='--', linewidth=1.2)
axes[1].set_xlabel('Probabilité prédite (hausse)', fontsize=10)
axes[1].set_ylabel('Densité', fontsize=10)
axes[1].set_title('Distribution des probabilités prédites', fontsize=11, fontweight='bold')
axes[1].legend(fontsize=8)

fig.tight_layout()
fig.savefig('./fig3_confusion_proba.png', bbox_inches='tight', dpi=150)
plt.close()
print("Chart 3 done")

cum_strat = pd.read_csv('./cum_strat.csv', index_col=0, parse_dates=True).squeeze()
cum_bh = pd.read_csv('./cum_bh.csv', index_col=0, parse_dates=True).squeeze()

fig, axes = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={'height_ratios': [3, 1]})
fig.patch.set_facecolor('white')

ax = axes[0]
ax.plot(cum_strat, color=TEAL, linewidth=1.8, label=f"Stratégie ML  (+{(cum_strat.iloc[-1]-1)*100:.1f}%)")
ax.plot(cum_bh, color=RED, linewidth=1.5, linestyle='--', label=f"Buy & Hold  ({(cum_bh.iloc[-1]-1)*100:.1f}%)", alpha=0.8)
ax.axhline(1, color=GRAY, linewidth=0.8, linestyle=':', alpha=0.6)

# Shade drawdown
running_max = cum_strat.cummax()
drawdown = (cum_strat / running_max) - 1
ax.fill_between(cum_strat.index, cum_strat, running_max,
                where=(drawdown < 0), alpha=0.08, color=RED, label='Drawdown')

ax.set_ylabel('Valeur du portefeuille (base 1)', fontsize=10)
ax.set_title('Backtesting — Stratégie XGBoost vs Buy & Hold', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)

ax2 = axes[1]
ax2.fill_between(drawdown.index, drawdown * 100, 0, color=RED, alpha=0.4)
ax2.set_ylabel('Drawdown (%)', fontsize=9)
ax2.set_xlabel('Date', fontsize=9)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10]))

# Add metrics box
metrics_text = (f"Rendement stratégie: +{bt['total_strat']*100:.1f}%\n"
                f"Rendement B&H: {bt['total_bh']*100:.1f}%\n"
                f"Sharpe: {bt['sharpe']:.2f}\n"
                f"Max drawdown: {bt['max_dd']*100:.1f}%\n"
                f"Nb transactions: {bt['n_trades']}")
ax.text(0.02, 0.05, metrics_text, transform=ax.transAxes, fontsize=8.5,
        verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.8, edgecolor='#cccccc'))

fig.tight_layout(h_pad=0.3)
fig.savefig('./fig4_backtest.png', bbox_inches='tight', dpi=150)
plt.close()
print("Chart 4 done")

fi = pd.read_csv('./feature_importance.csv', index_col=0, header=None).squeeze().sort_values(ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor('white')
colors_fi = [TEAL if i >= len(fi)-5 else BLUE for i in range(len(fi))]
ax.barh(fi.index, fi.values, color=colors_fi, alpha=0.85, height=0.6)
ax.set_xlabel("Importance (gain moyen)", fontsize=10)
ax.set_title("Top 15 variables — XGBoost Feature Importance", fontsize=11, fontweight='bold')
for i, (idx, val) in enumerate(fi.items()):
    ax.text(val + 0.0003, i, f'{val:.3f}', va='center', fontsize=8)
fig.tight_layout()
fig.savefig('./fig5_feature_importance.png', bbox_inches='tight', dpi=150)
plt.close()
print("Chart 5 done")

print("\nAll charts generated successfully.")
