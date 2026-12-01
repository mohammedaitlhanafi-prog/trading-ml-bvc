import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import xgboost as xgb

df = pd.read_csv('./atw_data.csv', index_col='Date', parse_dates=True)

def compute_features(df):
    d = df.copy()
    c = d['Close']
    h, l, v = d['High'], d['Low'], d['Volume']

    # Returns
    d['ret_1'] = c.pct_change(1)
    d['ret_3'] = c.pct_change(3)
    d['ret_5'] = c.pct_change(5)
    d['ret_10'] = c.pct_change(10)
    d['ret_20'] = c.pct_change(20)

    # Moving averages
    for w in [5, 10, 20, 50, 200]:
        d[f'ma{w}'] = c.rolling(w).mean()
        d[f'ma{w}_ratio'] = c / d[f'ma{w}']

    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    d['macd'] = ema12 - ema26
    d['macd_signal'] = d['macd'].ewm(span=9).mean()
    d['macd_hist'] = d['macd'] - d['macd_signal']

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d['rsi'] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    # Bollinger Bands
    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    d['bb_upper'] = ma20 + 2*std20
    d['bb_lower'] = ma20 - 2*std20
    d['bb_pct'] = (c - d['bb_lower']) / (d['bb_upper'] - d['bb_lower'])
    d['bb_width'] = (d['bb_upper'] - d['bb_lower']) / ma20

    # Stochastic
    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    d['stoch_k'] = 100 * (c - low14) / (high14 - low14 + 1e-10)
    d['stoch_d'] = d['stoch_k'].rolling(3).mean()

    # ATR (volatility)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    d['atr14'] = tr.rolling(14).mean()
    d['atr14_ratio'] = d['atr14'] / c

    # Volume indicators
    d['vol_ma20'] = v.rolling(20).mean()
    d['vol_ratio'] = v / d['vol_ma20']
    d['obv'] = (np.sign(d['ret_1']) * v).cumsum()
    d['obv_ma'] = d['obv'].rolling(20).mean()
    d['obv_ratio'] = d['obv'] / d['obv_ma']

    # Price patterns
    d['hl_ratio'] = (h - l) / c
    d['upper_shadow'] = (h - np.maximum(d['Open'], c)) / c
    d['lower_shadow'] = (np.minimum(d['Open'], c) - l) / c

    # Lag features
    for lag in [1, 2, 3, 5]:
        d[f'close_lag{lag}'] = c.shift(lag)
        d[f'ret_lag{lag}'] = d['ret_1'].shift(lag)

    # Rolling stats
    d['vol_5'] = d['ret_1'].rolling(5).std()
    d['vol_20'] = d['ret_1'].rolling(20).std()
    d['skew_20'] = d['ret_1'].rolling(20).skew()

    # Target: 1 if next 5-day return > 0
    d['target'] = (c.pct_change(5).shift(-5) > 0).astype(int)

    return d

df_feat = compute_features(df)
df_feat.dropna(inplace=True)

feature_cols = [c for c in df_feat.columns 
                if c not in ['Open','High','Low','Close','Volume','target']
                and not c.startswith('ma') and not c.startswith('bb_upper') 
                and not c.startswith('bb_lower')]

# Keep useful engineered cols
keep = ['ret_1','ret_3','ret_5','ret_10','ret_20',
        'ma5_ratio','ma10_ratio','ma20_ratio','ma50_ratio','ma200_ratio',
        'macd','macd_signal','macd_hist','rsi',
        'bb_pct','bb_width','stoch_k','stoch_d',
        'atr14_ratio','vol_ratio','obv_ratio',
        'hl_ratio','upper_shadow','lower_shadow',
        'ret_lag1','ret_lag2','ret_lag3','ret_lag5',
        'vol_5','vol_20','skew_20']

X = df_feat[keep]
y = df_feat['target']

print(f"Dataset: {len(X)} samples, {len(keep)} features")
print(f"Class balance: {y.mean():.2%} positive (next 5d up)")

tscv = TimeSeriesSplit(n_splits=5)

models = {
    'Logistic Regression': LogisticRegression(C=0.1, max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=20, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
    'XGBoost': xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8,
                                   eval_metric='logloss', random_state=42, verbosity=0),
    'SVM': SVC(C=1.0, kernel='rbf', probability=True, random_state=42),
}

results = {}
scaler = StandardScaler()

for name, model in models.items():
    fold_accs = []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        Xs_train = scaler.fit_transform(X_train)
        Xs_test = scaler.transform(X_test)
        model.fit(Xs_train, y_train)
        pred = model.predict(Xs_test)
        fold_accs.append(accuracy_score(y_test, pred))
    results[name] = {'cv_mean': np.mean(fold_accs), 'cv_std': np.std(fold_accs), 'folds': fold_accs}
    print(f"{name}: {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")

split = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

scaler_final = StandardScaler()
Xs_train = scaler_final.fit_transform(X_train)
Xs_test = scaler_final.transform(X_test)

best_model = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 eval_metric='logloss', random_state=42, verbosity=0)
best_model.fit(Xs_train, y_train)
y_pred = best_model.predict(Xs_test)
y_prob = best_model.predict_proba(Xs_test)[:,1]

test_acc = accuracy_score(y_test, y_pred)
print(f"\nXGBoost test accuracy: {test_acc:.4f}")
print(classification_report(y_test, y_pred))

test_dates = X_test.index
test_prices = df.loc[test_dates, 'Close'].copy()

# Simple signal: buy when prob > 0.55, sell/short when prob < 0.45
threshold_buy = 0.55
threshold_sell = 0.45

signals = pd.Series(0, index=test_dates)
signals[y_prob > threshold_buy] = 1
signals[y_prob < threshold_sell] = -1

# Strategy returns
price_ret = test_prices.pct_change().shift(-1)
strat_ret = signals.shift(1) * price_ret

# Metrics
cum_strat = (1 + strat_ret.fillna(0)).cumprod()
cum_bh = (1 + price_ret.fillna(0)).cumprod()

total_strat = cum_strat.iloc[-1] - 1
total_bh = cum_bh.iloc[-1] - 1
sharpe = strat_ret.mean() / strat_ret.std() * np.sqrt(252) if strat_ret.std() > 0 else 0
max_dd = ((cum_strat / cum_strat.cummax()) - 1).min()
n_trades = (signals.diff().abs() > 0).sum()

print(f"\nBacktest results (test set):")
print(f"Strategy return: {total_strat:.2%}")
print(f"Buy & Hold return: {total_bh:.2%}")
print(f"Sharpe ratio: {sharpe:.2f}")
print(f"Max drawdown: {max_dd:.2%}")
print(f"Number of trades: {n_trades}")

fi = pd.Series(best_model.feature_importances_, index=keep).sort_values(ascending=False)
print(f"\nTop 10 features:\n{fi.head(10)}")

# Save everything
np.save('./y_prob.npy', y_prob)
np.save('./y_pred.npy', y_pred)
np.save('./y_test.npy', y_test.values)
cum_strat.to_csv('./cum_strat.csv')
cum_bh.to_csv('./cum_bh.csv')
fi.to_csv('./feature_importance.csv')
pd.DataFrame(results).T.to_csv('./cv_results.csv')

# Save backtest params
import json
backtest = {
    'total_strat': float(total_strat),
    'total_bh': float(total_bh),
    'sharpe': float(sharpe),
    'max_dd': float(max_dd),
    'n_trades': int(n_trades),
    'test_acc': float(test_acc),
    'results': {k: {'cv_mean': float(v['cv_mean']), 'cv_std': float(v['cv_std'])} for k,v in results.items()}
}
with open('./backtest.json', 'w') as f:
    json.dump(backtest, f, indent=2)

print("\nAll data saved.")
