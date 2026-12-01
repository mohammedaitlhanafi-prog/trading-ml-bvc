"""
Simulate realistic Casablanca Stock Exchange (BVC) data for Attijariwafa Bank (ATW)
Based on realistic price ranges and volatility for the Moroccan market
"""
import pandas as pd
import numpy as np

np.random.seed(42)

# Generate realistic ATW price data (2018-2024)
# ATW traded roughly between 300 and 600 MAD in recent years
dates = pd.date_range(start='2018-01-01', end='2024-12-31', freq='B')
n = len(dates)

# Simulate price path with realistic parameters
# Geometric Brownian Motion with regime changes
mu = 0.00008  # daily drift ~2% per year
sigma_base = 0.012  # daily vol ~19% annualized

prices = [430.0]
regimes = []

for i in range(1, n):
    # Regime changes (bull/bear/neutral)
    if i < 250:  regime = 'bull'
    elif i < 400: regime = 'bear'
    elif i < 600: regime = 'bull'
    elif i < 750: regime = 'bear'  # COVID crash
    elif i < 950: regime = 'recovery'
    elif i < 1200: regime = 'bull'
    elif i < 1400: regime = 'neutral'
    else: regime = 'bull'
    regimes.append(regime)
    
    regime_mu = {'bull': 0.00025, 'bear': -0.00030, 'neutral': 0.00005, 'recovery': 0.00040}[regime]
    regime_sigma = {'bull': 0.010, 'bear': 0.016, 'neutral': 0.009, 'recovery': 0.014}[regime]
    
    ret = np.random.normal(regime_mu, regime_sigma)
    price = prices[-1] * (1 + ret)
    price = max(250, min(700, price))  # realistic bounds for ATW
    prices.append(price)

# Build OHLCV
df_list = []
for i, (date, close) in enumerate(zip(dates, prices)):
    intraday_range = close * np.random.uniform(0.005, 0.025)
    high = close + intraday_range * np.random.uniform(0.3, 1.0)
    low = close - intraday_range * np.random.uniform(0.3, 1.0)
    open_ = low + (high - low) * np.random.uniform(0.1, 0.9)
    volume = int(np.random.lognormal(np.log(50000), 0.8))
    df_list.append({'Date': date, 'Open': round(open_, 2), 'High': round(high, 2),
                    'Low': round(low, 2), 'Close': round(close, 2), 'Volume': volume})

df = pd.DataFrame(df_list).set_index('Date')
df.to_csv('./atw_data.csv')
print(f"Generated {len(df)} trading days")
print(df.head())
print(df.tail())
print(f"\nClose stats:\n{df['Close'].describe()}")
