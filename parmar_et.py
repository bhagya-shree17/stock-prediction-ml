# ============================================================
# Stock Market Prediction Using Machine Learning
# Replication of Parmar et al. (2018) - NIT Hamirpur
# Models: Linear Regression + Stacked LSTM
# Data: Yahoo Finance (single company)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ──────────────────────────────────────────────────────────────
# STEP 1: Load Data from Yahoo Finance
# Paper: ~9 lakh records, features = open, close, low, high, volume
# ──────────────────────────────────────────────────────────────
TICKER = "HDFCBANK.NS"   # Change to any company symbol

df_raw = yf.download(TICKER, start="2010-01-01", end="2023-12-31", progress=False)
df_raw = df_raw.reset_index()

df = df_raw[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"Ticker: {TICKER} | Total Records: {len(df)}")
print(df.head())

# ──────────────────────────────────────────────────────────────
# STEP 2: Normalize Data using sklearn (as per paper)
# ──────────────────────────────────────────────────────────────
feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
scaler_full = MinMaxScaler(feature_range=(0, 1))
df_scaled = pd.DataFrame(
    scaler_full.fit_transform(df[feature_cols]),
    columns=feature_cols
)

# Separate scaler for Close (for inverse transform later)
close_scaler = MinMaxScaler()
close_scaler.fit(df[['Close']].values)

# ──────────────────────────────────────────────────────────────
# STEP 3: Train/Test Split — 80% train, 20% test (as per paper)
# ──────────────────────────────────────────────────────────────
split = int(len(df_scaled) * 0.80)

X = df_scaled[['Open', 'High', 'Low', 'Volume']].values
y = df_scaled['Close'].values

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

dates_train = df['Date'].values[:split]
dates_test  = df['Date'].values[split:]

print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")


# ============================================================
# MODEL A: Linear Regression
# Paper eq: V = a*K + b + error
# Gradient descent minimizes error; R² confidence test used
# batch_size=512, epochs=90 (noted for the LSTM in paper;
# Regression uses sklearn's closed-form / gradient descent)
# ============================================================

reg = LinearRegression()
reg.fit(X_train, y_train)

y_train_pred = reg.predict(X_train)
y_test_pred  = reg.predict(X_test)

# R² Score — paper reports 0.86625
r2_train = r2_score(y_train, y_train_pred)
r2_test  = r2_score(y_test,  y_test_pred)
print(f"\n[Regression] R² Train: {r2_train:.5f}")
print(f"[Regression] R² Test : {r2_test:.5f}  (paper: 0.86625)")

# Inverse transform to actual USD prices
y_train_actual = close_scaler.inverse_transform(y_train.reshape(-1, 1)).flatten()
y_train_pred_p = close_scaler.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
y_test_actual  = close_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
y_test_pred_p  = close_scaler.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()

# ──────────────────────────────────────────────────────────────
# PLOT 1 — Fig. 3: Price vs Date (Regression)
# ──────────────────────────────────────────────────────────────
all_dates  = np.concatenate([dates_train, dates_test])
all_actual = np.concatenate([y_train_actual, y_test_actual])
all_pred   = np.concatenate([y_train_pred_p, y_test_pred_p])

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(pd.to_datetime(all_dates), all_actual,
        color='steelblue', linewidth=1.0, label='Actual Price')
ax.plot(pd.to_datetime(all_dates), all_pred,
        color='darkorange', linewidth=1.0, alpha=0.85, label='Predicted Price')
ax.axvline(pd.to_datetime(dates_test[0]),
           color='gray', linestyle='--', linewidth=0.9, label='Train/Test Boundary')

ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Stock Price (USD)', fontsize=12)
ax.set_title(
    f'Fig. 3 – Regression Based Model: Price vs Date  |  R² = {r2_test:.5f}',
    fontsize=13, fontweight='bold'
)
ax.legend(fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.xaxis.set_major_locator(mdates.YearLocator(2))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('plot_fig3_regression.png', dpi=150)
plt.show()
print("Fig. 3 saved → plot_fig3_regression.png")


# ============================================================
# MODEL B: LSTM Network
# Paper Architecture:
#   • 2 stacked LSTM layers, each with 256 units
#   • Dropout = 0.3 after each LSTM
#   • Dense(32) → Dense(1)
#   • Loss: MSE | Metric: accuracy
#   • Batch size: 512 | Epochs: 90
# ============================================================

LOOKBACK   = 60    # sliding window of past 60 days
BATCH_SIZE = 512   # as per paper
EPOCHS     = 90    # as per paper

# Use only Close price (scaled) for sequence prediction
close_seq = df_scaled['Close'].values.reshape(-1, 1)

def create_sequences(data, lookback):
    X_s, y_s = [], []
    for i in range(lookback, len(data)):
        X_s.append(data[i - lookback:i, 0])
        y_s.append(data[i, 0])
    return np.array(X_s), np.array(y_s)

# Build sequences from full dataset, then split
X_all_seq, y_all_seq = create_sequences(close_seq, LOOKBACK)

n_train_seq = split - LOOKBACK
X_lstm_train = X_all_seq[:n_train_seq].reshape(-1, LOOKBACK, 1)
y_lstm_train = y_all_seq[:n_train_seq]
X_lstm_test  = X_all_seq[n_train_seq:].reshape(-1, LOOKBACK, 1)
y_lstm_test  = y_all_seq[n_train_seq:]

print(f"\nLSTM sequences — Train: {X_lstm_train.shape} | Test: {X_lstm_test.shape}")

# Build model exactly as described in paper
tf.random.set_seed(42)

model = Sequential([
    # Layer [0]: First LSTM — return_sequences=True to stack
    LSTM(units=256, return_sequences=True, input_shape=(LOOKBACK, 1)),
    Dropout(0.3),

    # Layer [1]: Second LSTM
    LSTM(units=256, return_sequences=False),
    Dropout(0.3),

    # Core dense layer: 32 parameters
    Dense(32),

    # Output layer: 1 predicted Close value
    Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error', metrics=['accuracy'])
model.summary()

# Train
history = model.fit(
    X_lstm_train, y_lstm_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    verbose=1
)

# Predict
train_pred = model.predict(X_lstm_train, verbose=0)
test_pred  = model.predict(X_lstm_test,  verbose=0)

# Scores (paper: Train 0.00106 MSE / 0.03 RMSE | Test 0.00875 MSE / 0.09 RMSE)
train_mse  = mean_squared_error(y_lstm_train, train_pred)
test_mse   = mean_squared_error(y_lstm_test,  test_pred)
train_rmse = np.sqrt(train_mse)
test_rmse  = np.sqrt(test_mse)

print(f"\n[LSTM] Train Score: {train_mse:.5f} MSE  ({train_rmse:.4f} RMSE)")
print(f"       Paper value:  0.00106 MSE  (0.03 RMSE)")
print(f"[LSTM] Test  Score: {test_mse:.5f} MSE  ({test_rmse:.4f} RMSE)")
print(f"       Paper value:  0.00875 MSE  (0.09 RMSE)")

# Inverse transform to USD
actual_price = close_scaler.inverse_transform(y_lstm_test.reshape(-1, 1)).flatten()
pred_price   = close_scaler.inverse_transform(test_pred.reshape(-1, 1)).flatten()

# ──────────────────────────────────────────────────────────────
# PLOT 2 — Fig. 4: Actual vs Predicted Trend (LSTM)
# Blue = actual, Red = predicted (as in paper)
# ──────────────────────────────────────────────────────────────
# lstm_dates = df['Date'].values[split + LOOKBACK: split + LOOKBACK + len(actual_price)]
lstm_dates = df['Date'].values[split: split + len(actual_price)]


fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(pd.to_datetime(lstm_dates), actual_price,
        color='blue', linewidth=1.3, label='Actual Price')
ax.plot(pd.to_datetime(lstm_dates), pred_price,
        color='red', linewidth=1.3, alpha=0.85, label='Predicted Price (LSTM)')

ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Stock Price (USD)', fontsize=12)
ax.set_title(
    f'Fig. 4 – LSTM Based Model: Actual vs Predicted Trend\n'
    f'Train: {train_mse:.5f} MSE ({train_rmse:.4f} RMSE)  |  '
    f'Test: {test_mse:.5f} MSE ({test_rmse:.4f} RMSE)',
    fontsize=12, fontweight='bold'
)
ax.legend(fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('plot_fig4_lstm.png', dpi=150)
plt.show()
print("Fig. 4 saved → plot_fig4_lstm.png")