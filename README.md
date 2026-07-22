# Stock Market Prediction Using Machine Learning: A Replication Study

A Python replication of Parmar et al. (2018), comparing a linear-regression baseline against a stacked LSTM for next-day closing-price prediction on HDFC Bank.

> Course project — Foundations of Financial Risk (ECO723), IIT Kanpur
> Co-authored by **Bhagyashree** and **Akash Pal**

## Overview

Parmar et al. (2018, ICSCCC) benchmark a classical linear model against a deep sequential model on the same price-prediction task. This replication reproduces that comparison on **HDFC Bank daily data (2010–2024, 3,454 observations)** from Yahoo Finance, using Open, High, Low, and Volume to predict the closing price.

## What this replication does

- **Compares two models** on identical data: a linear-regression baseline and a **two-layer stacked LSTM** (256 units per layer, dropout 0.3, Dense(32) → Dense(1)), built in TensorFlow/Keras.
- **Follows the paper's preprocessing**: Min-Max normalisation, an 80/20 train-test split, and a 60-day lookback window for the LSTM.
- **Beats the original paper's benchmarks** on both models — Test R² of 0.996 vs. 0.866 for regression; Test RMSE of 0.024 vs. 0.09 for the LSTM.
- **Confirms the paper's central finding**: the LSTM outperforms regression, while both produce strong results on this stock.

## Results (HDFC Bank)

| Metric | Paper | This study |
|--------|-------|-----------|
| Regression Test R² | 0.86625 | 0.99599 |
| LSTM Test MSE | 0.00875 | 0.00055 |
| LSTM Test RMSE | 0.0900 | 0.0235 |

Running the script prints these scores and saves two figures: `plot_fig3_regression.png` and `plot_fig4_lstm.png`.

## Running it

```bash
pip install -r requirements.txt
python parmar_et.py
```

Data is pulled live from Yahoo Finance via `yfinance` — no data file to commit. Note that Yahoo occasionally revises historical series, so the exact figures may drift slightly from run to run. To try a different stock, change the `TICKER` variable at the top.

## Full write-up

`ECO723_Presentation.pdf` walks through the motivation, data, model architectures, and the full results comparison.

## Reference

> Parmar, I., et al. (2018). Stock Market Prediction Using Machine Learning. *ICSCCC 2018*.

This repository is an independent replication for educational purposes and is not affiliated with the original authors.

## License

*[MIT recommended for the code.]*
