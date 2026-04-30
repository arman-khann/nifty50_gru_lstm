# CA 24 – Theory Assignment 1: Multi-Output Time-Series Forecasting

**Course:** CA 24  
**Weightage:** 10 marks  
**Due:** April 30, 2026

## Overview

LSTM and GRU models (PyTorch) for multi-output time-series forecasting on the [NIFTY-50 Stock Market Dataset (2000-2021)](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data).

**Dataset used:** `DRREDDY.csv` (Roll No. 12)

## Task

- **Input:** last 10 trading days × 11 features  
- **Output:** next 5 trading days × 11 features  

**Features:** Prev Close, Open, High, Low, Last, Close, VWAP, Volume, Turnover, Trades, Deliverable Volume / %Deliverble

## ML Pipeline

1. Load dataset  
2. Data cleaning (parse dates, remove duplicates, handle NaN, enforce numeric types)  
3. Chronological train/test split (80/20), MinMax normalization (fit on train only)  
4. Sliding-window sequence generation (window=10, horizon=5, overlap=5)  
5. LSTM & GRU model training (Adam + ReduceLROnPlateau, gradient clipping)  
6. Evaluation: MSE, RMSE, MAE  
7. Plots: training loss, per-feature RMSE, date-wise prediction vs true values, Close price focus chart  

## Setup

```bash
pip install -r requirements.txt
jupyter notebook nifty50_lstm_gru.ipynb
```

## Results

Run all cells in `nifty50_lstm_gru.ipynb` to reproduce all outputs.
