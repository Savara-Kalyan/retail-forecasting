import sys
import os
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from src.preprocessing import load_train, load_test, prepare_train, prepare_test, clean_train
from src.eda import run_full_eda
from src.modeling import train_all


def main(data_path=None):
    print("=" * 50)
    print("  SALES FORECASTING - TRAINING PIPELINE")
    print("=" * 50)

    df_train_raw = load_train()
    df_test_raw  = load_test()

    print("\nRunning EDA...")
    df_eda = clean_train(df_train_raw)
    df_eda['month']       = df_eda['date'].dt.month
    df_eda['day_of_week'] = df_eda['date'].dt.dayofweek
    df_eda['quarter']     = df_eda['date'].dt.quarter
    run_full_eda(df_eda)

    print("\nTraining models...")
    X, y, feature_cols, encoders, scaler, df_eng = prepare_train(df_train_raw)

    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    print(f"Train: {X_train.shape}, Val: {X_val.shape}")

    results_df, models, best_name = train_all(X_train, X_val, y_train, y_val, feature_cols)

    print("\nResults:")
    print(results_df.to_string(index=False))
    results_df.to_csv('models/results_summary.csv', index=False)

    print("\nGenerating test predictions...")
    df_train_clean = clean_train(df_train_raw)
    X_test, _ = prepare_test(df_test_raw, df_train_clean, encoders, scaler)

    preds = np.maximum(models[best_name].predict(X_test), 0)
    submission = df_test_raw[['ID']].copy()
    submission['Sales'] = np.round(preds, 2)
    submission.to_csv('models/submission.csv', index=False)
    print(f"Submission saved -> models/submission.csv  ({len(submission):,} rows)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=None)
    args = parser.parse_args()
    main(args.data)
