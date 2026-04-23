import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

TRAIN_FILE = os.path.join(DATA_DIR, 'TRAIN.csv')
TEST_FILE  = os.path.join(DATA_DIR, 'TEST_FINAL.csv')

CAT_COLS = ['store_type', 'location_type', 'region_code']

FEATURE_COLS = [
    'store_id', 'store_type', 'location_type', 'region_code',
    'holiday', 'discount',
    'year', 'month', 'day', 'day_of_week', 'week_of_year', 'quarter',
    'is_weekend', 'is_month_start', 'is_month_end', 'season',
    'holiday_discount', 'is_peak_month',
    'sales_lag_7', 'sales_lag_14', 'sales_lag_30',
    'sales_roll_mean_7', 'sales_roll_mean_30',
    'sales_roll_std_7', 'sales_roll_std_30',
    'store_avg_sales', 'store_std_sales',
]


def load_train():
    df = pd.read_csv(TRAIN_FILE)
    print(f"Train loaded: {df.shape}")
    return df


def load_test():
    df = pd.read_csv(TEST_FILE)
    print(f"Test  loaded: {df.shape}")
    return df


def _standardise_cols(df):
    df = df.copy()
    rename = {
        'ID': 'id', 'Store_id': 'store_id', 'Store_Type': 'store_type',
        'Location_Type': 'location_type', 'Region_Code': 'region_code',
        'Date': 'date', 'Holiday': 'holiday', 'Discount': 'discount',
        '#Order': 'num_orders', 'Sales': 'sales',
    }
    df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)
    df['date'] = pd.to_datetime(df['date'])
    df['discount'] = df['discount'].str.strip().str.lower().map({'yes': 1, 'no': 0})
    return df


def clean_train(df):
    df = _standardise_cols(df)
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['sales'], inplace=True)
    print(f"After cleaning: {len(df)} rows")
    return df


def clean_test(df):
    return _standardise_cols(df)


def _time_features(df):
    df['year']         = df['date'].dt.year
    df['month']        = df['date'].dt.month
    df['day']          = df['date'].dt.day
    df['day_of_week']  = df['date'].dt.dayofweek
    df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
    df['quarter']      = df['date'].dt.quarter
    df['is_weekend']   = (df['day_of_week'] >= 5).astype(int)
    df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
    df['is_month_end']   = df['date'].dt.is_month_end.astype(int)
    df['season'] = df['month'].map({
        12: 0, 1: 0, 2: 0,
        3: 1,  4: 1, 5: 1,
        6: 2,  7: 2, 8: 2,
        9: 3, 10: 3, 11: 3,
    })
    df['holiday_discount'] = df['holiday'] * df['discount']
    df['is_peak_month']    = df['month'].isin([1, 11, 12]).astype(int)
    return df


def _lag_features_fast(df):
    df = df.sort_values(['store_id', 'date']).copy()
    for lag in [7, 14, 30]:
        df[f'sales_lag_{lag}'] = df.groupby('store_id')['sales'].shift(lag)
    for w in [7, 30]:
        df[f'sales_roll_mean_{w}'] = (
            df.groupby('store_id')['sales']
            .transform(lambda x: x.shift(1).rolling(w, min_periods=3).mean())
        )
        df[f'sales_roll_std_{w}'] = (
            df.groupby('store_id')['sales']
            .transform(lambda x: x.shift(1).rolling(w, min_periods=3).std().fillna(0))
        )
    return df


def _lag_features_test(df_test, df_train_clean):
    pivot = df_train_clean.set_index(['store_id', 'date'])['sales']
    store_medians = df_train_clean.groupby('store_id')['sales'].median()
    global_median = store_medians.median()

    records = []
    for _, row in df_test.iterrows():
        sid, d = row['store_id'], row['date']
        hist = pivot.xs(sid, level='store_id') if sid in pivot.index.get_level_values(0) else pd.Series(dtype=float)
        rec = {}
        for lag in [7, 14, 30]:
            rec[f'sales_lag_{lag}'] = hist.get(d - pd.Timedelta(days=lag),
                                                store_medians.get(sid, global_median))
        for w in [7, 30]:
            past = hist[hist.index < d].tail(w)
            rec[f'sales_roll_mean_{w}'] = past.mean() if len(past) > 0 else store_medians.get(sid, global_median)
            rec[f'sales_roll_std_{w}']  = past.std()  if len(past) > 1 else 0.0
        records.append(rec)

    return pd.concat([df_test, pd.DataFrame(records, index=df_test.index)], axis=1)


def _encode(df, fit=True, encoders=None):
    df = df.copy()
    if fit:
        encoders = {}
        for col in CAT_COLS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    else:
        for col in CAT_COLS:
            le = encoders[col]
            df[col] = df[col].astype(str).apply(
                lambda x, le=le: le.transform([x])[0] if x in le.classes_ else 0
            )
    return df, encoders


def prepare_train(df_raw):
    df = clean_train(df_raw)
    df = _time_features(df)
    df = _lag_features_fast(df)

    lag_cols = [c for c in df.columns if 'lag' in c or 'roll' in c]
    df.dropna(subset=lag_cols, inplace=True)
    print(f"After dropping NaN lags: {len(df)} rows")

    store_stats = df.groupby('store_id')['sales'].agg(
        store_avg_sales='mean', store_std_sales='std'
    ).reset_index()
    df = df.merge(store_stats, on='store_id', how='left')

    df, encoders = _encode(df, fit=True)

    X = df[FEATURE_COLS].values
    y = df['sales'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(encoders,     os.path.join(MODELS_DIR, 'encoders.pkl'))
    joblib.dump(scaler,       os.path.join(MODELS_DIR, 'scaler.pkl'))
    joblib.dump(FEATURE_COLS, os.path.join(MODELS_DIR, 'feature_cols.pkl'))
    joblib.dump(store_stats,  os.path.join(MODELS_DIR, 'store_stats.pkl'))

    return X_scaled, y, FEATURE_COLS, encoders, scaler, df


def prepare_test(df_raw, df_train_clean, encoders, scaler):
    df = clean_test(df_raw)
    df = _time_features(df)

    print("Computing lag features for test set...")
    df = _lag_features_test(df, df_train_clean)

    store_medians = df_train_clean.groupby('store_id')['sales'].median()
    global_median = store_medians.median()

    for col in ['sales_lag_7', 'sales_lag_14', 'sales_lag_30',
                'sales_roll_mean_7', 'sales_roll_mean_30']:
        mask = df[col].isna()
        if mask.any():
            df.loc[mask, col] = df.loc[mask, 'store_id'].map(store_medians).fillna(global_median)
    for col in ['sales_roll_std_7', 'sales_roll_std_30']:
        df[col] = df[col].fillna(0)

    store_stats = df_train_clean.groupby('store_id')['sales'].agg(
        store_avg_sales='mean', store_std_sales='std'
    ).reset_index()
    df = df.merge(store_stats, on='store_id', how='left')

    df, _ = _encode(df, fit=False, encoders=encoders)

    X = df[FEATURE_COLS].fillna(0).values
    return scaler.transform(X), df
