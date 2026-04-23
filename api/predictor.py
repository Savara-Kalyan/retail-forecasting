import os
import numpy as np
import pandas as pd
import joblib

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

SEASON_MAP = {
    12: 0, 1: 0, 2: 0,
    3: 1,  4: 1, 5: 1,
    6: 2,  7: 2, 8: 2,
    9: 3, 10: 3, 11: 3,
}


class SalesPredictor:
    def __init__(self):
        self.model        = None
        self.scaler       = None
        self.encoders     = None
        self.feature_cols = None
        self.model_name   = "Not loaded"
        self.store_stats  = None

    def load(self):
        required = ['best_model.pkl', 'scaler.pkl', 'encoders.pkl', 'feature_cols.pkl']
        missing  = [f for f in required if not os.path.exists(os.path.join(MODELS_DIR, f))]
        if missing:
            raise FileNotFoundError(f"Missing: {missing}. Run the ML notebook first.")

        self.model        = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
        self.scaler       = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
        self.encoders     = joblib.load(os.path.join(MODELS_DIR, 'encoders.pkl'))
        self.feature_cols = joblib.load(os.path.join(MODELS_DIR, 'feature_cols.pkl'))

        name_path = os.path.join(MODELS_DIR, 'best_model_name.pkl')
        self.model_name = joblib.load(name_path) if os.path.exists(name_path) else type(self.model).__name__

        stats_path = os.path.join(MODELS_DIR, 'store_stats.pkl')
        if os.path.exists(stats_path):
            self.store_stats = joblib.load(stats_path)

        print(f"[Predictor] Model: {self.model_name}, Features: {len(self.feature_cols)}")
        return self

    @property
    def is_ready(self):
        return self.model is not None

    def _encode(self, col, value):
        le = self.encoders.get(col)
        if le is None:
            return 0
        return int(le.transform([value])[0]) if value in le.classes_ else 0

    def _store_stats(self, store_id):
        if self.store_stats is None:
            return 42784.0, 8000.0
        row = self.store_stats[self.store_stats['store_id'] == store_id]
        if row.empty:
            return 42784.0, 8000.0
        return float(row['store_avg_sales'].iloc[0]), float(row['store_std_sales'].iloc[0])

    def build_features(self, data: dict) -> np.ndarray:
        dt    = pd.to_datetime(data['date'])
        month = dt.month
        recent = float(data.get('recent_sales') or 42784.0)
        std    = float(data.get('sales_std')    or 8000.0)
        store_avg, store_std = self._store_stats(int(data['store_id']))

        row = {
            'store_id':          int(data['store_id']),
            'store_type':        self._encode('store_type',    str(data['store_type'])),
            'location_type':     self._encode('location_type', str(data['location_type'])),
            'region_code':       self._encode('region_code',   str(data['region_code'])),
            'holiday':           int(data.get('holiday', 0)),
            'discount':          int(data.get('discount', 0)),
            'year':              dt.year,
            'month':             month,
            'day':               dt.day,
            'day_of_week':       dt.dayofweek,
            'week_of_year':      int(dt.isocalendar()[1]),
            'quarter':           (month - 1) // 3 + 1,
            'is_weekend':        int(dt.dayofweek >= 5),
            'is_month_start':    int(dt.day == 1),
            'is_month_end':      int(dt.day == pd.Timestamp(dt.year, month, 1).days_in_month),
            'season':            SEASON_MAP[month],
            'holiday_discount':  int(data.get('holiday', 0)) * int(data.get('discount', 0)),
            'is_peak_month':     int(month in {1, 11, 12}),
            'sales_lag_7':       recent,
            'sales_lag_14':      recent,
            'sales_lag_30':      recent,
            'sales_roll_mean_7':  recent,
            'sales_roll_mean_30': recent,
            'sales_roll_std_7':   std,
            'sales_roll_std_30':  std,
            'store_avg_sales':    store_avg,
            'store_std_sales':    store_std,
        }

        df = pd.DataFrame([row])
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0.0

        X = df[self.feature_cols].fillna(0).values
        return self.scaler.transform(X)

    def predict_one(self, data: dict) -> float:
        X    = self.build_features(data)
        pred = float(self.model.predict(X)[0])
        return round(max(0.0, pred), 2)

    def predict_batch(self, records: list) -> list:
        rows = [self.build_features(rec)[0] for rec in records]
        preds = self.model.predict(np.array(rows))
        return [round(max(0.0, float(p)), 2) for p in preds]


predictor = SalesPredictor()
