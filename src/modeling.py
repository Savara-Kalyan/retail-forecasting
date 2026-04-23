import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
VIZ_DIR    = os.path.join(os.path.dirname(__file__), '..', 'visualizations')
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)


def compute_metrics(y_true, y_pred, label=''):
    y_pred = np.maximum(y_pred, 0)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    print(f"\n  Model : {label}")
    print(f"  MAE   : {mae:,.2f}")
    print(f"  RMSE  : {rmse:,.2f}")
    print(f"  MAPE  : {mape:.2f}%")
    print(f"  R2    : {r2:.4f}")
    return {'Model': label, 'MAE': round(mae, 2), 'RMSE': round(rmse, 2),
            'MAPE': round(mape, 2), 'R2': round(r2, 4)}


def plot_feature_importance(model, feature_cols, model_name):
    if hasattr(model, 'feature_importances_'):
        imp = model.feature_importances_
    elif hasattr(model, 'coef_'):
        imp = np.abs(model.coef_)
    else:
        return

    imp_df = pd.DataFrame({'feature': feature_cols, 'importance': imp})
    imp_df.sort_values('importance', ascending=False, inplace=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(imp_df['feature'][:20][::-1], imp_df['importance'][:20][::-1], color='steelblue')
    ax.set_title(f'Feature Importance - {model_name}')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, f'feat_imp_{model_name.lower().replace(" ", "_")}.png'), bbox_inches='tight')
    plt.close()


def plot_forecast(y_true, y_pred, model_name):
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    n = min(600, len(y_true))
    axes[0].plot(y_true[:n], label='Actual', color='steelblue', lw=1)
    axes[0].plot(y_pred[:n], label='Predicted', color='darkorange', lw=1, ls='--')
    axes[0].set_title(f'{model_name} - Forecast vs Actual')
    axes[0].legend()
    axes[0].set_ylabel('Sales')

    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.25, s=8, color='steelblue')
    axes[1].axhline(0, color='red', ls='--')
    axes[1].set_title('Residual Plot')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Residual')

    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, f'forecast_{model_name.lower().replace(" ", "_")}.png'), bbox_inches='tight')
    plt.close()


def plot_comparison(results):
    df = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, metric, asc in zip(axes, ['RMSE', 'MAE', 'R2'], [True, True, False]):
        sdf = df.sort_values(metric, ascending=asc)
        colors = ['seagreen' if i == 0 else 'steelblue' for i in range(len(sdf))]
        ax.barh(sdf['Model'], sdf[metric], color=colors)
        ax.set_title(metric)

    plt.suptitle('Model Comparison', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, 'model_comparison.png'), bbox_inches='tight')
    plt.close()


def train_all(X_train, X_val, y_train, y_val, feature_cols):
    model_defs = [
        ('Linear Regression', lambda: LinearRegression()),
        ('Ridge',             lambda: Ridge(alpha=50)),
        ('Random Forest',     lambda: RandomForestRegressor(n_estimators=300, max_depth=12,
                                                             min_samples_leaf=5, n_jobs=-1, random_state=42)),
        ('XGBoost',           lambda: xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=7,
                                                        subsample=0.8, colsample_bytree=0.8,
                                                        n_jobs=-1, random_state=42, verbosity=0)),
        ('LightGBM',          lambda: lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, max_depth=7,
                                                         num_leaves=63, subsample=0.8, n_jobs=-1,
                                                         random_state=42, verbose=-1)),
    ]

    results, trained = [], {}
    best_rmse, best_name = np.inf, None

    for name, fn in model_defs:
        print(f"\nTraining {name}...")
        m = fn()
        m.fit(X_train, y_train)
        pred = np.maximum(m.predict(X_val), 0)

        metrics = compute_metrics(y_val, pred, label=name)
        results.append(metrics)
        trained[name] = m

        plot_forecast(y_val, pred, name)
        plot_feature_importance(m, feature_cols, name)
        joblib.dump(m, os.path.join(MODELS_DIR, f'{name.lower().replace(" ", "_")}.pkl'))

        if metrics['RMSE'] < best_rmse:
            best_rmse = metrics['RMSE']
            best_name = name

    plot_comparison(results)

    print(f"\nBest model: {best_name}  (RMSE={best_rmse:,.2f})")
    joblib.dump(trained[best_name], os.path.join(MODELS_DIR, 'best_model.pkl'))
    joblib.dump(best_name,          os.path.join(MODELS_DIR, 'best_model_name.pkl'))

    return pd.DataFrame(results), trained, best_name
