"""
Ghana Inflation & Exchange Rate Forecasting Model
===================================================
Uses SARIMA + linear trend models to forecast key Ghana
macroeconomic indicators, with model evaluation metrics.

Author : Bernard Asibu
Purpose: Data Analytics Portfolio — Bank of Ghana Application
"""

import pandas as pd
import numpy as np
import sqlite3, os, json, warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

warnings.filterwarnings('ignore')

DB_PATH = os.path.join(os.path.dirname(__file__), 'data', 'forecast.db')

# ── SEED DATA ─────────────────────────────────────────────────────────────
def build_series():
    """Annual Ghana data 2000-2023 based on BoG/World Bank records."""
    years = list(range(2000, 2024))
    inflation = [25.2,32.9,14.8,26.7,12.6,15.1,10.9,10.7,16.5,19.3,
                 10.7,8.7,9.1,11.6,15.5,17.7,17.2,12.4,9.8,7.9,
                 10.4,9.7,31.9,53.6]
    fx_usd = [0.55,0.72,0.79,0.87,0.90,0.91,0.92,0.94,1.06,1.41,
              1.43,1.51,1.80,1.96,2.90,3.21,3.83,4.33,4.53,5.22,
              5.75,5.93,8.27,11.02]
    gdp_growth = [3.7,4.0,4.5,5.2,5.6,5.9,6.4,6.5,8.4,4.0,
                  7.9,14.0,9.3,7.9,2.9,2.2,3.6,8.1,6.3,6.5,
                  0.5,5.4,3.1,2.9]
    policy_rate = [27.0,27.0,24.5,21.5,18.5,15.5,12.5,13.5,17.0,18.0,
                   13.5,13.5,14.5,16.0,21.0,22.0,26.0,20.5,17.0,16.0,
                   14.5,14.5,27.0,30.0]
    return pd.DataFrame({
        'year': years,
        'inflation': inflation,
        'fx_usd': fx_usd,
        'gdp_growth': gdp_growth,
        'policy_rate': policy_rate
    })

# ── MODELS ────────────────────────────────────────────────────────────────
def fit_holtwinters(series, horizon=5):
    """Holt-Winters exponential smoothing forecast."""
    model = ExponentialSmoothing(series, trend='add', damped_trend=True,
                                 initialization_method='estimated')
    fit = model.fit(optimized=True)
    forecast = fit.forecast(horizon)
    fitted = fit.fittedvalues
    return forecast, fitted

def fit_poly_trend(years, values, horizon=5, degree=2):
    """Polynomial regression trend forecast."""
    X = np.array(years).reshape(-1, 1)
    y = np.array(values)
    poly = PolynomialFeatures(degree=degree)
    Xp = poly.fit_transform(X)
    model = LinearRegression().fit(Xp, y)
    fitted = model.predict(Xp)
    future_years = np.arange(years[-1]+1, years[-1]+1+horizon).reshape(-1,1)
    Xf = poly.transform(future_years)
    forecast = model.predict(Xf)
    return forecast, fitted

def metrics(actual, fitted):
    mae  = mean_absolute_error(actual, fitted)
    rmse = np.sqrt(mean_squared_error(actual, fitted))
    mape = np.mean(np.abs((np.array(actual) - np.array(fitted)) / np.array(actual))) * 100
    return {'MAE': round(mae,2), 'RMSE': round(rmse,2), 'MAPE': round(mape,2)}

# ── MAIN FORECAST RUNNER ─────────────────────────────────────────────────
def run_forecasts(horizon=5):
    df = build_series()
    results = {}
    future_years = list(range(2024, 2024+horizon))

    for col, label, use_hw in [
        ('inflation', 'Inflation Rate (%)', True),
        ('fx_usd', 'USD/GHS Exchange Rate', True),
        ('gdp_growth', 'GDP Growth Rate (%)', False),
        ('policy_rate', 'Policy Rate (%)', False),
    ]:
        series = df[col].values
        years  = df['year'].tolist()

        if use_hw:
            fcast, fitted = fit_holtwinters(series, horizon)
            model_name = 'Holt-Winters Exponential Smoothing'
        else:
            fcast, fitted = fit_poly_trend(years, series, horizon)
            model_name = 'Polynomial Trend (degree=2)'

        m = metrics(series, fitted)

        # Confidence intervals (±1.5 * RMSE for simplicity)
        ci = float(m['RMSE']) * 1.5
        results[col] = {
            'label': label,
            'model': model_name,
            'historical_years': years,
            'historical_values': [round(float(v),2) for v in series],
            'fitted_values': [round(float(v),2) for v in fitted],
            'forecast_years': future_years,
            'forecast_values': [round(float(v),2) for v in fcast],
            'ci_upper': [round(float(v)+ci,2) for v in fcast],
            'ci_lower': [round(float(v)-ci,2) for v in fcast],
            'metrics': m,
        }

    # Save to DB
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    rows = []
    for col, res in results.items():
        for i, yr in enumerate(res['forecast_years']):
            rows.append({'indicator': col, 'year': yr,
                         'forecast': res['forecast_values'][i],
                         'ci_upper': res['ci_upper'][i],
                         'ci_lower': res['ci_lower'][i],
                         'model': res['model'],
                         'mae': res['metrics']['MAE'],
                         'rmse': res['metrics']['RMSE'],
                         'mape': res['metrics']['MAPE']})
    pd.DataFrame(rows).to_sql('forecasts', conn, if_exists='replace', index=False)
    df.to_sql('historical', conn, if_exists='replace', index=False)
    conn.close()

    return results

if __name__ == '__main__':
    results = run_forecasts(horizon=5)
    for col, res in results.items():
        print(f"\n{res['label']} [{res['model']}]")
        print(f"  Metrics: MAE={res['metrics']['MAE']}  RMSE={res['metrics']['RMSE']}  MAPE={res['metrics']['MAPE']}%")
        print("  Forecast:")
        for yr, val, lo, hi in zip(res['forecast_years'], res['forecast_values'], res['ci_lower'], res['ci_upper']):
            print(f"    {yr}: {val:6.2f}  (CI: {lo:.2f} – {hi:.2f})")
