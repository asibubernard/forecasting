# 📈 Ghana Macroeconomic Forecasting Dashboard

A time-series forecasting application that predicts Ghana's key macroeconomic indicators (Inflation, Exchange Rate, GDP Growth, Policy Rate) using **Holt-Winters Exponential Smoothing** and **Polynomial Trend** models, with an interactive Flask dashboard showing forecasts, confidence intervals, and model performance metrics.

**Live Demo:** [your-app.onrender.com](#) &nbsp;|&nbsp; **Portfolio:** [linkedin.com/in/asibubernard](https://linkedin.com/in/asibubernard)

---

## 🔮 What It Forecasts

| Indicator | Model | Horizon |
|-----------|-------|---------|
| Headline Inflation (%) | Holt-Winters Exponential Smoothing | 3–7 years |
| USD/GHS Exchange Rate | Holt-Winters Exponential Smoothing | 3–7 years |
| GDP Growth Rate (%) | Polynomial Trend (degree=2) | 3–7 years |
| Policy Rate (%) | Polynomial Trend (degree=2) | 3–7 years |

## 📊 Dashboard Features

- **4 KPI cards** — first-year forecast with trend direction and accuracy badge
- **4 interactive charts** — historical data + model fit + forecast + confidence intervals
- **Model performance table** — MAE, RMSE, MAPE for each indicator
- **Adjustable horizon** — 3, 5, or 7 year forecasts on demand
- **Confidence intervals** — ±1.5×RMSE bands around each forecast

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Forecasting | Statsmodels (Holt-Winters / SARIMAX) |
| Regression | Scikit-learn (Polynomial Features + LinearRegression) |
| Metrics | Scikit-learn (MAE, RMSE, MAPE) |
| Data | Pandas · NumPy |
| Backend | Python · Flask · SQLite |
| Visualisation | Plotly.js |
| Deployment | Render / Railway |

## 🚀 Run Locally

```bash
git clone https://github.com/asibubernard/ghana-macro-forecasting
cd ghana-macro-forecasting
pip install -r requirements.txt

# Run forecast model standalone
python models/forecast_model.py

# Launch web dashboard
python app.py   # → http://localhost:5002
```

## 📂 Project Structure

```
project3-forecasting/
├── app.py                        # Flask app & API routes
├── requirements.txt
├── models/
│   └── forecast_model.py         # Holt-Winters + Polynomial models
├── data/
│   └── forecast.db               # SQLite (generated on first run)
└── templates/
    └── index.html                # Interactive Plotly dashboard
```

## 📐 Model Notes

**Holt-Winters** is well-suited for Ghana's inflation and FX series because both exhibit strong trend components with structural breaks (e.g. 2022 crisis). The damped trend variant prevents over-optimistic long-run projections.

**Polynomial regression** is applied to GDP growth and policy rate, which show smoother cyclical behaviour amenable to trend decomposition.

Model accuracy is evaluated using:
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error  
- **MAPE** — Mean Absolute Percentage Error (< 10% = High Accuracy)

## 📈 Data Sources

Based on Bank of Ghana Statistical Bulletins and World Bank Ghana indicators (2000–2023).

- [Bank of Ghana Statistical Database](https://www.bog.gov.gh/economic-data/)
- [World Bank Open Data — Ghana](https://data.worldbank.org/country/ghana)

---

*Built as part of a Data Analytics portfolio targeting financial sector roles in Ghana.*
