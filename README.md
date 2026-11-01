# 📈 Market Anomaly Detector & Crash Forecasting Engine

An end-to-end machine learning system for detecting anomalous market behaviour and forecasting periods of high financial instability — before they become crashes.

Combines **Time Series Forecasting (LSTM)**, **Anomaly Detection (Isolation Forest)**, and **Gradient Boosting (XGBoost)** with a full backtesting framework, SHAP explainability, and a live interactive dashboard.

---

## 🚀 Live Demo
👉 **[Launch the App](https://your-streamlit-link-here)**

---

## 🎯 Problem Statement

Financial market crashes cause widespread economic harm, yet most retail and institutional investors react *after* the damage is done. This system aims to:

- **Detect** anomalous market regimes using unsupervised learning
- **Forecast** volatility spikes and drawdown risk using LSTMs
- **Classify** high-risk vs stable periods using XGBoost with engineered technical indicators
- **Backtest** a risk-based trading signal on historical data
- **Explain** every prediction using SHAP so the model is never a black box

---

## 📁 Project Structure

```
market-anomaly-detector/
├── data/
│   ├── raw/                        # Raw OHLCV data from yfinance
│   └── processed/                  # Engineered features & labels
├── src/
│   ├── data/
│   │   ├── fetch_data.py           # Live market data ingestion (yfinance)
│   │   └── preprocess.py           # Cleaning, normalisation, labelling
│   ├── features/
│   │   └── technical_indicators.py # RSI, MACD, Bollinger Bands, VIX proxy, etc.
│   ├── models/
│   │   ├── lstm_model.py           # PyTorch LSTM for volatility forecasting
│   │   ├── anomaly_detector.py     # Isolation Forest anomaly detection
│   │   ├── xgb_classifier.py       # XGBoost crash risk classifier
│   │   └── evaluate.py             # SHAP, ROC, confusion matrix, metrics
│   ├── optimization/
│   │   └── hyperparameter_opt.py   # Genetic Algorithm + Optuna HPO
│   └── backtesting/
│       └── backtest.py             # Signal backtesting & performance metrics
├── app/
│   └── streamlit_app.py            # Live interactive dashboard
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modelling.ipynb
├── models/                         # Saved model artefacts
├── plots/                          # Generated charts
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/market-anomaly-detector.git
cd market-anomaly-detector
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Fetch market data
```bash
python src/data/fetch_data.py
```

---

## 🏃 Running the Project

### Full training pipeline
```bash
python src/models/xgb_classifier.py
python src/models/lstm_model.py
python src/models/anomaly_detector.py
```

### Backtest the trading signal
```bash
python src/backtesting/backtest.py
```

### View MLflow experiment tracking
```bash
mlflow ui
```

### Launch the Streamlit dashboard
```bash
streamlit run app/streamlit_app.py
```

### Run hyperparameter optimisation
```bash
python src/optimization/hyperparameter_opt.py
```

---

## 🧠 Models

| Model | Type | Task |
|---|---|---|
| Isolation Forest | Unsupervised | Anomaly detection in return distributions |
| XGBoost | Supervised Classification | Predict high-risk market periods |
| LSTM (PyTorch) | Deep Learning / Time Series | Forecast next-period volatility |

---

## 📊 Technical Indicators Used

- **RSI** — Relative Strength Index (overbought/oversold signal)
- **MACD** — Moving Average Convergence Divergence (momentum)
- **Bollinger Bands** — Volatility-based price channels
- **Rolling Volatility** — 5, 10, 21-day realised volatility
- **Drawdown** — Rolling max drawdown from peak
- **Volume Z-Score** — Unusual trading volume detection
- **VIX Proxy** — Implied volatility approximation from price action
- **Return Skewness & Kurtosis** — Tail risk indicators

---

## 🔁 Backtesting

Implements a rule-based signal: go to cash when the model predicts high risk, stay invested otherwise. Reports:
- Cumulative returns vs. buy-and-hold benchmark
- Sharpe Ratio, Max Drawdown, Win Rate
- Visualised equity curve

---

## 🔬 Hyperparameter Optimisation

Two approaches compared (extending Master's thesis work):
- **Genetic Algorithm** — evolutionary search over the hyperparameter space
- **Optuna (TPE)** — probabilistic Bayesian optimisation

---

## 📦 Docker

```bash
docker build -t market-anomaly-detector .
docker run -p 8501:8501 market-anomaly-detector
```

---

## 📚 Data Source

Live market data via [yfinance](https://github.com/ranaroussi/yfinance) — S&P 500 (^GSPC), VIX (^VIX), and individual equities.

---

## 👤 Author

**Ebrahim Kashif Jahangiri**  
MSc Data Science for Public Policy — Cornell University  
MEng Electrical Engineering with Management — Imperial College London  
📧 Ebrahim.KJahangiri@Gmail.com
