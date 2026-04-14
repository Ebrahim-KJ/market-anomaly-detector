"""
lstm_model.py
-------------
PyTorch LSTM for forecasting next-period realised volatility.
This is the time-series forecasting component of the project.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import joblib
import mlflow

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.data.fetch_data import load_sp500
from src.data.preprocess import full_preprocess_pipeline
from src.features.technical_indicators import build_all_features

MODELS_DIR   = os.path.join(os.path.dirname(__file__), "../../models")
PLOTS_DIR    = os.path.join(os.path.dirname(__file__), "../../plots")
RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)

# Sequence length: look back 60 trading days (~3 months)
SEQ_LEN     = 60
BATCH_SIZE  = 32
EPOCHS      = 50
LR          = 1e-3
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
DROPOUT     = 0.2

# Feature used as input; target is next-day 21d volatility
INPUT_FEATURES = ["log_return", "vol_5d", "vol_21d", "rsi_14", "macd",
                   "bb_width", "drawdown", "skewness", "kurtosis"]
TARGET         = "vol_21d"


# ─────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────

class LSTMVolatilityForecaster(nn.Module):
    """
    Stacked LSTM for next-period volatility forecasting.
    Input:  (batch, seq_len, n_features)
    Output: (batch, 1) — predicted 21-day volatility
    """

    def __init__(self, input_size: int, hidden_size: int = HIDDEN_SIZE,
                 num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out    = self.dropout(out[:, -1, :])   # Take last timestep
        return self.fc(out).squeeze(-1)


# ─────────────────────────────────────────────
# DATA PREPARATION
# ─────────────────────────────────────────────

def make_sequences(data: np.ndarray, targets: np.ndarray, seq_len: int):
    """Convert time series into overlapping sequences for LSTM."""
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i: i + seq_len])
        y.append(targets[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def prepare_data(df):
    """Scale features and build sequence tensors."""
    from sklearn.preprocessing import MinMaxScaler

    # Only use rows with all required features
    available = [f for f in INPUT_FEATURES if f in df.columns]
    df_model  = df[available + [TARGET]].dropna()

    # Scale
    scaler     = MinMaxScaler()
    scaled     = scaler.fit_transform(df_model[available])
    target_arr = df_model[TARGET].values

    joblib.dump(scaler, os.path.join(MODELS_DIR, "lstm_scaler.joblib"))
    joblib.dump(available, os.path.join(MODELS_DIR, "lstm_features.joblib"))

    # Time-aware split (80/10/10)
    n = len(scaled)
    train_end = int(n * 0.8)
    val_end   = int(n * 0.9)

    X_all, y_all = make_sequences(scaled, target_arr, SEQ_LEN)

    X_train = torch.tensor(X_all[:train_end])
    y_train = torch.tensor(y_all[:train_end])
    X_val   = torch.tensor(X_all[train_end:val_end])
    y_val   = torch.tensor(y_all[train_end:val_end])
    X_test  = torch.tensor(X_all[val_end:])
    y_test  = torch.tensor(y_all[val_end:])

    return (X_train, y_train, X_val, y_val, X_test, y_test), len(available)


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            pred       = model(X_batch)
            total_loss += criterion(pred, y_batch).item()
    return total_loss / len(loader)


def run_lstm_training():
    """Full LSTM training pipeline."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    print("📥 Loading data...")
    df_raw      = load_sp500()
    df_processed = full_preprocess_pipeline(df_raw)
    df_featured  = build_all_features(df_processed)

    splits, n_features = prepare_data(df_featured)
    X_train, y_train, X_val, y_val, X_test, y_test = splits

    train_loader = DataLoader(TensorDataset(X_train, y_train),
                               batch_size=BATCH_SIZE, shuffle=False)
    val_loader   = DataLoader(TensorDataset(X_val, y_val),
                               batch_size=BATCH_SIZE)

    model     = LSTMVolatilityForecaster(input_size=n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

    mlflow.set_experiment("market-anomaly-lstm")
    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    print(f"\n🚀 Training LSTM ({EPOCHS} epochs)...")
    with mlflow.start_run(run_name="lstm_volatility_forecaster"):
        mlflow.log_params({
            "seq_len": SEQ_LEN, "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS, "dropout": DROPOUT,
            "lr": LR, "epochs": EPOCHS
        })

        for epoch in range(EPOCHS):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss   = val_epoch(model, val_loader, criterion, device)
            scheduler.step(val_loss)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(),
                           os.path.join(MODELS_DIR, "lstm_best.pt"))

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:03d}/{EPOCHS} | "
                      f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        mlflow.log_metric("best_val_loss", best_val_loss)

    # Plot training curve
    plt.figure(figsize=(9, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses,   label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("LSTM Training Curve — Volatility Forecaster")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "lstm_training_curve.png"), dpi=150)
    plt.close()

    # Test set predictions
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lstm_best.pt")))
    model.eval()
    with torch.no_grad():
        preds = model(X_test.to(device)).cpu().numpy()
    actuals = y_test.numpy()

    mae  = np.mean(np.abs(preds - actuals))
    rmse = np.sqrt(np.mean((preds - actuals) ** 2))
    print(f"\n📊 Test MAE:  {mae:.6f}")
    print(f"   Test RMSE: {rmse:.6f}")

    # Forecast plot
    plt.figure(figsize=(12, 4))
    plt.plot(actuals[:200], label="Actual Volatility", alpha=0.8)
    plt.plot(preds[:200],   label="LSTM Forecast",     alpha=0.8)
    plt.title("LSTM Volatility Forecast vs Actual (Test Set)")
    plt.xlabel("Trading Days")
    plt.ylabel("Annualised Volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "lstm_forecast.png"), dpi=150)
    plt.close()

    print(f"✅ LSTM trained. Model saved to {MODELS_DIR}/lstm_best.pt")
    print(f"   Plots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    run_lstm_training()
