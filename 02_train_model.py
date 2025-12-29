#!/usr/bin/env python3
"""
02_train_model.py
Hybrid ML Stack: LightGBM (Forecast) + PyTorch Autoencoder (Anomaly).
Abstract Requirement: "combining short-term forecasting... autoencoder-based anomaly detection... exported to ONNX"
"""
import pandas as pd
import numpy as np
import pickle
import lightgbm as lgb
import torch
import torch.nn as nn
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType

# --- 1. Define Autoencoder (Abstract Requirement) ---
class Autoencoder(nn.Module):
    def __init__(self, input_dim=6):
        super().__init__()
        # Compress 6 features -> 3 Latent -> 6 Output
        self.encoder = nn.Sequential(nn.Linear(input_dim, 3), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(3, input_dim))
    
    def forward(self, x):
        return self.decoder(self.encoder(x))

def train_and_export():
    print("Loading data...")
    df = pd.read_csv("synthetic_data.csv")
    
    # --- PART A: LightGBM Forecaster ---
    print("Training LightGBM Forecaster...")
    features = ['outdoor_temp', 'humidity', 'occupancy', 'production_state', 'energy_price']
    X = df[features]
    y = df['indoor_temp'].shift(-4).fillna(24.0) # Forecast 1 hour ahead
    
    lgbm = lgb.LGBMRegressor(n_estimators=100, random_state=42)
    lgbm.fit(X, y)
    
    # Export Forecast Model to ONNX
    initial_types = [('input', FloatTensorType([None, len(features)]))]
    onnx_model = onnxmltools.convert_lightgbm(lgbm, initial_types=initial_types)
    onnxmltools.utils.save_model(onnx_model, "edge_forecast_model.onnx")
    with open("lgbm_forecast_model.pkl", "wb") as f: pickle.dump(lgbm, f)
    
    # --- PART B: PyTorch Autoencoder ---
    print("Training Autoencoder for Anomaly Detection...")
    # Features: Temp, Power, Outdoor, Humidity, Prod, Occ
    ae_cols = ['indoor_temp', 'power', 'outdoor_temp', 'humidity', 'production_state', 'occupancy']
    data_tensor = torch.tensor(df[ae_cols].values, dtype=torch.float32)
    
    # Simple Normalization
    mean = data_tensor.mean(0)
    std = data_tensor.std(0)
    data_norm = (data_tensor - mean) / std
    
    model = Autoencoder(input_dim=len(ae_cols))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    for epoch in range(20): # Fast training for pipeline demo
        optimizer.zero_grad()
        output = model(data_norm)
        loss = criterion(output, data_norm)
        loss.backward()
        optimizer.step()
        
    # Save Autoencoder
    torch.save(model, "autoencoder_model.pth")
    # Save scalers for inference
    with open("scalers.pkl", "wb") as f: pickle.dump({'mean': mean, 'std': std}, f)
    
    print("SUCCESS: Hybrid ML Stack Trained & Exported.")
    print(" - Forecast: edge_forecast_model.onnx")
    print(" - Anomaly: autoencoder_model.pth")

if __name__ == "__main__":
    train_and_export()
