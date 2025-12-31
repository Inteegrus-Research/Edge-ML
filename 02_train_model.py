#!/usr/bin/env python3
"""
02_train_model.py
The Hybrid ML Stack: Forecasting & Anomaly Detection.
Outputs UNIVERSAL ONNX ARTIFACTS for Edge Deployment.
"""
import pandas as pd
import numpy as np
import pickle
import lightgbm as lgb
import torch
import torch.nn as nn
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType

# --- 1. DEFINING THE AUTOENCODER ARCHITECTURE ---
class Autoencoder(nn.Module):
    def __init__(self, input_dim=6):
        super().__init__()
        # Encoder: Compresses the data "knowledge"
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 4),
            nn.ReLU(),
            nn.Linear(4, 3) # Latent Space
        )
        # Decoder: Tries to reconstruct the original data
        self.decoder = nn.Sequential(
            nn.Linear(3, 4),
            nn.ReLU(),
            nn.Linear(4, input_dim)
        )
    
    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

def train_and_export():
    print("Loading synthetic data...")
    df = pd.read_csv("synthetic_data.csv")
    
    # --- PART A: FORECASTING MODEL (LightGBM) ---
    print("Training LightGBM Forecaster...")
    
    # Input Features for Forecasting
    features = ['outdoor_temp', 'humidity', 'occupancy', 'production_state', 'energy_price']
    X = df[features]
    y = df['indoor_temp'].shift(-4).fillna(24.0) # Target: Temp 1 hour later
    
    # LightGBM Regressor
    lgbm = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
    lgbm.fit(X, y)
    
    # EXPORT LIGHTGBM TO ONNX
    print("Exporting LightGBM to ONNX...")
    initial_types = [('input', FloatTensorType([None, len(features)]))]
    onnx_lgbm = onnxmltools.convert_lightgbm(lgbm, initial_types=initial_types)
    onnxmltools.utils.save_model(onnx_lgbm, "edge_forecast_model.onnx")
    
    # --- PART B: ANOMALY DETECTION (Autoencoder) ---
    print("Training Autoencoder for Anomaly Detection...")
    
    # Features to monitor
    ae_cols = ['indoor_temp', 'power', 'outdoor_temp', 'humidity', 'production_state', 'occupancy']
    data_tensor = torch.tensor(df[ae_cols].values, dtype=torch.float32)
    
    # Normalize Data (Critical for Neural Networks)
    mean = data_tensor.mean(0)
    std = data_tensor.std(0)
    data_norm = (data_tensor - mean) / std
    
    # Train Loop
    model = Autoencoder(input_dim=len(ae_cols))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(50):
        optimizer.zero_grad()
        output = model(data_norm)
        loss = criterion(output, data_norm)
        loss.backward()
        optimizer.step()
        
    # EXPORT PYTORCH TO ONNX
    print("Exporting Autoencoder to ONNX...")
    model.eval()
    dummy_input = torch.randn(1, len(ae_cols)) # Dummy input for tracing
    
    torch.onnx.export(
        model,                      
        dummy_input,                
        "edge_anomaly_model.onnx",  
        export_params=True,         
        opset_version=11,           
        do_constant_folding=True,   
        input_names=['input'],      
        output_names=['output'],    
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    
    # Save scalers (Needed for inference in Step 03)
    with open("scalers.pkl", "wb") as f: 
        pickle.dump({'mean': mean.numpy(), 'std': std.numpy()}, f)
    
    print("-" * 40)
    print("SUCCESS: Full Stack Exported.")
    print("1. Control Policy:   edge_forecast_model.onnx")
    print("2. Safety Monitor:   edge_anomaly_model.onnx")
    print("-" * 40)

if __name__ == "__main__":
    train_and_export()