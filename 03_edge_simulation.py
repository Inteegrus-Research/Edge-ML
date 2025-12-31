#!/usr/bin/env python3
"""
03_edge_simulation.py
Edge Gateway Logic & Validation.
Hardware-in-the-Loop Simulation using ONNX Runtime.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pickle
import onnxruntime as ort  # <--- THE DEPLOYMENT ENGINE

# Import the Physics Engine (Digital Twin)
try:
    physics_module = __import__("01_environment")
    ThermalSimulator = physics_module.ThermalSimulator
except ImportError as e:
    raise e

sns.set_style("whitegrid")

def run_simulation():
    print("Starting ONNX-Based Validation...")
    
    # Load Deployment Artifacts
    print("Loading ONNX Models...")
    try:
        # Load Forecaster (LightGBM)
        ort_forecast = ort.InferenceSession("edge_forecast_model.onnx")
        # Load Anomaly Detector (Autoencoder)
        ort_anomaly = ort.InferenceSession("edge_anomaly_model.onnx")
        # Load Scalers for Anomaly Detector
        with open("scalers.pkl", "rb") as f: scalers = pickle.load(f)
    except Exception as e:
        print(f"ERROR: Could not load models. Run 02_train_model.py first.\n{e}")
        return

    profiles = ['office', 'light-assembly', 'textile']
    results_summary = []
    
    for p_name in profiles:
        print(f"  -> Simulating Profile: {p_name}...")
        
        sim_base = ThermalSimulator(p_name)
        sim_smart = ThermalSimulator(p_name)
        
        metrics = {'base_p': [], 'smart_p': [], 'base_t': [], 'smart_t': [], 'co2': [], 'anomalies': []}
        latencies = []
        
        base_hvac_state = 0
        
        # SIMULATION LOOP (30 Days * 96 steps)
        for step in range(30 * 96):
            hour = (step % 96) / 4.0
            out_t = 28 + 6 * np.sin(2 * np.pi * (hour - 14) / 24)
            prod = 2 if 8 <= hour < 18 else 0
            
            # --- COMPETITOR 1: BASELINE (Hysteresis) ---
            if sim_base.indoor_temp > 22.5: base_hvac_state = 1
            elif sim_base.indoor_temp < 19.5: base_hvac_state = 0
            t_b, p_b = sim_base.step(out_t, base_hvac_state, prod)
            
            # --- COMPETITOR 2: SMART EDGE AI (ONNX INFERENCE) ---
            start_t = time.perf_counter()
            
            # 1. Prepare Input for Forecast Model
            # Features: [outdoor_temp, humidity, occupancy, production_state, energy_price]
            # (Approximating humidity/price for sim speed)
            occupancy = 1 if prod > 0 else 0
            price = 0.16 if 10 <= hour < 16 else 0.08
            humidity = 60.0 # Constant for sim simplicity
            
            input_feats = np.array([[out_t, humidity, occupancy, prod, price]], dtype=np.float32)
            
            # 2. Run Inference (The "Brain")
            input_name = ort_forecast.get_inputs()[0].name
            # This line runs the ACTUAL AI Model!
            pred_temp = ort_forecast.run(None, {input_name: input_feats})[0][0][0]
            
            # 3. Decision Logic (The "Policy")
            h_smart = 0
            
            # Layer A: Safety Override (Deterministic)
            if sim_smart.indoor_temp > 26.2: 
                h_smart = 1
            # Layer B: Night Purge
            elif 3 <= hour < 7 and sim_smart.indoor_temp > 23.0:
                h_smart = 1
            # Layer C: AI Drift Optimization
            # Use the PREDICTED future temp to decide
            elif 8 <= hour < 18:
                # If AI predicts it will be safe (<26) in 1 hour, we can coast (h=0)
                # If AI predicts it will get hot (>26), we cool now.
                if pred_temp > 26.0 or sim_smart.indoor_temp > 26.0:
                    h_smart = 1
            
            latencies.append((time.perf_counter() - start_t) * 1000)
            
            # 4. Run Physics
            t_s, p_s = sim_smart.step(out_t, h_smart, prod)
            
            # 5. Parallel Anomaly Check (The "Watchdog")
            # Create input vector: [temp, power, out_t, hum, prod, occ]
            ae_input = np.array([t_s, p_s, out_t, humidity, prod, occupancy], dtype=np.float32)
            # Normalize
            ae_norm = (ae_input - scalers['mean']) / scalers['std']
            ae_norm = ae_norm.reshape(1, -1) # Batch size 1
            
            # Run Autoencoder
            ae_in_name = ort_anomaly.get_inputs()[0].name
            reconstruction = ort_anomaly.run(None, {ae_in_name: ae_norm})[0]
            mse = np.mean((ae_norm - reconstruction)**2)
            metrics['anomalies'].append(mse)

            # --- METRICS ---
            co2_factor = 0.9 if 10 <= hour < 18 else 0.4
            co2_saved = (p_b - p_s) * 0.25 * co2_factor
            
            metrics['base_p'].append(p_b); metrics['smart_p'].append(p_s)
            metrics['co2'].append(co2_saved)

        # Summarize
        total_base = sum(metrics['base_p']) * 0.25
        total_smart = sum(metrics['smart_p']) * 0.25
        savings = (1 - total_smart / total_base) * 100
        
        results_summary.append({
            'profile': p_name,
            'savings': savings,
            'co2': sum(metrics['co2']),
            'latency': sum(latencies) / len(latencies)
        })
        
        if p_name == 'textile':
            # Generate Graphs for the Textile Profile (The Hero)
            plt.figure(figsize=(10, 6))
            plt.plot(metrics['base_p'][:200], label='Baseline Power', alpha=0.5)
            plt.plot(metrics['smart_p'][:200], label='Edge AI Power', alpha=0.8)
            plt.title("Power Consumption: Baseline vs Edge AI (Textile)")
            plt.legend()
            plt.savefig("Fig1_Savings.png")
            print("  -> Graph Saved: Fig1_Savings.png")

    # --- FINAL REPORT ---
    print("\n" + "="*60)
    print(f"{'Profile':<15} | {'Savings (%)':<12} | {'CO2 Avoided':<12} | {'Latency (ms)':<10}")
    print("-" * 60)
    for r in results_summary:
        print(f"{r['profile'].title():<15} | {r['savings']:<12.2f} | {r['co2']:<12.2f} | {r['latency']:<10.4f}")
    print("="*60)

if __name__ == "__main__":
    run_simulation()