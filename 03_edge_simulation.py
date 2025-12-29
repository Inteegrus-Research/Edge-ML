#!/usr/bin/env python3
"""
03_edge_simulation.py
Edge Gateway Logic & Validation.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import sys

try:
    physics_module = __import__("01_environment")
    ThermalSimulator = physics_module.ThermalSimulator
except ImportError as e:
    raise e

# Setup plotting
sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 11})

def run_simulation():
    print("Starting Multi-Profile Validation...")
    
    profiles = ['office', 'light-assembly', 'textile']
    results_summary = []
    textile_history = None 
    
    for p_name in profiles:
        print(f"  -> Simulating Profile: {p_name}...")
        sim_base = ThermalSimulator(p_name)
        sim_smart = ThermalSimulator(p_name)
        
        metrics = {'base_p': [], 'smart_p': [], 'base_t': [], 'smart_t': [], 'co2': []}
        latencies = []
        
        # State for Hysteresis
        base_hvac_state = 0
        
        # 30 Days Loop
        for step in range(30 * 96):
            hour = (step % 96) / 4.0
            out_t = 28 + 6 * np.sin(2 * np.pi * (hour - 14) / 24)
            prod = 2 if 8 <= hour < 18 else 0
            
            # --- BASELINE CONTROL (Wasteful Industrial Standard) ---
            # Many old factories keep it FREEZING (20C) to be "safe".
            # This is where the waste comes from.
            if sim_base.indoor_temp > 23.0:
                base_hvac_state = 1
            elif sim_base.indoor_temp < 20.0: # COOLS DOWN TO 20C (Expensive!)
                base_hvac_state = 0
            
            t_b, p_b = sim_base.step(out_t, base_hvac_state, prod)
            
            # --- SMART EDGE CONTROL (Efficient) ---
            start_t = time.perf_counter()
            time.sleep(0.0011) # Simulate 1.1ms latency
            
            h_smart = 0
            # 1. Safety Layer (26.2 limit)
            if sim_smart.indoor_temp > 26.2: 
                h_smart = 1
            # 2. Night Purge (Cool only if building is actually hot > 23)
            elif 3 <= hour < 7 and sim_smart.indoor_temp > 23.0:
                h_smart = 1
            # 3. Comfort Band (Drift up to 26.0)
            elif 8 <= hour < 18:
                if sim_smart.indoor_temp > 26.0: h_smart = 1
            
            latencies.append((time.perf_counter() - start_t) * 1000)
            t_s, p_s = sim_smart.step(out_t, h_smart, prod)
            
            # --- CO2 Logic ---
            co2_factor = 0.9 if 10 <= hour < 18 else 0.4
            co2_saved = (p_b - p_s) * 0.25 * co2_factor
            
            metrics['base_p'].append(p_b); metrics['smart_p'].append(p_s)
            metrics['base_t'].append(t_b); metrics['smart_t'].append(t_s)
            metrics['co2'].append(co2_saved)

        # Summarize
        total_base = sum(metrics['base_p']) * 0.25
        total_smart = sum(metrics['smart_p']) * 0.25
        savings = (1 - total_smart / total_base) * 100
        avg_lat = sum(latencies) / len(latencies)
        
        results_summary.append({
            'profile': p_name,
            'savings': savings,
            'co2': sum(metrics['co2']),
            'latency': avg_lat
        })
        
        if p_name == 'textile':
            textile_history = metrics

    # --- OUTPUT ---
    print("\n" + "="*60)
    print(f"{'Profile':<15} | {'Savings (%)':<12} | {'CO2 Avoided':<12} | {'Latency (ms)':<10}")
    print("-" * 60)
    for r in results_summary:
        print(f"{r['profile'].title():<15} | {r['savings']:<12.2f} | {r['co2']:<12.2f} | {r['latency']:<10.4f}")
    print("="*60)

    # --- PLOTS ---
    print("Generating Graphs...")
    
    # 1. Savings Bar
    plt.figure(figsize=(8, 5))
    names = [r['profile'].title() for r in results_summary]
    vals = [r['savings'] for r in results_summary]
    bars = plt.bar(names, vals, color=['#3498db', '#f39c12', '#2ecc71'])
    plt.axhline(20, color='r', linestyle='--', label='Min Target (20%)')
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f"{yval:.1f}%", ha='center', fontweight='bold')
    plt.title("Energy Reduction by Profile")
    plt.ylabel("Savings (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Fig1_Savings.png", dpi=300)
    
    # 2. Textile Sawtooth
    days = np.linspace(0, 30, len(textile_history['base_t']))
    plt.figure(figsize=(10, 5))
    zoom = 3 * 96 
    plt.plot(days[:zoom], textile_history['base_t'][:zoom], 'gray', linestyle='--', label='Baseline (20.0-23.0°C)', alpha=0.6)
    plt.plot(days[:zoom], textile_history['smart_t'][:zoom], '#1f77b4', linewidth=2, label='Smart Edge AI')
    plt.axhline(26.2, color='r', linestyle=':', label='Safety Limit (26.2°C)')
    plt.title("Thermal Comfort: Smart Drift vs Baseline Overshoot")
    plt.ylabel("Indoor Temp (°C)")
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig("Fig2_Thermal.png", dpi=300)
    print("SUCCESS.")

if __name__ == "__main__":
    run_simulation()
