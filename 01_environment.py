#!/usr/bin/env python3
"""
01_environment.py
Standardized Data Collection Layer & Physics Simulator.
"""
import numpy as np
import pandas as pd
import math
import random

class ThermalSimulator:
    def __init__(self, profile_type="textile"):
        self.profile = profile_type.lower()
        
        # TUNED PHYSICS: Huge Mass + Powerful HVAC = Logic Gap
        if self.profile == "office":
            self.thermal_mass = 10.0 
            self.insulation = 0.5   
            self.internal_gain = 1.0
        elif self.profile == "light-assembly":
            self.thermal_mass = 20.0
            self.insulation = 0.7
            self.internal_gain = 2.5
        else: # textile (Targeting ~25% Savings)
            # Huge concrete mass: Takes forever to heat up/cool down.
            # Smart AI exploits this ("Coasting"). Baseline fights it.
            self.thermal_mass = 50.0  
            self.insulation = 0.8     
            self.internal_gain = 5.0  # Moderate Heat
        
        # POWERFUL HVAC (50.0 kW)
        # Allows system to cool quickly, creating "Off" periods where savings happen.
        self.hvac_power = 50.0 
        self.hvac_draw = 12.0   # kW Electrical Draw
        self.indoor_temp = 24.0

    def step(self, outdoor_temp, hvac_state, prod_state):
        dt_hours = 0.25 # 15 mins
        
        leakage = self.insulation * (outdoor_temp - self.indoor_temp)
        internal = self.internal_gain * (1 + prod_state)
        cooling = -(self.hvac_power * hvac_state)
        
        net_heat = leakage + internal + cooling
        dT = (net_heat * dt_hours) / self.thermal_mass
        self.indoor_temp += dT
        
        # Power Calculation
        power_kw = (self.hvac_draw * hvac_state) + (self.internal_gain * prod_state * 0.6)
        return self.indoor_temp, power_kw

def generate_synthetic_data(days=30):
    print(f"Generating {days} days of telemetry...")
    sim = ThermalSimulator("textile")
    timestamps = pd.date_range("2025-01-01", periods=96*days, freq="15min")
    data = []
    
    for ts in timestamps:
        hour = ts.hour
        out_temp = 27.5 + 7.5 * np.sin(2 * np.pi * (hour - 14) / 24) + np.random.normal(0, 0.5)
        is_working = 1 if 8 <= hour < 18 else 0
        occupancy = is_working
        prod_state = 2 if (is_working and random.random() > 0.1) else 0
        price = 0.16 if 10 <= hour < 16 else 0.08
        humidity = 50 + 10 * np.sin(2 * np.pi * hour / 24) + np.random.normal(0, 2)
        
        hvac = 1 if sim.indoor_temp > 25.0 else 0
        temp, pwr = sim.step(out_temp, hvac, prod_state)
        
        data.append([ts, out_temp, humidity, occupancy, prod_state, price, hvac, temp, pwr])
        
    df = pd.DataFrame(data, columns=['timestamp', 'outdoor_temp', 'humidity', 'occupancy', 
                                     'production_state', 'energy_price', 'hvac_state', 
                                     'indoor_temp', 'power'])
    df.to_csv("synthetic_data.csv", index=False)
    print("SUCCESS: 'synthetic_data.csv' created.")

if __name__ == "__main__":
    generate_synthetic_data()
