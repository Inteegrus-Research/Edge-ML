#!/bin/bash
# 04_mlops_pipeline.sh
# Automates the full lifecycle: Data Gen -> Training -> Validation

echo "============================================="
echo "   EDGE-CENTRIC MLOPS PIPELINE STARTED       "
echo "============================================="

# 1. Data Generation
echo "[Step 1] Generating Synthetic Telemetry..."
python 01_environment.py

# 2. Training & Export
echo "[Step 2] Training Hybrid ML Stack & Exporting ONNX..."
python 02_train_model.py

# 3. Simulation & Validation
echo "[Step 3] Running Hardware-in-Loop Simulation (3 Profiles)..."
python 03_edge_simulation.py

echo "============================================="
echo "   PIPELINE COMPLETE. ARTIFACTS READY.       "
echo "============================================="
