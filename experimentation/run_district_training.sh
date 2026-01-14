#!/bin/bash
# District Model Training Runner

cd /home/mohak.gupta.22cse/-AADHAAR-PULSE-SYSTEM---UIDAI-HACK

echo "Starting District Model Training..."
echo "Log file: district_training.log"
echo "=================================="

./venv/bin/python -u train_district_model.py 2>&1 | tee -a district_training_console.log

echo "=================================="
echo "Training completed or failed. Check logs."
echo "Press Enter to close..."
read
