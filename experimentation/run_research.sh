#!/bin/bash

# Research Training Runner
# Runs the python training script in the background and logs output.

# 1. Activate Virtual Environment (if it exists)
if [ -d "venv" ]; then
    echo "Activating venv..."
    source venv/bin/activate
fi

# 2. Check for GPU
echo "Checking for NVIDIA GPU..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "Warning: nvidia-smi not found. Training might be slow on CPU."
fi

# 3. Create output directories if they don't exist
mkdir -p outputs/models
mkdir -p outputs/figures

# 4. Run Training in Background
echo "Starting Research Training Pipeline..."
echo "Logs will be written to research_training.log"

nohup python train_research_model.py > research_training.log 2>&1 &

PID=$!
echo "Training started with PID: $PID"
echo "You can leave the server now."
echo "To check progress later, use: tail -f research_training.log"
