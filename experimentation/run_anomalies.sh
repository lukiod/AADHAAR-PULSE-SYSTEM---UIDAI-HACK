#!/bin/bash

# GAT & NB-CUSUM Training Runner
# Runs the anomaly detection models in the background.

if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "Starting GAT (Deep Learning) Model Training..."
# Run GAT in background
nohup ./venv/bin/python train_gat_model.py > gat_training.log 2>&1 &
GAT_PID=$!
echo "GAT training started with PID: $GAT_PID"

echo "Starting NB-CUSUM (Statistical) Analysis..."
# Run CUSUM in background
nohup ./venv/bin/python run_nb_cusum.py > nb_cusum_analysis.log 2>&1 &
CUSUM_PID=$!
echo "NB-CUSUM analysis started with PID: $CUSUM_PID"

echo "Monitor progress with:"
echo "tail -f gat_training.log"
echo "tail -f nb_cusum_analysis.log"
