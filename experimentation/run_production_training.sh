#!/bin/bash
# Production Training Runner
# This script handles environment activation and execution of the tuning pipeline.

# Ensure we are in the project root
cd "$(dirname "$0")"

# Path to virtual environment python
# We prefer the venv python if it exists
if [ -f "./venv/bin/python" ]; then
    PYTHON_EXEC="./venv/bin/python"
elif [ -f "./venv/bin/python3" ]; then
    PYTHON_EXEC="./venv/bin/python3"
else
    # Fallback to system python3
    PYTHON_EXEC="python3"
    echo "Warning: venv not found, using system $PYTHON_EXEC"
fi

echo "=================================================="
echo "   AADHAAR PULSE - PRODUCTION TRAINING PIPELINE   "
echo "=================================================="
echo "Date: $(date)"
echo "Using Python: $PYTHON_EXEC"

# Run the training script
# We use unbuffered output (-u) to see logs in real-time
$PYTHON_EXEC -u train_production_model.py

exit_code=$?

if [ $exit_code -eq 0 ]; then
    echo "=================================================="
    echo "   SUCCESS: Training and Tuning Completed"
    echo "=================================================="
else
    echo "=================================================="
    echo "   FAILURE: Process exited with code $exit_code"
    echo "=================================================="
fi
