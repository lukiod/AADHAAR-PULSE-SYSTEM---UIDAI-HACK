#!/bin/bash

# ============================================================================
# Aadhaar Pulse Analytics - Model Training Script
# ============================================================================
# 
# Usage:
#   ./train.sh            # Train all models
#   ./train.sh tft        # Train only TFT forecasting
#   ./train.sh anomaly    # Train only anomaly detection (NB-CUSUM + GAT-AE)
#   ./train.sh migration  # Train only migration detector
#
# ============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  Aadhaar Pulse Analytics - Model Training  ${NC}"
echo -e "${GREEN}============================================${NC}"

# Activate virtual environment
if [ -d "venv" ]; then
    echo -e "${YELLOW}Activating virtual environment...${NC}"
    source venv/bin/activate
else
    echo -e "${RED}Warning: Virtual environment not found. Using system Python.${NC}"
fi

# Create output directories
mkdir -p outputs/models/final
mkdir -p outputs/figures

# Get model to train
MODEL=${1:-all}

echo -e "${YELLOW}Training model(s): ${MODEL}${NC}"
echo -e "${YELLOW}Models will be saved to: outputs/models/final/${NC}"
echo ""

# Run training
python train_all_models.py --model $MODEL --save-dir outputs/models/final

echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  Training Complete!                        ${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
echo "Models saved to: outputs/models/final/"
echo "Logs saved to: training_*.log"
