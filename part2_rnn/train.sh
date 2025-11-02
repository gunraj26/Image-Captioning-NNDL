#!/bin/bash
# Training script for RNN captioner

set -e

echo "Setting up environment..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('wordnet', quiet=True)"

echo "Starting training..."
python train.py --data_dir ../data --save_dir runs --batch_size 64 --epochs 20 --seed 42 --lr 1e-3

echo "Training completed!"
echo "Check 'checkpoints/best_rnn.pt' for the trained model"
echo "Check 'runs/history.json' for training history"

