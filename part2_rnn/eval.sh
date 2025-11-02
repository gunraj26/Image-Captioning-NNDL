#!/bin/bash
# Evaluation script for RNN captioner

set -e

echo "Evaluating model..."

# Activate virtual environment
source venv/bin/activate

python eval.py --data_dir ../data --checkpoint checkpoints/best_rnn.pt --save_dir runs --batch_size 64 --beam 5 --out runs/eval/val_metrics.json

echo "Evaluation completed!"
echo "Metrics saved to 'runs/eval/val_metrics.json'"

