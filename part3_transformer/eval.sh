#!/bin/bash
# Evaluation script for Transformer captioner

set -e

echo "Evaluating model..."

# Activate virtual environment
source venv/bin/activate

python eval.py --data_dir ../data --checkpoint checkpoints/best_transformer.pt --save_dir runs --batch_size 32 --beam 5 --out runs/eval/val_metrics.json

echo "Evaluation completed!"
echo "Metrics saved to 'runs/eval/val_metrics.json'"

