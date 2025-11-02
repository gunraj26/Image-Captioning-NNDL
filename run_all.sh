#!/bin/bash
# Run both Part 2 (RNN) and Part 3 (Transformer) training and evaluation

set -e

echo "========================================="
echo "Starting Full Training Pipeline"
echo "========================================="
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Part 2: RNN Training
echo "========================================="
echo "PART 2: RNN Training"
echo "========================================="
echo ""
cd part2_rnn

if [ ! -d "venv" ]; then
    echo "Setting up Python environment for Part 2..."
    python3 -m venv venv
    source venv/bin/activate
    pip install -q --upgrade pip
    pip install -q -r requirements.txt
    python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('wordnet', quiet=True)" || true
else
    source venv/bin/activate
fi

echo "Starting Part 2 training..."
echo "This will take approximately 2-4 hours"
python train.py --data_dir ../data --save_dir runs --batch_size 64 --epochs 20 --seed 42 --lr 1e-3

echo ""
echo "========================================="
echo "PART 2: RNN Evaluation"
echo "========================================="
python eval.py --data_dir ../data --checkpoint checkpoints/best_rnn.pt --save_dir runs --beam 5 --out runs/eval/val_metrics.json

echo ""
echo "✓ Part 2 (RNN) completed!"
echo "Checkpoints: part2_rnn/checkpoints/best_rnn.pt"
echo "Metrics: part2_rnn/runs/eval/val_metrics.json"
echo ""

deactivate

# Part 3: Transformer Training
echo "========================================="
echo "PART 3: Transformer Training"
echo "========================================="
echo ""
cd ../part3_transformer

if [ ! -d "venv" ]; then
    echo "Setting up Python environment for Part 3..."
    python3 -m venv venv
    source venv/bin/activate
    pip install -q --upgrade pip
    pip install -q -r requirements.txt
    python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('wordnet', quiet=True)" || true
else
    source venv/bin/activate
fi

echo "Starting Part 3 training..."
echo "This will take approximately 3-6 hours"
python train.py --data_dir ../data --save_dir runs --batch_size 32 --epochs 20 --seed 42 --lr 5e-4 --warmup_steps 4000

echo ""
echo "========================================="
echo "PART 3: Transformer Evaluation"
echo "========================================="
python eval.py --data_dir ../data --checkpoint checkpoints/best_transformer.pt --save_dir runs --beam 5 --out runs/eval/val_metrics.json

echo ""
echo "✓ Part 3 (Transformer) completed!"
echo "Checkpoints: part3_transformer/checkpoints/best_transformer.pt"
echo "Metrics: part3_transformer/runs/eval/val_metrics.json"
echo ""

deactivate

echo ""
echo "========================================="
echo "ALL DONE!"
echo "========================================="
echo ""
echo "Results:"
echo "  - Part 2 RNN: aakash_23/part2_rnn/checkpoints/best_rnn.pt"
echo "  - Part 3 Transformer: aakash_23/part3_transformer/checkpoints/best_transformer.pt"
echo ""
echo "Evaluation metrics:"
echo "  - Part 2: aakash_23/part2_rnn/runs/eval/val_metrics.json"
echo "  - Part 3: aakash_23/part3_transformer/runs/eval/val_metrics.json"
echo ""

