# Part 2: RNN with Attention Image Captioning

This folder contains the implementation for Part 2 of the assignment: an LSTM-based image captioning model with additive attention.

## Model Architecture

- **Image Encoder**: VGG16 features (4096-dim) projected to 512-dim
- **Attention**: Additive attention mechanism over visual tokens
- **Decoder**: 2-layer LSTM with hidden dimension 512
- **Loss**: Cross-entropy with label smoothing (ε=0.1)
- **Training**: Adam optimizer with learning rate 1e-3

## Setup

1. Install dependencies:
```bash
bash train.sh  # This will set up the environment and start training
```

Or manually:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Training

Run training:
```bash
bash train.sh
```

Or directly:
```bash
python train.py --data_dir ../data --save_dir runs --batch_size 64 --epochs 20 --seed 42 --lr 1e-3
```

Training will:
- Build vocabulary from training captions only
- Train with early stopping based on CIDEr score
- Save best model to `checkpoints/best_rnn.pt`
- Save training history to `runs/history.json`
- Generate plots in `runs/plots/`

## Evaluation

Run evaluation:
```bash
bash eval.sh
```

Or directly:
```bash
python eval.py --data_dir ../data --checkpoint checkpoints/best_rnn.pt --save_dir runs --beam 5 --out runs/eval/val_metrics.json
```

This will:
- Load the best model
- Evaluate on the full validation set
- Compute BLEU-1..4, METEOR, CIDEr (both greedy and beam)
- Save metrics to `runs/eval/val_metrics.json`

## Directory Structure

```
part2_rnn/
├── models/
│   └── rnn_decoder.py      # RNN model with attention
├── utils/
│   ├── text.py             # Vocabulary and text processing
│   ├── data.py             # Data loading and preprocessing
│   ├── decoding.py         # Greedy and beam search
│   ├── metrics.py          # BLEU, METEOR, CIDEr
│   ├── train_utils.py      # Training utilities
│   └── viz.py              # Visualization
├── train.py                # Training script
├── eval.py                 # Evaluation script
├── train.sh                # Training shell script
├── eval.sh                 # Evaluation shell script
└── requirements.txt        # Dependencies
```

## Output Files

After running training and evaluation:
- `checkpoints/best_rnn.pt` - Best model checkpoint
- `runs/history.json` - Training history
- `runs/plots/loss_curve.png` - Loss curves
- `runs/plots/cider_curve.png` - CIDEr scores
- `runs/eval/val_metrics.json` - Validation metrics

