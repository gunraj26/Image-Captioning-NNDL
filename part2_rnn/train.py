"""
Training script for RNN captioner.
"""
import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.rnn_decoder import RNNDecoder
from utils.text import Vocabulary
from utils.data import load_features, load_captions, split_data, CaptionDataset, collate_fn, create_dataloaders
from utils.train_utils import (
    EarlyStopping, TrainingHistory, train_epoch, validate_epoch,
    save_checkpoint
)
from utils.metrics import compute_all_metrics
from utils.decoding import decode_batch
from utils.viz import save_sample_predictions


class LabelSmoothingLoss(nn.Module):
    """Label smoothing cross-entropy loss."""
    
    def __init__(self, vocab_size: int, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
        self.vocab_size = vocab_size
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = nn.functional.log_softmax(pred, dim=-1)
        true_dist = torch.zeros_like(log_probs)
        true_dist.fill_(self.smoothing / (self.vocab_size - 1))
        true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return -torch.sum(true_dist * log_probs, dim=-1).mean()


def main(args):
    print("=" * 60)
    print("PART 2: RNN + Attention Training")
    print("=" * 60)
    
    # Setup - use CPU only
    device = torch.device('cpu')
    print(f"Using device: {device}")
    torch.manual_seed(args.seed)
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    features_path = os.path.join(args.data_dir, 'features.pkl')
    csv_path = os.path.join(args.data_dir, 'results.csv')
    
    features = load_features(features_path)
    captions = load_captions(csv_path)
    
    print(f"Loaded {len(features)} images")
    
    # Build vocabulary from training captions only
    print("Building vocabulary...")
    train_ids, val_ids = split_data(captions, train_ratio=0.8, seed=args.seed)
    train_captions = []
    for img_id in train_ids:
        train_captions.extend(captions[img_id])
    
    vocab = Vocabulary(vocab_size=15000)
    vocab.build(train_captions)
    
    # Save vocabulary
    vocab_path = os.path.join(args.save_dir, 'vocab.json')
    vocab.save(vocab_path)
    print(f"Vocabulary size: {len(vocab.word2idx)}")
    print(f"Max caption length: 30")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    
    # Split data
    train_ids, val_ids = split_data(captions, train_ratio=0.8, seed=args.seed)
    print(f"Train images: {len(train_ids)}")
    print(f"Val images: {len(val_ids)}")
    
    # Create datasets
    train_dataset = CaptionDataset(features, captions, vocab, max_length=30, image_ids=train_ids, augment=True)
    val_dataset = CaptionDataset(features, captions, vocab, max_length=30, image_ids=val_ids, augment=True)
    
    # Sample smaller validation set for evaluation during training (for speed)
    val_ids_small = val_ids[:1000]
    val_dataset_small = CaptionDataset(features, captions, vocab, max_length=30, image_ids=val_ids_small, augment=True)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    val_loader_small = DataLoader(val_dataset_small, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    
    # Create model
    print("\nCreating RNN + Attention model...")
    model = RNNDecoder(
        vocab_size=len(vocab.word2idx),
        embedding_dim=512,
        hidden_dim=512,
        num_layers=2,
        feature_size=4096,
        dropout=0.3
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = LabelSmoothingLoss(len(vocab.word2idx), smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # History and early stopping
    history = TrainingHistory(os.path.join(args.save_dir, 'history.json'))
    early_stopping = EarlyStopping(patience=4, metric='cider', mode='max')
    
    # Training loop
    print("\nStarting training...")
    best_cider = 0.0
    use_mixed_precision = torch.cuda.is_available()
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Scheduled teacher forcing
        teacher_forcing_ratio = max(0.75, 1.0 - epoch / 10)
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device,
            teacher_forcing_ratio=teacher_forcing_ratio,
            clip_grad_norm=5.0,
            use_mixed_precision=use_mixed_precision
        )
        
        # Validate (loss)
        val_loss = validate_epoch(model, val_loader_small, criterion, device)
        
        # Compute metrics on small validation set
        print("Computing validation metrics...")
        model.eval()
        
        # Sample 10 batches from validation
        val_batches = list(val_loader_small)[:10]
        
        # -------------------- GREEDY DECODE WITH PROGRESS --------------------
        if args.val_progress:
            val_iter_greedy = tqdm(val_batches, desc="Decoding val (greedy)", leave=args.val_progress_leave)
        else:
            val_iter_greedy = val_batches
        
        pred_texts_greedy = []
        ref_texts = []
        
        with torch.no_grad():
            for batch in val_iter_greedy:
                features_batch = batch['feature'].to(device)
                
                # Greedy decode
                pred_seqs_greedy = decode_batch(model, features_batch, vocab, method='greedy', max_length=30, device=device)
                
                # Decode to text
                for seq in pred_seqs_greedy:
                    pred_texts_greedy.append(vocab.decode(seq))
                
                # Reference texts
                for caption in batch['caption']:
                    ref_texts.append(vocab.decode(caption.tolist()))
        
        # -------------------- BEAM DECODE WITH PROGRESS --------------------
        if args.val_progress:
            val_iter_beam = tqdm(val_batches, desc="Decoding val (beam=5)", leave=args.val_progress_leave)
        else:
            val_iter_beam = val_batches
        
        pred_texts_beam = []
        
        with torch.no_grad():
            for batch in val_iter_beam:
                features_batch = batch['feature'].to(device)
                
                # Beam decode
                pred_seqs_beam = decode_batch(model, features_batch, vocab, method='beam', beam_size=5, length_penalty=0.7, max_length=30, device=device)
                
                # Decode to text
                for seq in pred_seqs_beam:
                    pred_texts_beam.append(vocab.decode(seq))
        
        # -------------------- COMPUTE METRICS --------------------
        print("Scoring (BLEU/METEOR/CIDEr) on greedy outputs...")
        metrics_greedy = compute_all_metrics(pred_texts_greedy[:len(ref_texts)], ref_texts[:len(pred_texts_greedy)])
        
        print("Scoring (BLEU/METEOR/CIDEr) on beam outputs...")
        metrics_beam = compute_all_metrics(pred_texts_beam[:len(ref_texts)], ref_texts[:len(pred_texts_beam)])
        
        cider_beam = metrics_beam.get('cider', 0.0)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        print(f"CIDEr (Beam): {cider_beam:.4f}")
        
        # Update history
        history.update(epoch, train_loss, val_loss, {
            'val_cider_greedy': metrics_greedy.get('cider', 0.0),
            'val_cider_beam': cider_beam,
            'val_bleu4_greedy': metrics_greedy.get('bleu_4', 0.0),
            'val_bleu4_beam': metrics_beam.get('bleu_4', 0.0)
        })
        
        # Save checkpoint
        checkpoint_path = 'checkpoints/best_rnn.pt'
        if cider_beam > best_cider:
            best_cider = cider_beam
            save_checkpoint(model, optimizer, epoch, {
                'val_cider': cider_beam,
                'val_loss': val_loss,
                'metrics_greedy': metrics_greedy,
                'metrics_beam': metrics_beam
            }, checkpoint_path)
            print(f"✓ Saved checkpoint (CIDEr: {cider_beam:.4f})")
        
        # Early stopping
        if early_stopping(cider_beam, checkpoint_path):
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Save history and plots
    history.save()
    history.plot()
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Best CIDEr: {best_cider:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train RNN captioner')
    parser.add_argument('--data_dir', type=str, default='../data', help='Data directory')
    parser.add_argument('--save_dir', type=str, default='runs', help='Save directory')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--val_progress', action='store_true', default=True, help='Show progress bar during validation decoding')
    parser.add_argument('--val_progress_leave', action='store_true', default=False, help='Leave progress bar on screen after completion')
    
    args = parser.parse_args()
    main(args)

