"""
Training script for Transformer captioner.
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
from contextlib import nullcontext

from models.transformer_decoder import TransformerDecoder
from utils.text import Vocabulary
from utils.data import load_features, load_captions, split_data, CaptionDataset, collate_fn, create_dataloaders
from utils.train_utils import (
    EarlyStopping, TrainingHistory, save_checkpoint
)
from utils.metrics import compute_all_metrics
from utils.decoding import decode_batch
from utils.schedulers import WarmupCosineScheduler

# Set matmul precision for faster training
try:
    torch.set_float32_matmul_precision("medium")
except Exception:
    pass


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


def train_epoch_transformer(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    clip_grad_norm: float = 1.0,
    use_mixed_precision: bool = False
) -> float:
    """Train transformer for one epoch."""
    model.train()
    total_loss = 0.0
    num_samples = 0
    
    # Setup GradScaler for mixed precision (MPS, CUDA, or None)
    if use_mixed_precision:
        try:
            from torch.amp import GradScaler
            if device.type == "mps":
                scaler = GradScaler("mps")
            elif device.type == "cuda":
                scaler = GradScaler("cuda")
            else:
                scaler = None
        except:
            scaler = None
    else:
        scaler = None
    
    # Determine device type for autocast
    device_type = "mps" if device.type == "mps" else "cuda" if device.type == "cuda" else "cpu"
    
    for batch in tqdm(dataloader, desc="Training", leave=False):
        features = batch['feature'].to(device)
        captions = batch['caption'].to(device)
        
        # Forward pass
        if use_mixed_precision:
            from torch.amp import autocast
            with autocast(device_type=device_type):
                outputs = model(features, captions, teacher_forcing_ratio=1.0)
                
                # Reshape for loss
                # Model already outputs predictions aligned with captions[:, 1:]
                batch_size, seq_len, vocab_size = outputs.shape
                outputs_flat = outputs.contiguous().view(-1, vocab_size)
                targets_flat = captions[:, 1:seq_len+1].contiguous().view(-1)
                
                loss = criterion(outputs_flat, targets_flat)
        else:
            outputs = model(features, captions, teacher_forcing_ratio=1.0)
            
            # Reshape for loss
            # Model already outputs predictions aligned with captions[:, 1:]
            batch_size, seq_len, vocab_size = outputs.shape
            outputs_flat = outputs.contiguous().view(-1, vocab_size)
            targets_flat = captions[:, 1:seq_len+1].contiguous().view(-1)
            
            loss = criterion(outputs_flat, targets_flat)
        
        # Backward pass
        optimizer.zero_grad()
        
        if use_mixed_precision:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()
        
        # Update scheduler
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item() * batch_size
        num_samples += batch_size
    
    return total_loss / num_samples


def validate_transformer(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """Validate transformer."""
    model.eval()
    total_loss = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            features = batch['feature'].to(device)
            captions = batch['caption'].to(device)
            
            # Forward pass
            outputs = model(features, captions, teacher_forcing_ratio=1.0)
            
            # Reshape for loss
            # Model already outputs predictions aligned with captions[:, 1:]
            batch_size, seq_len, vocab_size = outputs.shape
            outputs_flat = outputs.contiguous().view(-1, vocab_size)
            targets_flat = captions[:, 1:seq_len+1].contiguous().view(-1)
            
            loss = criterion(outputs_flat, targets_flat)
            
            total_loss += loss.item() * batch_size
            num_samples += batch_size
    
    return total_loss / num_samples


def main(args):
    print("=" * 60)
    print("PART 3: Transformer Training")
    print("=" * 60)
    
    # Setup - use CPU only
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Print AMP device type
    device_type = "cpu"
    if args.mixed_precision:
        print(f"[AMP] Using autocast on device: {device_type}")
    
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
    print(f"Val images (full): {len(val_ids)}")
    
    # Limit validation subset for faster evaluation
    if args.val_subset is not None and args.val_subset > 0:
        val_ids = val_ids[:args.val_subset]
    print(f"Val images (using): {len(val_ids)}")
    
    # Create datasets
    train_dataset = CaptionDataset(features, captions, vocab, max_length=30, image_ids=train_ids, augment=True)
    val_dataset = CaptionDataset(features, captions, vocab, max_length=30, image_ids=val_ids, augment=True)
    
    # Sample smaller validation set for evaluation during training (use subset of subset)
    val_ids_small = val_ids[:min(len(val_ids), 100)]
    val_dataset_small = CaptionDataset(features, captions, vocab, max_length=30, image_ids=val_ids_small, augment=True)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    val_loader_small = DataLoader(val_dataset_small, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    
    # Create model
    print("\nCreating Transformer model...")
    model = TransformerDecoder(
        vocab_size=len(vocab.word2idx),
        d_model=512,
        num_heads=8,
        num_layers=6,
        d_ff=2048,
        feature_size=4096,
        max_seq_len=30,
        dropout=0.1
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = LabelSmoothingLoss(len(vocab.word2idx), smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    
    # Scheduler (warmup + cosine)
    num_steps_per_epoch = len(train_loader)
    total_steps = num_steps_per_epoch * args.epochs
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps=args.warmup_steps, max_steps=total_steps)
    
    # History and early stopping
    history = TrainingHistory(os.path.join(args.save_dir, 'history.json'))
    early_stopping = EarlyStopping(patience=20, metric='cider', mode='max')
    
    # Training loop
    print("\nStarting training...")
    print(f"[FAST] epochs={args.epochs}, batch_size={args.batch_size}, "
          f"val_every={args.val_every}, val_subset={args.val_subset}, "
          f"decode={'greedy' if args.no_beam_during_train else 'beam'} mid-train, "
          f"max_len={args.max_len}")
    
    best_cider = 0.0
    use_mixed_precision = torch.cuda.is_available() or device.type == "mps"
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        train_loss = train_epoch_transformer(
            model, train_loader, criterion, optimizer, scheduler, device,
            clip_grad_norm=1.0,
            use_mixed_precision=use_mixed_precision
        )
        
        # Validate (loss) - always compute
        val_loss = validate_transformer(model, val_loader_small, criterion, device)
        
        # Initialize metrics with defaults
        metrics_greedy = {'cider': 0.0, 'bleu_4': 0.0}
        metrics_beam = {'cider': 0.0, 'bleu_4': 0.0}
        cider_beam = 0.0
        
        # Compute metrics only every val_every epochs
        if (epoch + 1) % args.val_every == 0:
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
                    
                    # Greedy decode with limited length
                    pred_seqs_greedy = decode_batch(model, features_batch, vocab, method='greedy', max_length=args.max_len, device=device)
                    
                    # Decode to text
                    for seq in pred_seqs_greedy:
                        pred_texts_greedy.append(vocab.decode(seq))
                    
                    # Reference texts
                    for caption in batch['caption']:
                        ref_texts.append(vocab.decode(caption.tolist()))
            
            # -------------------- COMPUTE METRICS --------------------
            print("Scoring (BLEU/METEOR/CIDEr) on greedy outputs...")
            metrics_greedy = compute_all_metrics(pred_texts_greedy[:len(ref_texts)], ref_texts[:len(pred_texts_greedy)])
            
            # Only compute beam if not disabled during training
            if not args.no_beam_during_train:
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
                        pred_seqs_beam = decode_batch(model, features_batch, vocab, method='beam', beam_size=5, length_penalty=0.7, max_length=args.max_len, device=device)
                        
                        # Decode to text
                        for seq in pred_seqs_beam:
                            pred_texts_beam.append(vocab.decode(seq))
                
                print("Scoring (BLEU/METEOR/CIDEr) on beam outputs...")
                metrics_beam = compute_all_metrics(pred_texts_beam[:len(ref_texts)], ref_texts[:len(pred_texts_beam)])
                cider_beam = metrics_beam.get('cider', 0.0)
            else:
                # Use greedy metrics as proxy for beam during training
                metrics_beam = metrics_greedy.copy()
                cider_beam = metrics_greedy.get('cider', 0.0)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        if (epoch + 1) % args.val_every == 0:
            print(f"CIDEr (Greedy): {metrics_greedy.get('cider', 0.0):.4f}")
        print(f"Learning Rate: {scheduler.get_last_lr()[0]:.2e}")
        
        # Update history
        history.update(epoch, train_loss, val_loss, {
            'val_cider_greedy': metrics_greedy.get('cider', 0.0),
            'val_cider_beam': cider_beam,
            'val_bleu4_greedy': metrics_greedy.get('bleu_4', 0.0),
            'val_bleu4_beam': metrics_beam.get('bleu_4', 0.0)
        })
        
        # Save checkpoint
        checkpoint_path = 'checkpoints/best_transformer.pt'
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
    parser = argparse.ArgumentParser(description='Train Transformer captioner')
    parser.add_argument('--data_dir', type=str, default='../data', help='Data directory')
    parser.add_argument('--save_dir', type=str, default='runs', help='Save directory')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=8, help='Number of epochs')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate')
    parser.add_argument('--warmup_steps', type=int, default=2000, help='Warmup steps')
    parser.add_argument('--val_every', type=int, default=2, help='Validate every N epochs to save time')
    parser.add_argument('--val_subset', type=int, default=300, help='Evaluate on only first N val images for speed')
    parser.add_argument('--no_beam_during_train', action='store_true', default=True, help='Use greedy decoding during training validation')
    parser.add_argument('--max_len', type=int, default=20, help='Max decode length during training val for speed')
    parser.add_argument('--val_progress', action='store_true', default=True, help='Show progress bar during validation decoding')
    parser.add_argument('--val_progress_leave', action='store_true', default=False, help='Leave progress bar on screen after completion')
    parser.add_argument('--mixed_precision', action='store_true', default=False, help='Use mixed precision training (disabled by default for CPU)')
    
    args = parser.parse_args()
    main(args)

