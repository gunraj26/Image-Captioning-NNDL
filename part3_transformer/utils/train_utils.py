"""
Training utilities: epoch loop, early stopping, history tracking, plotting.
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from tqdm import tqdm


class EarlyStopping:
    """Early stopping based on validation metric (typically CIDEr)."""
    
    def __init__(self, patience: int = 4, metric: str = 'cider', mode: str = 'max'):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.best_score = -np.inf if mode == 'max' else np.inf
        self.counter = 0
        self.best_checkpoint = None
    
    def __call__(self, score: float, checkpoint_path: str) -> bool:
        """
        Args:
            score: Current metric score
            checkpoint_path: Path to save checkpoint
        
        Returns:
            True if should stop, False otherwise
        """
        if (self.mode == 'max' and score > self.best_score) or \
           (self.mode == 'min' and score < self.best_score):
            self.best_score = score
            self.counter = 0
            self.best_checkpoint = checkpoint_path
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


class TrainingHistory:
    """Track training history."""
    
    def __init__(self, save_path: str):
        self.save_path = save_path
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_cider_greedy': [],
            'val_cider_beam': [],
            'val_bleu4_greedy': [],
            'val_bleu4_beam': []
        }
    
    def update(self, epoch: int, train_loss: float, val_loss: float, val_metrics: Dict = None):
        """Update history for an epoch."""
        self.history['train_loss'].append(train_loss)
        self.history['val_loss'].append(val_loss)
        
        if val_metrics:
            for key, value in val_metrics.items():
                if key in self.history:
                    self.history[key].append(value)
    
    def save(self):
        """Save history to JSON."""
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        with open(self.save_path, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot(self, save_dir: str = 'runs/plots'):
        """Plot training curves."""
        os.makedirs(save_dir, exist_ok=True)
        
        # Loss curve
        plt.figure(figsize=(10, 5))
        plt.plot(self.history['train_loss'], label='Train Loss')
        plt.plot(self.history['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'loss_curve.png'))
        plt.close()
        
        # CIDEr curve
        if self.history['val_cider_beam']:
            plt.figure(figsize=(10, 5))
            plt.plot(self.history['val_cider_beam'], label='CIDEr (Beam)')
            if self.history['val_cider_greedy']:
                plt.plot(self.history['val_cider_greedy'], label='CIDEr (Greedy)')
            plt.xlabel('Epoch')
            plt.ylabel('CIDEr')
            plt.title('Validation CIDEr Score')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(save_dir, 'cider_curve.png'))
            plt.close()


def train_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    teacher_forcing_ratio: float = 1.0,
    clip_grad_norm: float = 5.0,
    use_mixed_precision: bool = False
) -> float:
    """Train for one epoch.
    
    Args:
        model: Model to train
        dataloader: Training dataloader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to use
        teacher_forcing_ratio: Ratio for teacher forcing
        clip_grad_norm: Gradient clipping norm
        use_mixed_precision: Whether to use mixed precision training
    
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    num_samples = 0
    
    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision else None
    
    for batch in tqdm(dataloader, desc="Training"):
        features = batch['feature'].to(device)
        captions = batch['caption'].to(device)
        
        # Forward pass
        if use_mixed_precision:
            with torch.cuda.amp.autocast():
                outputs = model(features, captions, teacher_forcing_ratio)
                
                # Reshape for loss
                # Model already outputs predictions aligned with captions[:, 1:]
                batch_size, seq_len, vocab_size = outputs.shape
                outputs_flat = outputs.contiguous().view(-1, vocab_size)
                targets_flat = captions[:, 1:seq_len+1].contiguous().view(-1)
                
                loss = criterion(outputs_flat, targets_flat)
        else:
            outputs = model(features, captions, teacher_forcing_ratio)
            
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
        
        total_loss += loss.item() * batch_size
        num_samples += batch_size
    
    return total_loss / num_samples


def validate_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """Validate for one epoch.
    
    Args:
        model: Model to validate
        dataloader: Validation dataloader
        criterion: Loss function
        device: Device to use
    
    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            features = batch['feature'].to(device)
            captions = batch['caption'].to(device)
            
            # Forward pass (no teacher forcing during validation)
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


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict,
    filepath: str
):
    """Save model checkpoint."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath: str, model: nn.Module = None, optimizer: torch.optim.Optimizer = None):
    """Load model checkpoint."""
    checkpoint = torch.load(filepath, map_location='cpu', weights_only=False)
    
    if model is not None:
        model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint.get('epoch', 0), checkpoint.get('metrics', {})

