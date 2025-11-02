"""
Learning rate schedulers for Transformer training.
"""
import torch
from torch.optim.lr_scheduler import _LRScheduler
import numpy as np


class WarmupCosineScheduler(_LRScheduler):
    """
    Learning rate scheduler with warmup followed by cosine decay.
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        last_epoch: int = -1
    ):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self) -> list:
        """Compute learning rate for current step."""
        if self.last_epoch < self.warmup_steps:
            # Warmup: linear increase from 0 to base_lr
            return [
                base_lr * (self.last_epoch + 1) / self.warmup_steps
                for base_lr in self.base_lrs
            ]
        else:
            # Cosine decay: from base_lr to 0
            progress = (self.last_epoch - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            return [
                base_lr * 0.5 * (1 + np.cos(np.pi * progress))
                for base_lr in self.base_lrs
            ]


def get_transformer_scheduler(optimizer: torch.optim.Optimizer, args) -> _LRScheduler:
    """
    Get appropriate scheduler for transformer training.
    
    Args:
        optimizer: Optimizer
        args: Training arguments (should have warmup_steps, num_epochs, steps_per_epoch)
    
    Returns:
        Learning rate scheduler
    """
    max_steps = args.num_epochs * args.steps_per_epoch if hasattr(args, 'steps_per_epoch') else args.num_epochs * 1000
    
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_steps=args.warmup_steps,
        max_steps=max_steps
    )
    
    return scheduler

