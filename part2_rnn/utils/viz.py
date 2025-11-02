"""
Visualization utilities for caption predictions.
"""
import os
import matplotlib.pyplot as plt
from typing import List, Dict
import numpy as np


def save_sample_predictions(
    predictions: List[str],
    references: List[str],
    image_ids: List[str],
    save_dir: str = 'runs/samples',
    num_samples: int = 16
):
    """Save a grid of sample predictions.
    
    Args:
        predictions: List of predicted captions
        references: List of reference captions
        image_ids: List of image IDs
        save_dir: Directory to save visualization
        num_samples: Number of samples to show
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Limit number of samples
    num_samples = min(num_samples, len(predictions))
    indices = np.linspace(0, len(predictions) - 1, num_samples, dtype=int)
    
    # Create text table
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.flatten()
    
    for idx, ax in zip(indices, axes):
        ax.axis('off')
        
        pred = predictions[idx]
        ref = references[idx]
        img_id = image_ids[idx]
        
        # Create text display
        text = f"Image: {img_id}\n\n" \
               f"Reference:\n{ref}\n\n" \
               f"Predicted:\n{pred}"
        
        ax.text(0.1, 0.9, text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'sample_predictions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Sample predictions saved to {save_dir}")


def save_sample_table(
    predictions: List[str],
    references: List[str],
    image_ids: List[str],
    filepath: str = 'runs/samples/samples.txt'
):
    """Save predictions as a text table.
    
    Args:
        predictions: List of predicted captions
        references: List of reference captions
        image_ids: List of image IDs
        filepath: Path to save text file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("Sample Predictions\n")
        f.write("=" * 80 + "\n\n")
        
        for i, (img_id, pred, ref) in enumerate(zip(image_ids, predictions, references)):
            f.write(f"Sample {i+1}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Image ID: {img_id}\n")
            f.write(f"Reference: {ref}\n")
            f.write(f"Predicted: {pred}\n")
            f.write("\n")
    
    print(f"Sample table saved to {filepath}")

