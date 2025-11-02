"""
Data loading and preprocessing utilities.
"""
import pickle
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple
import random
import re
import pandas as pd
from typing import Dict, List

from .text import Vocabulary


def load_features(features_path: str) -> Dict[str, np.ndarray]:
    """Load image features from pickle file."""
    with open(features_path, 'rb') as f:
        features = pickle.load(f)
    return features


def load_captions(csv_path: str) -> Dict[str, List[str]]:
    """
    Robustly load captions from Flickr30k/Flickr variants.
    Normalizes to: mapping[image_id] = [caption, ...], where image_id has no extension.
    Tries '|' delimiter first (your file), falls back to auto-detect.
    """
    # 1) Read with pipe delimiter first (your detected format)
    try:
        df = pd.read_csv(
            csv_path,
            sep="|",
            engine="python",
            on_bad_lines="skip",
            dtype=str
        )
    except Exception:
        # Fallback: autodetect delimiter
        df = pd.read_csv(
            csv_path,
            sep=None,
            engine="python",
            on_bad_lines="skip",
            dtype=str
        )

    # 2) Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # 3) Map to canonical columns
    # Common cases:
    #   image_name| / image_name / image / filename  -> image_id
    #   comment / caption / sentence                 -> sentence
    colmap = {}
    for cand in ["image_id", "image_name|", "image_name", "image", "filename"]:
        if cand in df.columns:
            colmap[cand] = "image_id"
            break
    for cand in ["sentence", "comment", "caption", "commentary"]:
        if cand in df.columns:
            colmap[cand] = "sentence"
            break

    if "image_id" not in colmap.values() or "sentence" not in colmap.values():
        raise ValueError(
            f"Unexpected columns in {csv_path}: {df.columns.tolist()}. "
            f"Need something like image_name| & comment."
        )

    df = df.rename(columns=colmap)[["image_id", "sentence"]].copy()

    # 4) Clean values
    def _normalize_id(s: str) -> str:
        s = (s or "").strip()
        s = re.sub(r"\\", "/", s)           # backslashes -> slashes
        s = re.sub(r".*/", "", s)           # drop directories
        s = re.sub(r"\.(jpg|jpeg|png)$", "", s, flags=re.IGNORECASE)  # drop extension
        return s

    df["image_id"] = df["image_id"].astype(str).map(_normalize_id)
    df["sentence"] = df["sentence"].astype(str).str.strip()

    # Drop empties and duplicates
    df = df[(df["image_id"] != "") & (df["sentence"] != "")]
    df = df.drop_duplicates(subset=["image_id", "sentence"])

    # 5) Build mapping image_id -> list[str]
    mapping: Dict[str, List[str]] = {}
    for img_id, sent in zip(df["image_id"].tolist(), df["sentence"].tolist()):
        mapping.setdefault(img_id, []).append(sent)

    return mapping


def split_data(mapping: Dict[str, List[str]], train_ratio: float = 0.8, seed: int = 42) -> Tuple[List[str], List[str]]:
    """Split data into train and validation sets by image_id.
    
    Args:
        mapping: Dict mapping image_id to list of captions
        train_ratio: Fraction of data for training
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_image_ids, val_image_ids)
    """
    random.seed(seed)
    np.random.seed(seed)
    
    all_ids = list(mapping.keys())
    random.shuffle(all_ids)
    
    split_idx = int(len(all_ids) * train_ratio)
    train_ids = all_ids[:split_idx]
    val_ids = all_ids[split_idx:]
    
    return train_ids, val_ids


class CaptionDataset(Dataset):
    """Dataset for image captioning."""
    
    def __init__(
        self,
        features: Dict[str, np.ndarray],
        captions: Dict[str, List[str]],
        vocab: Vocabulary,
        max_length: int = 30,
        image_ids: List[str] = None,
        augment: bool = False
    ):
        """
        Args:
            features: Dict mapping image_id to feature vector (4096-dim)
            captions: Dict mapping image_id to list of captions
            vocab: Vocabulary object
            max_length: Maximum caption length
            image_ids: List of image_ids to use (None uses all)
            augment: Whether to randomly select a caption per image
        """
        self.features = features
        self.captions = captions
        self.vocab = vocab
        self.max_length = max_length
        self.augment = augment
        
        # Filter image_ids that exist in both features and captions
        if image_ids is None:
            self.image_ids = list(set(features.keys()) & set(captions.keys()))
        else:
            self.image_ids = [img_id for img_id in image_ids if img_id in features and img_id in captions]
    
    def __len__(self) -> int:
        if self.augment:
            # Return one sample per image
            return len(self.image_ids)
        else:
            # Return all caption-image pairs
            return sum(len(self.captions[img_id]) for img_id in self.image_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.augment:
            # Randomly select a caption for the image
            img_id = self.image_ids[idx]
            caption_list = self.captions[img_id]
            caption = random.choice(caption_list)
        else:
            # Map idx to (img_id, caption_idx)
            current = 0
            for img_id in self.image_ids:
                num_captions = len(self.captions[img_id])
                if current + num_captions > idx:
                    caption_idx = idx - current
                    caption = self.captions[img_id][caption_idx]
                    break
                current += num_captions
            else:
                # Fallback (shouldn't happen)
                img_id = self.image_ids[0]
                caption = self.captions[img_id][0]
        
        # Get feature
        feature = self.features[img_id].flatten().astype(np.float32)
        
        # Encode caption
        caption_ids = self.vocab.encode(caption, max_length=self.max_length)
        
        # Convert to tensors
        feature_tensor = torch.from_numpy(feature)
        caption_tensor = torch.tensor(caption_ids, dtype=torch.long)
        
        return {
            'feature': feature_tensor,
            'caption': caption_tensor,
            'image_id': img_id
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    features = torch.stack([item['feature'] for item in batch])
    captions = torch.stack([item['caption'] for item in batch])
    image_ids = [item['image_id'] for item in batch]
    
    return {
        'feature': features,
        'caption': captions,
        'image_id': image_ids
    }


def create_dataloaders(
    features_path: str,
    csv_path: str,
    vocab: Vocabulary,
    max_length: int = 30,
    train_ratio: float = 0.8,
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders.
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Load data
    features = load_features(features_path)
    captions = load_captions(csv_path)
    
    # Split data
    train_ids, val_ids = split_data(captions, train_ratio=train_ratio, seed=seed)
    
    # Create datasets
    train_dataset = CaptionDataset(features, captions, vocab, max_length, train_ids, augment=True)
    val_dataset = CaptionDataset(features, captions, vocab, max_length, val_ids, augment=True)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader

