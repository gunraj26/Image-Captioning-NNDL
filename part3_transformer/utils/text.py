"""
Text processing utilities: vocabulary building, tokenization, and encoding.
"""
import re
import json
from typing import Dict, List, Tuple
from collections import Counter


class Vocabulary:
    """Vocabulary with special tokens for image captioning."""
    
    PAD_TOKEN = '<pad>'
    BOS_TOKEN = '<bos>'
    EOS_TOKEN = '<eos>'
    UNK_TOKEN = '<unk>'
    
    def __init__(self, vocab_size: int = 15000):
        self.vocab_size = vocab_size
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.built = False
    
    def build(self, captions: List[str]) -> None:
        """Build vocabulary from captions."""
        # Normalize and tokenize all captions
        tokenized = []
        for caption in captions:
            caption = self._normalize(caption)
            tokens = caption.split()
            tokenized.append(tokens)
        
        # Count word frequencies
        word_freq = Counter()
        for tokens in tokenized:
            word_freq.update(tokens)
        
        # Add special tokens
        special_tokens = [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN, self.UNK_TOKEN]
        
        # Add most frequent words, up to vocab_size
        most_common = word_freq.most_common(self.vocab_size - len(special_tokens))
        
        # Build mappings
        self.word2idx = {}
        self.idx2word = {}
        
        for idx, token in enumerate(special_tokens):
            self.word2idx[token] = idx
            self.idx2word[idx] = token
        
        next_idx = len(special_tokens)
        for word, _ in most_common:
            self.word2idx[word] = next_idx
            self.idx2word[next_idx] = word
            next_idx += 1
        
        self.built = True
        print(f"Built vocabulary with {len(self.word2idx)} words")
    
    def _normalize(self, text: str) -> str:
        """Normalize text: lowercase, keep apostrophes, strip other punctuation."""
        # Convert to lowercase
        text = text.lower()
        
        # Keep apostrophes
        # Replace other punctuation with spaces
        text = re.sub(r'[^a-zA-Z0-9\s\']', ' ', text)
        
        # Collapse multiple spaces
        text = ' '.join(text.split())
        
        return text
    
    def encode(self, caption: str, max_length: int = 30) -> List[int]:
        """Encode a caption to sequence of indices."""
        if not self.built:
            raise ValueError("Vocabulary not built yet")
        
        # Normalize and tokenize
        tokens = self._normalize(caption).split()
        
        # Add BOS and EOS
        tokens = [self.BOS_TOKEN] + tokens + [self.EOS_TOKEN]
        
        # Convert to indices
        indices = [self.word2idx.get(token, self.word2idx[self.UNK_TOKEN]) for token in tokens]
        
        # ✅ Clamp indices to valid range to prevent out-of-bounds errors
        vocab_size = len(self.word2idx)
        indices = [min(i, vocab_size - 1) for i in indices]
        
        # Pad or truncate to max_length
        if len(indices) > max_length:
            indices = indices[:max_length]
        else:
            pad_idx = self.word2idx[self.PAD_TOKEN]
            pad_idx = min(pad_idx, vocab_size - 1)  # Clamp pad token too
            indices = indices + [pad_idx] * (max_length - len(indices))
        
        return indices
    
    def decode(self, indices: List[int]) -> str:
        """Decode sequence of indices to text."""
        if not self.built:
            raise ValueError("Vocabulary not built yet")
        
        tokens = []
        for idx in indices:
            token = self.idx2word.get(idx, self.UNK_TOKEN)
            # Stop at EOS or PAD
            if token in [self.EOS_TOKEN, self.PAD_TOKEN]:
                break
            tokens.append(token)
        
        return ' '.join(tokens)
    
    def save(self, filepath: str) -> None:
        """Save vocabulary to JSON."""
        vocab_dict = {
            'vocab_size': self.vocab_size,
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'built': self.built
        }
        with open(filepath, 'w') as f:
            json.dump(vocab_dict, f, indent=2)
    
    def load(self, filepath: str) -> None:
        """Load vocabulary from JSON."""
        with open(filepath, 'r') as f:
            vocab_dict = json.load(f)
        
        self.vocab_size = vocab_dict['vocab_size']
        self.word2idx = vocab_dict['word2idx']
        self.idx2word = {int(k): v for k, v in vocab_dict['idx2word'].items()}
        self.built = vocab_dict['built']


def tokenize_text(text: str) -> List[str]:
    """Tokenize a single text."""
    vocab = Vocabulary()
    normalized = vocab._normalize(text)
    return normalized.split()


def build_vocab_from_csv(csv_path: str, vocab_size: int = 15000) -> Vocabulary:
    """Build vocabulary from CSV file with captions."""
    import pandas as pd
    
    df = pd.read_csv(csv_path)
    captions = df['sentence'].tolist()
    
    vocab = Vocabulary(vocab_size=vocab_size)
    vocab.build(captions)
    
    return vocab

