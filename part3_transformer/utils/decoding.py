"""
Decoding utilities: greedy and beam search.
"""
import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple
import numpy as np


def greedy_decode(
    model,
    features: torch.Tensor,
    vocab,
    max_length: int = 30,
    device: torch.device = None
) -> List[int]:
    """Greedy decoding for a single sample.
    
    Args:
        model: Model to use for decoding
        features: Image features of shape (1, 4096)
        vocab: Vocabulary object
        max_length: Maximum length of output sequence
        device: Device to use
    
    Returns:
        List of token indices
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    
    with torch.no_grad():
        batch_size = features.shape[0]
        
        # Start with BOS token
        bos_idx = vocab.word2idx.get(vocab.BOS_TOKEN, 1)
        eos_idx = vocab.word2idx.get(vocab.EOS_TOKEN, 2)
        pad_idx = vocab.word2idx.get(vocab.PAD_TOKEN, 0)
        
        # Initialize sequence with BOS
        generated = torch.full((batch_size, max_length), pad_idx, dtype=torch.long, device=device)
        generated[:, 0] = bos_idx
        
        # Generate tokens one by one
        for t in range(1, max_length):
            # Get predictions for current sequence
            outputs = model(features, generated, teacher_forcing_ratio=0.0, max_length=t)
            
            # Get the last predicted token
            next_token_logits = outputs[:, -1, :]  # (batch_size, vocab_size)
            next_token = torch.argmax(next_token_logits, dim=-1)
            
            generated[:, t] = next_token
            
            # Stop if EOS is generated
            if next_token.item() == eos_idx:
                break
        
        # Convert to list and return
        tokens = generated[0].cpu().tolist()
        
        # Truncate at EOS or remove padding
        result = []
        for tok in tokens:
            if tok == eos_idx or tok == pad_idx:
                break
            result.append(tok)
        
        return result if result else [bos_idx]


def beam_search_decode(
    model,
    features: torch.Tensor,
    vocab,
    beam_size: int = 5,
    length_penalty: float = 0.7,
    max_length: int = 30,
    device: torch.device = None
) -> List[int]:
    """Beam search decoding for a single sample.
    
    Args:
        model: Model to use for decoding
        features: Image features of shape (1, 4096)
        vocab: Vocabulary object
        beam_size: Number of beams
        length_penalty: Length penalty (alpha)
        max_length: Maximum length of output sequence
        device: Device to use
    
    Returns:
        List of token indices
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    
    with torch.no_grad():
        bos_idx = vocab.word2idx.get(vocab.BOS_TOKEN, 1)
        eos_idx = vocab.word2idx.get(vocab.EOS_TOKEN, 2)
        pad_idx = vocab.word2idx.get(vocab.PAD_TOKEN, 0)
        
        # Initialize beam
        # Each beam: (sequence, score)
        beams = [([bos_idx], 0.0)]
        completed = []
        
        for step in range(1, max_length):
            candidates = []
            
            for seq, score in beams:
                # Skip if sequence already ended
                if seq[-1] == eos_idx:
                    completed.append((seq, score))
                    continue
                
                # Prepare input
                input_seq = torch.tensor([seq + [pad_idx] * (max_length - len(seq))], dtype=torch.long, device=device)
                
                # Get predictions
                outputs = model(features, input_seq, teacher_forcing_ratio=0.0, max_length=len(seq))
                
                # Get probabilities for next token
                next_token_logits = outputs[0, -1, :]  # (vocab_size,)
                log_probs = F.log_softmax(next_token_logits, dim=-1)
                
                # Get top-k tokens
                top_log_probs, top_indices = torch.topk(log_probs, beam_size)
                
                for log_prob, idx in zip(top_log_probs, top_indices):
                    new_seq = seq + [idx.item()]
                    new_score = score + log_prob.item()
                    
                    # Apply length penalty
                    penalized_score = new_score / (len(new_seq) ** length_penalty)
                    
                    candidates.append((new_seq, new_score, penalized_score))
            
            # Select top beam_size candidates
            if not candidates:
                break
            
            candidates.sort(key=lambda x: x[2], reverse=True)
            beams = [(seq, score) for seq, score, _ in candidates[:beam_size]]
            
            # Check if all beams ended
            if all(seq[-1] == eos_idx for seq, _ in beams):
                completed.extend(beams)
                break
        
        # Add remaining beams to completed
        completed.extend(beams)
        
        # Select best sequence
        if not completed:
            return [bos_idx]
        
        completed.sort(key=lambda x: x[1] / (len(x[0]) ** length_penalty), reverse=True)
        best_seq = completed[0][0]
        
        # Remove EOS and padding
        result = []
        for tok in best_seq:
            if tok == eos_idx or tok == pad_idx:
                break
            result.append(tok)
        
        return result if result else [bos_idx]


def decode_batch(model, features, vocab, method='greedy', beam_size=5, length_penalty=0.7, max_length=30, device=None):
    """Decode a batch of images.
    
    Args:
        model: Model to use
        features: Tensor of shape (batch_size, 4096)
        vocab: Vocabulary object
        method: 'greedy' or 'beam'
        beam_size: Beam size if method is 'beam'
        length_penalty: Length penalty for beam search
        max_length: Maximum sequence length
        device: Device to use
    
    Returns:
        List of decoded sequences (each sequence is a list of tokens)
    """
    batch_size = features.shape[0]
    decoded_seqs = []
    
    for i in range(batch_size):
        feat = features[i:i+1]
        
        if method == 'greedy':
            seq = greedy_decode(model, feat, vocab, max_length, device)
        elif method == 'beam':
            seq = beam_search_decode(model, feat, vocab, beam_size, length_penalty, max_length, device)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        decoded_seqs.append(seq)
    
    return decoded_seqs
