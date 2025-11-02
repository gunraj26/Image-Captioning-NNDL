"""
Transformer Decoder for image captioning.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for sequences."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fix dimension mismatch between visual features and positional encodings.
        Ensures the position embedding length matches the feature sequence length.
        
        Args:
            x: (batch_size, seq_len, d_model)
        
        Returns:
            (batch_size, seq_len, d_model) with positional encoding added
        """
        seq_len = x.size(1)
        if self.pe.size(1) < seq_len:
            # dynamically extend positional encoding if needed
            repeat_times = (seq_len // self.pe.size(1)) + 1
            pe = self.pe.repeat(1, repeat_times, 1)[:, :seq_len, :]
        else:
            pe = self.pe[:, :seq_len, :]
        return x + pe


class TransformerDecoderLayer(nn.Module):
    """Single Transformer decoder layer."""
    
    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        # Self-attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # Cross-attention to image features
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, visual_features: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, d_model) text embeddings
            visual_features: (batch_size, num_visual_tokens, d_model) image features
            attn_mask: Attention mask for self-attention (causal mask)
        
        Returns:
            (batch_size, seq_len, d_model)
        """
        # Self-attention (with causal mask)
        attn_out, _ = self.self_attn(x, x, x, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # Cross-attention to image
        cross_attn_out, _ = self.cross_attn(x, visual_features, visual_features)
        x = self.norm2(x + self.dropout(cross_attn_out))
        
        # Feed-forward
        ff_out = self.ff(x)
        x = self.norm3(x + ff_out)
        
        return x


class TransformerDecoder(nn.Module):
    """Transformer Decoder for image captioning."""
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        feature_size: int = 4096,
        max_seq_len: int = 30,
        dropout: float = 0.1,
        num_visual_tokens: int = 8
    ):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.num_visual_tokens = num_visual_tokens
        
        # Image projection: 4096 -> 512
        self.img_proj = nn.Sequential(
            nn.Linear(feature_size, d_model),
            nn.Dropout(dropout)
        )
        
        # Learnable visual token representations
        self.visual_tokens = nn.Parameter(torch.randn(1, num_visual_tokens, d_model))
        self.visual_pos_encoding = PositionalEncoding(d_model, max_len=num_visual_tokens)
        
        # Word embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_seq_len)
        
        # Decoder layers
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(d_model, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        image_features: torch.Tensor,
        captions: torch.Tensor = None,
        teacher_forcing_ratio: float = 1.0,
        max_length: int = None
    ) -> torch.Tensor:
        """
        Args:
            image_features: (batch_size, 4096)
            captions: (batch_size, seq_len) optional, for teacher forcing
            teacher_forcing_ratio: Ratio for teacher forcing
            max_length: Maximum sequence length
        
        Returns:
            (batch_size, seq_len, vocab_size) output logits
        """
        batch_size = image_features.shape[0]
        device = image_features.device
        
        # Project image features
        img_proj = self.img_proj(image_features)  # (B, d_model)
        
        # Create visual tokens
        visual_tokens = self.visual_tokens.expand(batch_size, -1, -1)  # (B, N, d_model)
        
        # Concatenate projected image feature with visual tokens
        visual_features = torch.cat([visual_tokens, img_proj.unsqueeze(1)], dim=1)  # (B, N+1, d_model)
        
        # Add positional encoding
        visual_features = self.visual_pos_encoding(visual_features)
        
        # Determine sequence length and prepare text embeddings
        if captions is not None:
            seq_len = captions.shape[1]
            use_teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
            
            # Embed captions
            text_embed = self.embedding(captions)  # (B, seq_len, d_model)
            text_embed = self.pos_encoding(text_embed)
            text_embed = self.dropout(text_embed)
        else:
            # No captions provided, we'll do autoregressive generation
            seq_len = max_length or self.max_seq_len
            use_teacher_forcing = False
            
            # Start with BOS token
            text_embed = self.embedding(torch.ones(batch_size, 1, dtype=torch.long, device=device))
            text_embed = self.pos_encoding(text_embed)
            text_embed = self.dropout(text_embed)
        
        # Create causal mask for self-attention
        seq_len_real = text_embed.shape[1]
        attn_mask = torch.triu(torch.ones(seq_len_real, seq_len_real, device=device, dtype=torch.bool), diagonal=1)
        
        # Pass through decoder layers
        x = text_embed
        for layer in self.layers:
            x = layer(x, visual_features, attn_mask)
        
        # Output projection
        output = self.output_proj(x)
        
        return output

