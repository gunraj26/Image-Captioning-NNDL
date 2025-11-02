"""
RNN Decoder with LSTM and additive attention for image captioning.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):
    """Additive attention mechanism."""
    
    def __init__(self, hidden_dim: int, feature_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim + feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden: (batch_size, hidden_dim) hidden state
            features: (batch_size, feature_dim) image features
        
        Returns:
            (batch_size, feature_dim) attended features
        """
        # Expand hidden to match features
        hidden_expanded = hidden.unsqueeze(1).expand(-1, features.shape[1], -1)
        
        # Compute attention weights
        attn_input = torch.cat([hidden_expanded, features], dim=-1)  # (B, N, H+F)
        attn_weights = self.attention(attn_input).squeeze(-1)  # (B, N)
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # Apply attention
        attended = torch.sum(attn_weights.unsqueeze(-1) * features, dim=1)  # (B, F)
        
        return attended, attn_weights


class RNNDecoder(nn.Module):
    """
    RNN Decoder with LSTM and additive attention for image captioning.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 2,
        feature_size: int = 4096,
        dropout: float = 0.3,
        img_proj_dim: int = 512
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.feature_size = feature_size
        self.dropout = dropout
        
        # Image projection: 4096 -> 512
        self.img_proj = nn.Sequential(
            nn.Linear(feature_size, img_proj_dim),
            nn.Dropout(dropout)
        )
        
        # Image "spatial" bank: project to multiple tokens for attention
        self.num_visual_tokens = 8
        self.visual_tokens = nn.Parameter(
            torch.randn(1, self.num_visual_tokens, img_proj_dim)
        )
        
        # Word embeddings
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Attention
        self.attention = AdditiveAttention(hidden_dim, img_proj_dim)
        
        # LSTM decoder
        self.lstm = nn.LSTM(
            embedding_dim + img_proj_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim + img_proj_dim, hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size)
        )
        
        self.dropout_layer = nn.Dropout(dropout)
    
    def init_hidden(self, batch_size: int, device: torch.device = None) -> tuple:
        """Initialize hidden states."""
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim)
        
        if device is not None:
            h0 = h0.to(device)
            c0 = c0.to(device)
        
        return (h0, c0)
    
    def forward(
        self,
        image_features: torch.Tensor,
        captions: torch.Tensor = None,
        teacher_forcing_ratio: float = 1.0,
        max_length: int = 30
    ) -> torch.Tensor:
        """
        Args:
            image_features: (batch_size, feature_size=4096)
            captions: (batch_size, seq_len) optional, for teacher forcing
            teacher_forcing_ratio: Ratio for teacher forcing
            max_length: Maximum sequence length
        
        Returns:
            (batch_size, seq_len, vocab_size) output logits
        """
        batch_size = image_features.shape[0]
        device = image_features.device
        
        # Project image features
        img_proj = self.img_proj(image_features)  # (B, img_proj_dim)
        
        # Create visual tokens bank
        # Expand learnable visual tokens and add projected image feature
        visual_tokens = self.visual_tokens.expand(batch_size, -1, -1)  # (B, N, D)
        img_expanded = img_proj.unsqueeze(1)  # (B, 1, D)
        visual_tokens = torch.cat([visual_tokens, img_expanded], dim=1)  # (B, N+1, D)
        
        # Initialize hidden state
        hidden = self.init_hidden(batch_size, device)
        
        # Determine sequence length
        if captions is not None:
            seq_len = captions.shape[1] - 1  # Exclude BOS
            use_teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
        else:
            seq_len = max_length
            use_teacher_forcing = False
        
        # Outputs
        outputs = []
        
        # Start with BOS token (assume token 1)
        if use_teacher_forcing and captions is not None:
            input_tokens = captions[:, 0]  # First token (BOS)
        else:
            input_tokens = torch.ones(batch_size, dtype=torch.long, device=device)
        
        for t in range(seq_len):
            # Embed input
            input_embed = self.embedding(input_tokens)  # (B, E)
            input_embed = self.dropout_layer(input_embed)
            
            # Apply attention
            h = hidden[0][-1]  # Last layer hidden state (B, H)
            attended, _ = self.attention(h, visual_tokens)  # (B, D)
            
            # Concatenate embedding and attended features
            lstm_input = torch.cat([input_embed, attended], dim=-1)  # (B, E+D)
            
            # LSTM forward
            lstm_input = lstm_input.unsqueeze(1)  # (B, 1, E+D)
            lstm_out, hidden = self.lstm(lstm_input, hidden)
            lstm_out = lstm_out.squeeze(1)  # (B, H)
            
            # Compute output
            output = self.output_proj(torch.cat([lstm_out, attended], dim=-1))
            outputs.append(output)
            
            # Next input
            if use_teacher_forcing and captions is not None and t < captions.shape[1] - 1:
                input_tokens = captions[:, t + 1]
            else:
                input_tokens = output.argmax(dim=-1)
        
        # Stack outputs
        outputs = torch.stack(outputs, dim=1)  # (B, seq_len, vocab_size)
        
        return outputs

