"""
Mini Llama Model for Distributed Training Testing

A simplified Llama-style transformer model optimized for profiling
distributed training performance rather than achieving SOTA results.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama)."""
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        # RMSNorm: x / sqrt(mean(x^2) + eps) * weight
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""
    
    def __init__(self, dim: int, max_seq_len: int = 2048):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        
        # Precompute sin/cos for max sequence length
        t = torch.arange(max_seq_len, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])
    
    def forward(self, q, k):
        seq_len = q.shape[2]
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]
        
        # Apply rotation
        q_rot = (q * cos) + (self._rotate_half(q) * sin)
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        
        return q_rot, k_rot
    
    def _rotate_half(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    """Multi-head attention with RoPE."""
    
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # QKV projection
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        
        # Output projection
        self.o_proj = nn.Linear(dim, dim, bias=False)
        
        # RoPE
        self.rope = RotaryEmbedding(self.head_dim)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        batch_size, seq_len, _ = x.shape
        
        # QKV projection
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        q, k = self.rope(q, k)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        out = torch.matmul(attn, v)
        
        # Reshape and project output
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        out = self.o_proj(out)
        
        return out


class MLP(nn.Module):
    """Feed-forward network with SwiGLU activation (used in Llama)."""
    
    def __init__(self, dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim
        
        # SwiGLU uses two gates
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
    
    def forward(self, x):
        # SwiGLU: swish(gate) * up
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Transformer block with pre-normalization."""
    
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = Attention(dim, num_heads)
        
        self.ffn_norm = RMSNorm(dim)
        self.mlp = MLP(dim)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # Pre-norm attention with residual
        x = x + self.attn(self.attn_norm(x), mask)
        
        # Pre-norm MLP with residual
        x = x + self.mlp(self.ffn_norm(x))
        
        return x


class LlamaMini(nn.Module):
    """
    Simplified Llama-style model for distributed training profiling.
    
    This model implements the core architectural components of Llama:
    - RMSNorm instead of LayerNorm
    - RoPE positional embeddings
    - SwiGLU activation in MLP
    - Pre-normalization
    
    Optimized for profiling rather than accuracy.
    """
    
    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads)
            for _ in range(num_layers)
        ])
        
        # Final norm and output projection
        self.norm = RMSNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        
        # Tie weights (common in LLMs)
        self.lm_head.weight = self.embed_tokens.weight
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights similar to GPT-2."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        x = self.embed_tokens(input_ids)
        
        # Create causal mask
        if attention_mask is None:
            # Causal mask for autoregressive modeling
            attention_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
            attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]
        
        # Apply transformer layers
        for layer in self.layers:
            x = layer(x, attention_mask)
        
        # Final norm and projection
        x = self.norm(x)
        logits = self.lm_head(x)
        
        return logits
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def memory_footprint_mb(self):
        """Estimate memory footprint in MB."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / (1024 ** 2)


def create_llama_mini_config(size: str = "small"):
    """
    Create LlamaMini configurations for different sizes.
    
    Args:
        size: 'tiny', 'small', 'medium', or 'large'
    
    Returns:
        Configuration dictionary
    """
    configs = {
        "tiny": {
            "vocab_size": 32000,
            "hidden_dim": 256,
            "num_layers": 4,
            "num_heads": 4,
            "max_seq_len": 512,
        },
        "small": {
            "vocab_size": 32000,
            "hidden_dim": 512,
            "num_layers": 6,
            "num_heads": 8,
            "max_seq_len": 1024,
        },
        "medium": {
            "vocab_size": 32000,
            "hidden_dim": 1024,
            "num_layers": 12,
            "num_heads": 16,
            "max_seq_len": 2048,
        },
        "large": {
            "vocab_size": 32000,
            "hidden_dim": 2048,
            "num_layers": 24,
            "num_heads": 32,
            "max_seq_len": 2048,
        },
    }
    
    return configs.get(size, configs["small"])


if __name__ == "__main__":
    # Test model creation
    print("Testing LlamaMini model...")
    
    model = LlamaMini(
        vocab_size=32000,
        hidden_dim=512,
        num_layers=6,
        num_heads=8,
    )
    
    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Memory footprint: {model.memory_footprint_mb():.2f} MB")
    
    # Test forward pass
    batch_size, seq_len = 4, 128
    input_ids = torch.randint(0, 32000, (batch_size, seq_len))
    
    with torch.no_grad():
        output = model(input_ids)
    
    print(f"Output shape: {output.shape}")
    print("Test passed!")
