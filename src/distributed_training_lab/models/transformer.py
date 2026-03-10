"""
A small transformer model for language modeling.
Configurable architecture suitable for quick benchmarking.
Optimized with SDPA (Flash Attention when available) and optional activation checkpointing.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    """Configuration for the transformer language model."""

    vocab_size: int = 50257  # GPT-2 tokenizer default
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024  # typically 4 * d_model
    max_seq_len: int = 512
    dropout: float = 0.1
    use_activation_checkpointing: bool = False  # trade compute for memory

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """
    Single transformer decoder block with causal self-attention.
    Uses F.scaled_dot_product_attention (Flash Attention when available).
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.ln1 = nn.LayerNorm(config.d_model)
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ff = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        """Causal self-attention via SDPA (uses Flash Attention when available)."""
        batch, seq_len, _ = x.shape
        q = (
            self.q_proj(x)
            .view(batch, seq_len, self.config.n_heads, self.config.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(batch, seq_len, self.config.n_heads, self.config.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(batch, seq_len, self.config.n_heads, self.config.head_dim)
            .transpose(1, 2)
        )

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.config.dropout if self.training else 0.0,
            is_causal=True,
        )
        x = x.transpose(1, 2).contiguous().view(batch, seq_len, self.config.d_model)
        return self.out_proj(x)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Self-attention (attn_mask ignored when using is_causal=True)
        residual = x
        x = self.ln1(x)
        x = residual + self._attention(x)

        # Feed-forward
        residual = x
        x = self.ln2(x)
        x = residual + self.ff(x)
        return x


class TransformerLM(nn.Module):
    """
    Decoder-only transformer for next-token prediction (language modeling).
    Returns logits of shape (batch, seq_len, vocab_size).
    """

    def __init__(self, config: TransformerConfig | None = None) -> None:
        super().__init__()
        self.config = config or TransformerConfig()

        self.token_embed = nn.Embedding(self.config.vocab_size, self.config.d_model, padding_idx=0)
        self.pos_embed = PositionalEncoding(
            self.config.d_model, self.config.max_seq_len, self.config.dropout
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(self.config) for _ in range(self.config.n_layers)]
        )
        self.ln_f = nn.LayerNorm(self.config.d_model)
        self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

        # Tie weights between token embedding and lm_head (common in GPT-style models)
        self.lm_head.weight = self.token_embed.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _forward_blocks(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through blocks, with optional activation checkpointing."""
        for block in self.blocks:
            if self.config.use_activation_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    lambda inp, b=block: b(inp, attn_mask=None),
                    x,
                    use_reentrant=False,
                )
            else:
                x = block(x, attn_mask=None)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) token indices
            attention_mask: optional (batch, seq_len) - 1 for valid, 0 for padding

        Returns:
            logits: (batch, seq_len, vocab_size) for next-token prediction
        """
        x = self.token_embed(input_ids)
        x = self.pos_embed(x)

        x = self._forward_blocks(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits
