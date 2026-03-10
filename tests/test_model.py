"""Tests for the transformer model."""

import pytest
import torch

from distributed_training_lab.models import TransformerConfig, TransformerLM


def test_transformer_forward() -> None:
    """Transformer produces correct output shape."""
    config = TransformerConfig(
        vocab_size=100,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=64,
    )
    model = TransformerLM(config)
    batch_size, seq_len = 4, 32
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    logits = model(x)
    assert logits.shape == (batch_size, seq_len, config.vocab_size)


def test_transformer_config_validation() -> None:
    """TransformerConfig validates d_model divisible by n_heads."""
    TransformerConfig(d_model=32, n_heads=4)  # ok
    with pytest.raises(AssertionError):
        TransformerConfig(d_model=32, n_heads=5)  # 32 % 5 != 0
