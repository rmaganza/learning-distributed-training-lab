"""Tests for config loading."""

from pathlib import Path

from distributed_training_lab.configs import (
    config_to_transformer_config,
    get_training_config,
    get_training_params,
    load_yaml_config,
)


def test_load_yaml_config() -> None:
    """load_yaml_config parses valid YAML."""
    config_dir = Path(__file__).parent.parent / "configs"
    cfg = load_yaml_config(config_dir / "single_gpu.yaml")
    assert "model" in cfg
    assert "training" in cfg


def test_config_to_transformer_config() -> None:
    """config_to_transformer_config builds TransformerConfig from dict."""
    cfg = {
        "model": {
            "vocab_size": 1000,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 128,
            "max_seq_len": 256,
        }
    }
    config = config_to_transformer_config(cfg)
    assert config.vocab_size == 1000
    assert config.d_model == 64
    assert config.n_heads == 4
    assert config.n_layers == 2


def test_get_training_config() -> None:
    """get_training_config extracts training section."""
    cfg = {"training": {"batch_size": 16, "lr": 1e-4}}
    train = get_training_config(cfg)
    assert train["batch_size"] == 16
    assert train["lr"] == 1e-4


def test_get_training_params() -> None:
    """get_training_params returns coerced values with defaults."""
    cfg = {"training": {"batch_size": 16, "seq_len": 64}}
    params = get_training_params(cfg)
    assert params["batch_size"] == 16
    assert params["seq_len"] == 64
    assert params["num_batches"] == 1000
    assert params["lr"] == 3e-4
