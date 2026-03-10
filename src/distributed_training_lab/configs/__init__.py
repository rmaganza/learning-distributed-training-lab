"""Configuration loading and management."""

import json
from pathlib import Path
from typing import Any

import yaml

from ..models import TransformerConfig


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and return the parsed dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def config_to_transformer_config(cfg: dict[str, Any]) -> TransformerConfig:
    """Build TransformerConfig from a config dict's model section."""
    model_cfg = cfg.get("model", {})
    return TransformerConfig(
        vocab_size=model_cfg.get("vocab_size", 50257),
        d_model=model_cfg.get("d_model", 256),
        n_heads=model_cfg.get("n_heads", 8),
        n_layers=model_cfg.get("n_layers", 6),
        d_ff=model_cfg.get("d_ff", 1024),
        max_seq_len=model_cfg.get("max_seq_len", 512),
        dropout=model_cfg.get("dropout", 0.1),
        use_activation_checkpointing=model_cfg.get("use_activation_checkpointing", False),
    )


def get_training_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract training section from config dict."""
    return cfg.get("training", {})


def get_strategy_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract strategy section from config dict."""
    return cfg.get("strategy", {})


def get_training_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract and coerce training params with defaults."""
    train = get_training_config(cfg)
    return {
        "batch_size": int(train.get("batch_size", 8)),
        "seq_len": int(train.get("seq_len", 128)),
        "num_batches": int(train.get("num_batches", 1000)),
        "lr": float(train.get("lr", 3e-4)),
        "log_interval": int(train.get("log_interval", 10)),
        "max_steps": train.get("max_steps"),
    }


def write_benchmark_output(
    path: Path,
    strategy_name: str,
    log_dict: dict[str, Any],
) -> None:
    """Write benchmark metrics JSON (rank 0 only in distributed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "strategy": strategy_name,
        **{k: v for k, v in log_dict.items() if isinstance(v, (int, float, str))},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
