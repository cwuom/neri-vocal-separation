"""Saving and loading checkpoints."""

from __future__ import annotations

import dataclasses
import pathlib

import torch

from .config import ModelConfig
from .model import build_model


def _tuplify(v):
    return tuple(_tuplify(x) for x in v) if isinstance(v, (list, tuple)) else v


def config_from_dict(d: dict) -> ModelConfig:
    return ModelConfig(**{k: _tuplify(v) for k, v in d.items()})


def save_checkpoint(path: str | pathlib.Path, **state) -> None:
    """Write a temp file and rename it, so an interruption cannot damage an existing checkpoint."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    cfg = state.get("cfg")
    if isinstance(cfg, ModelConfig):
        state["cfg"] = dataclasses.asdict(cfg)
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | pathlib.Path) -> dict:
    return torch.load(str(path), map_location="cpu", weights_only=True)


def load_model(path: str | pathlib.Path, use_ema: bool = True) -> tuple[torch.nn.Module, ModelConfig, dict]:
    """Restore a model from a checkpoint (EMA weights by default); returns (model, config, other checkpoint contents)."""
    ck = load_checkpoint(path)
    cfg = config_from_dict(ck["cfg"])
    model = build_model(cfg)
    model.load_state_dict(ck["ema"] if use_ema and ck.get("ema") else ck["model"])
    info = {k: v for k, v in ck.items() if k not in ("model", "ema", "opt", "scaler")}
    return model.eval(), cfg, info
