"""``--attention-type none``: opt out of attention training (MLP/FFN only)."""

from __future__ import annotations

import argparse
import json

import pytest

from sidestep_engine.cli.validation import resolve_target_modules
from sidestep_engine.core.vram_estimation import _estimate_trainable_params

_PROJ = ["q_proj", "k_proj", "v_proj", "o_proj"]
_MLP = ["gate_proj", "up_proj", "down_proj"]


def _train_subparser() -> argparse.ArgumentParser:
    from sidestep_engine.cli.args import build_root_parser

    root = build_root_parser()
    for action in root._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices["train"]
    raise AssertionError("train subparser not found")


def test_cli_accepts_none():
    action = next(
        a for a in _train_subparser()._actions if "--attention-type" in a.option_strings
    )
    assert "none" in action.choices


def test_none_targets_only_mlp():
    assert resolve_target_modules(_PROJ, "none", target_mlp=True) == _MLP


def test_none_ignores_per_type_projection_lists():
    resolved = resolve_target_modules(
        _PROJ, "none",
        self_target_modules=["q_proj"], cross_target_modules=["v_proj"],
        target_mlp=True,
    )
    assert resolved == _MLP


def test_none_without_mlp_is_rejected():
    with pytest.raises(ValueError, match="nothing"):
        resolve_target_modules(_PROJ, "none", target_mlp=False)


@pytest.mark.parametrize("attn", ["both", "self", "cross"])
def test_existing_modes_unchanged(attn):
    resolved = resolve_target_modules(_PROJ, attn, target_mlp=True)
    assert resolved[-3:] == _MLP
    assert len(resolved) == len(_PROJ) + len(_MLP)


@pytest.mark.parametrize("adapter", ["lora", "oft"])
def test_param_estimate_counts_mlp_only(adapter):
    mlp_only = _estimate_trainable_params(adapter, rank=8, target_mlp=True,
                                          attention_type="none")
    self_plus_mlp = _estimate_trainable_params(adapter, rank=8, target_mlp=True,
                                               attention_type="self")
    self_only = _estimate_trainable_params(adapter, rank=8, target_mlp=False,
                                           attention_type="self")
    assert mlp_only > 0
    assert mlp_only == self_plus_mlp - self_only


def _params(tmp_path, **over):
    p = {
        "checkpoint_dir": str(tmp_path / "ckpt"),
        "model_variant": "turbo",
        "dataset_dir": str(tmp_path),
        "output_dir": str(tmp_path / "out"),
        "adapter_type": "lora",
        "attention_type": "none",
        "target_mlp": True,
        "device": "cpu",
    }
    p.update(over)
    return p


def test_config_factory_mlp_only(tmp_path):
    from sidestep_engine.core.config_factory import build_training_config

    adapter_cfg, _ = build_training_config(_params(tmp_path))
    assert adapter_cfg.target_modules == _MLP
    assert adapter_cfg.attention_type == "none"


def test_config_factory_rejects_none_without_mlp(tmp_path):
    from sidestep_engine.core.config_factory import build_training_config

    with pytest.raises(ValueError):
        build_training_config(_params(tmp_path, target_mlp=False))


def test_fisher_map_cannot_reenable_attention(tmp_path):
    """A PP++ fisher_map.json would overwrite target_modules with attention
    modules; with attention opted out it must be ignored."""
    from sidestep_engine.core.config_factory import build_training_config

    (tmp_path / "fisher_map.json").write_text(json.dumps({
        "version": 99,
        "target_modules": ["self_attn.q_proj", "cross_attn.q_proj", "gate_proj"],
        "rank_pattern": {"self_attn.q_proj": 32},
        "alpha_pattern": {"self_attn.q_proj": 64},
    }), encoding="utf-8")

    adapter_cfg, _ = build_training_config(_params(tmp_path))
    assert adapter_cfg.target_modules == _MLP
    assert not getattr(adapter_cfg, "rank_pattern", None)
