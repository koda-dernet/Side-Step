"""
fixed subcommand -- Variant-aware adapter training.

Auto-detects the model variant and selects the appropriate strategy:

  **Turbo**: discrete 8-step timestep sampling, no CFG dropout.
  **Base / SFT**: continuous logit-normal timestep sampling via
  ``sample_timesteps()`` + CFG dropout (``cfg_ratio=0.15``).

Both paths share the same data pipeline (``PreprocessedDataModule``)
and adapter utilities (``inject_lora_into_dit``, ``save_lora_weights``).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import argparse
import gc
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from sidestep_engine.cli.common import build_configs
from sidestep_engine.models.loader import load_decoder_for_training
from sidestep_engine.core.trainer import FixedLoRATrainer


def _cleanup_gpu() -> None:
    """Release GPU memory so the process can safely reuse it."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, 'mps') and torch.mps.is_available():
            torch.mps.empty_cache()
        elif hasattr(torch, 'xpu') and torch.xpu.is_available():
            torch.xpu.empty_cache()
        
    except ImportError:
        pass


def _safe_slug(text: str) -> str:
    """Convert arbitrary text to a filesystem-safe slug."""
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text).strip())
    clean = clean.strip("-._")
    return clean or "session"


def _build_session_name(train_cfg: Any) -> str:
    """Create a stable session name for artifacts/logs.

    Prefers the user-specified ``run_name`` when available.
    """
    run_name = getattr(train_cfg, "run_name", None)
    if run_name:
        return _safe_slug(run_name)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    variant = _safe_slug(getattr(train_cfg, "model_variant", "model"))
    adapter = _safe_slug(getattr(train_cfg, "adapter_type", "adapter"))
    return f"{stamp}_{variant}_{adapter}"


def _session_artifact_paths(train_cfg: Any, session_name: str) -> tuple[Path, Path]:
    """Return ``(config_txt_path, ui_log_path)`` for this session."""
    output_dir = Path(getattr(train_cfg, "output_dir", "") or ".").expanduser()
    session_dir = output_dir / "session_logs"
    return (
        session_dir / f"{session_name}_config.txt",
        session_dir / f"{session_name}_ui.log",
    )


def _run_lm_chain(args: argparse.Namespace, train_cfg: Any, session_ui_log_path) -> int:
    """Run the planner LM adapter pipeline as a subprocess.

    A subprocess guarantees a clean VRAM lifecycle on both sides of the
    DiT run and streams its stdout into the same console/GUI log.
    """
    import subprocess

    train_py = Path(__file__).resolve().parents[2] / "train.py"
    lm_out = str(Path(train_cfg.output_dir) / "lm")
    export_name = getattr(args, "lm_export_name", None) or Path(train_cfg.output_dir).name

    cmd = [
        sys.executable, str(train_py), "lm-train", "--plain", "--yes",
        "--checkpoint-dir", str(train_cfg.checkpoint_dir),
        "--model", str(train_cfg.model_variant),
        "--dataset-dir", str(train_cfg.dataset_dir),
        "--output-dir", lm_out,
        "--device", str(train_cfg.device),
        "--precision", str(train_cfg.precision),
        "--lm-size", str(getattr(args, "lm_size", "4B")),
        "--lm-rank", str(getattr(args, "lm_rank", 16)),
        "--lm-alpha", str(getattr(args, "lm_alpha", 32)),
        "--lm-dropout", str(getattr(args, "lm_dropout", 0.05)),
        "--lm-lr", str(getattr(args, "lm_lr", 1e-4)),
        "--lm-epochs", str(getattr(args, "lm_epochs", 4)),
        "--lm-grad-accum", str(getattr(args, "lm_grad_accum", 4)),
        "--lm-max-len", str(getattr(args, "lm_max_len", 8192)),
        "--lm-seed", str(getattr(args, "lm_seed", 42)),
        "--lm-target-loss", str(getattr(args, "lm_target_loss", 0.0)),
        "--lm-export-name", export_name,
        "--lm-export-mode", str(getattr(args, "lm_export_mode", "adapter")),
    ]
    if not getattr(args, "lm_loss_on_cot", True):
        cmd.append("--no-lm-loss-on-cot")
    if getattr(args, "lm_refresh_codes", False):
        cmd.append("--lm-refresh-codes")
    if getattr(args, "lm_models_root", None):
        cmd += ["--lm-models-root", str(args.lm_models_root)]

    show_info(f"Planner LM adapter: launching chained run -> {lm_out}")
    if session_ui_log_path is not None:
        _append_session_log(session_ui_log_path, f"[INFO] Planner LM chain: {' '.join(cmd[2:])}")
    proc = subprocess.run(cmd)
    if session_ui_log_path is not None:
        level = "[OK]" if proc.returncode == 0 else "[WARN]"
        _append_session_log(session_ui_log_path, f"{level} Planner LM chain finished (rc={proc.returncode})")
    return proc.returncode


def _append_session_log(path: Path, msg: str) -> None:
    """Append one timestamped line to the session UI log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def _write_session_config_dump(
    adapter_cfg: Any,
    train_cfg: Any,
    path: Path,
    session_name: str,
    attention_backend: str,
) -> None:
    """Write a human-readable session config snapshot to a TXT file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    adapter_payload = adapter_cfg.to_dict() if hasattr(adapter_cfg, "to_dict") else vars(adapter_cfg)
    train_payload = train_cfg.to_dict() if hasattr(train_cfg, "to_dict") else vars(train_cfg)
    body = (
        f"Session: {session_name}\n"
        f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Attention backend: {attention_backend}\n\n"
        "[Adapter Configuration]\n"
        f"{json.dumps(adapter_payload, indent=2, sort_keys=True, default=str)}\n\n"
        "[Training Configuration]\n"
        f"{json.dumps(train_payload, indent=2, sort_keys=True, default=str)}\n"
    )
    path.write_text(body, encoding="utf-8")


def run_fixed(args: argparse.Namespace) -> int:
    """Execute the fixed (corrected) training subcommand.

    Returns 0 on success, non-zero on failure.
    """
    import torch

    # -- UI setup -------------------------------------------------------------
    from sidestep_engine.ui import set_plain_mode
    from sidestep_engine.ui.banner import show_banner
    from sidestep_engine.ui.config_panel import show_config, confirm_start
    from sidestep_engine.ui.errors import handle_error, show_info
    from sidestep_engine.ui.progress import track_training
    from sidestep_engine.ui.summary import show_summary
    from sidestep_engine.ui.tensorboard_launcher import (
        launch_tensorboard_background,
        should_launch_tensorboard,
    )

    if getattr(args, "plain", False):
        set_plain_mode(True)

    # -- GPU pre-flight --------------------------------------------------------
    if not any([
        torch.cuda.is_available(),
        hasattr(torch, 'mps') and torch.mps.is_available(),
        hasattr(torch, 'xpu') and torch.xpu.is_available()
    ]):
        print("[FAIL] No supported GPU detected. Training requires a capable GPU.", file=sys.stderr)
        return 1

    # -- Matmul precision (matches handler.initialize_service behaviour) ------
    torch.set_float32_matmul_precision("medium")

    # -- Build V2 config objects from CLI args --------------------------------
    try:
        adapter_cfg, train_cfg = build_configs(args)
    except ValueError as exc:
        print(f"[FAIL] Invalid configuration: {exc}", file=sys.stderr)
        return 1

    # -- Dataset pre-flight (before loading the model) -------------------------
    dataset_dir = Path(getattr(train_cfg, "dataset_dir", "") or "")
    if dataset_dir.is_dir():
        pt_files = list(dataset_dir.glob("*.pt"))
        if not pt_files:
            print(
                f"[FAIL] No .pt tensor files found in {dataset_dir}. "
                "Preprocess your audio first.",
                file=sys.stderr,
            )
            return 1

        # Variant mismatch check (ported from ace-lora-trainer)
        meta_path = dataset_dir / "preprocess_meta.json"
        if meta_path.is_file():
            try:
                import json as _json
                _meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                tensor_variant = _meta.get("model_variant", "")
                train_variant = getattr(train_cfg, "model_variant", "")
                if tensor_variant and train_variant and tensor_variant != train_variant:
                    print(
                        f"[WARN] Tensors were preprocessed for '{tensor_variant}' "
                        f"but training targets '{train_variant}'. "
                        "This may produce poor results.",
                        file=sys.stderr,
                    )
            except Exception as e:
                logger.debug("Failed to read preprocess_meta.json: %s", e)

    # -- Optional dependency preflight ---------------------------------------
    from sidestep_engine.ui.dependency_check import (
        ensure_optional_dependencies,
        required_training_optionals,
    )
    ensure_optional_dependencies(
        required_training_optionals(train_cfg),
        interactive=sys.stdin.isatty(),
        allow_install_prompt=not getattr(args, "yes", False),
    )

    # -- Banner (skip if wizard already showed one) ---------------------------
    if not getattr(args, "_from_wizard", False):
        show_banner(
            subcommand="train",
            device=train_cfg.device,
            precision=train_cfg.precision,
        )

    # -- Config summary & confirmation ---------------------------------------
    # When launched from the wizard, the enriched review table was already
    # shown and the user explicitly chose "Start training" — skip the
    # duplicate table and confirmation prompt.
    from_wizard = getattr(args, "_from_wizard", False)
    skip_confirm = from_wizard or getattr(args, "yes", False)
    if not from_wizard:
        show_config(adapter_cfg, train_cfg, subcommand="train")
        if not confirm_start(skip=getattr(args, "yes", False)):
            return 0
    auto_launch_tensorboard = should_launch_tensorboard(
        train_cfg.effective_log_dir,
        default=True,
        skip_prompt=skip_confirm,
        interactive=sys.stdin.isatty(),
    )

    session_name = _build_session_name(train_cfg)
    session_cfg_path: Path | None = None
    session_ui_log_path: Path | None = None
    attention_backend = "unknown"
    try:
        cfg_path, ui_path = _session_artifact_paths(train_cfg, session_name)
        _write_session_config_dump(
            adapter_cfg,
            train_cfg,
            cfg_path,
            session_name=session_name,
            attention_backend="pending",
        )
        _append_session_log(ui_path, f"[INFO] Session created: {session_name}")
        session_cfg_path = cfg_path
        session_ui_log_path = ui_path
        show_info(f"Session: {session_name}")
        show_info(f"Session config: {session_cfg_path}")
        show_info(f"Session UI log: {session_ui_log_path}")
    except Exception as exc:
        show_info(f"Session artifact setup skipped: {exc}")

    # Persist configs to output root for the resume wizard
    try:
        out_root = Path(train_cfg.output_dir).expanduser()
        out_root.mkdir(parents=True, exist_ok=True)
        train_cfg.save_json(out_root / "training_config.json")
        if hasattr(adapter_cfg, "save_json"):
            adapter_cfg.save_json(out_root / "sidestep_adapter_config.json")
    except Exception as exc:
        show_info(f"Config persistence skipped: {exc}")

    if auto_launch_tensorboard:
        launched, launch_msg = launch_tensorboard_background(train_cfg.effective_log_dir)
        show_info(launch_msg)
        if session_ui_log_path is not None:
            level = "[OK]" if launched else "[WARN]"
            _append_session_log(session_ui_log_path, f"{level} {launch_msg}")

    # -- Planner LM chaining: BEFORE DiT training --------
    _lm_when = getattr(args, "lm_train", "off") or "off"
    if _lm_when == "before":
        rc = _run_lm_chain(args, train_cfg, session_ui_log_path)
        if rc != 0:
            show_info(f"[WARN] Planner LM training failed (rc={rc}) — continuing with DiT training")

    model = None
    trainer = None
    try:
        # -- Load model -------------------------------------------------------
        try:
            show_info(f"Loading model (variant={train_cfg.model_variant}, device={train_cfg.device})")
            if session_ui_log_path is not None:
                _append_session_log(
                    session_ui_log_path,
                    f"[INFO] Loading model (variant={train_cfg.model_variant}, device={train_cfg.device})",
                )
            model = load_decoder_for_training(
                checkpoint_dir=train_cfg.checkpoint_dir,
                variant=train_cfg.model_variant,
                device=train_cfg.device,
                precision=train_cfg.precision,
            )
            attention_backend = str(getattr(model, "_side_step_attn_backend", "unknown"))
            if session_cfg_path is not None:
                _write_session_config_dump(
                    adapter_cfg,
                    train_cfg,
                    session_cfg_path,
                    session_name=session_name,
                    attention_backend=attention_backend,
                )
            if session_ui_log_path is not None:
                _append_session_log(
                    session_ui_log_path,
                    f"[INFO] Attention backend selected: {attention_backend}",
                )
        except Exception as exc:
            if session_ui_log_path is not None:
                _append_session_log(session_ui_log_path, f"[FAIL] Model loading failed: {exc}")
            handle_error(exc, context="Model loading", show_traceback=True)
            return 1

        # -- Train ------------------------------------------------------------
        try:
            trainer = FixedLoRATrainer(model, adapter_cfg, train_cfg)

            stats = track_training(
                training_iter=trainer.train(),
                max_epochs=train_cfg.max_epochs,
                device=train_cfg.device,
                attention_backend=attention_backend,
                session_log_path=str(session_ui_log_path) if session_ui_log_path is not None else None,
                session_name=session_name,
            )

            # -- Summary ------------------------------------------------------
            show_summary(
                stats=stats,
                output_dir=train_cfg.output_dir,
                log_dir=str(train_cfg.effective_log_dir),
            )
            if session_ui_log_path is not None:
                _append_session_log(
                    session_ui_log_path,
                    f"[OK] Training summary complete (steps={stats.current_step})",
                )
        except KeyboardInterrupt:
            if session_ui_log_path is not None:
                _append_session_log(session_ui_log_path, "[INFO] Training interrupted by user")
            show_info("Training interrupted by user (Ctrl+C)")
            return 130
        except Exception as exc:
            if session_ui_log_path is not None:
                _append_session_log(session_ui_log_path, f"[FAIL] Training failed: {exc}")
            handle_error(exc, context="Training", show_traceback=True)
            return 1

        # -- Planner LM chaining: AFTER DiT training -----
        if _lm_when == "after":
            # Free the DiT model FIRST — the LM subprocess needs the VRAM.
            trainer = None
            model = None
            _cleanup_gpu()
            rc = _run_lm_chain(args, train_cfg, session_ui_log_path)
            if rc != 0:
                show_info(f"[WARN] Planner LM training failed (rc={rc}) — DiT adapter is unaffected")

        return 0
    finally:
        # Explicitly release GPU memory so the session loop can reuse it.
        del trainer
        del model
        _cleanup_gpu()
