"""Single-run training entry point for modular arithmetic grokking experiments."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from src.analysis.metrics import compute_delay_metrics, load_jsonl
from src.data import OpType, make_dataset
from src.model import DecoderTransformer, TransformerConfig

DEFAULT_CONFIG: dict[str, Any] = {
    "p": 97,
    "op": "add",
    "train_frac": 0.3,
    "seed": 0,
    "n_layers": 2,
    "d_model": 128,
    "n_heads": 4,
    "d_mlp": 512,
    "dropout": 0.0,
    "optimizer": "adamw",
    "lr": 1e-3,
    "lr_schedule": "constant",
    "min_lr_ratio": 0.01,
    "grad_clip_norm": None,
    "betas": [0.9, 0.98],
    "momentum": 0.9,
    "weight_decay": 1.0,
    "warmup_steps": 10,
    "max_steps": 100_000,
    "eval_every": 100,
    "save_log_checkpoints": False,
    "num_log_checkpoints": 40,
    "device": "auto",
    "output_root": "results/runs",
}


def resolve_device(requested: str) -> torch.device:
    """Resolve training device."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def compute_log_checkpoint_steps(max_steps: int, num_checkpoints: int = 40) -> set[int]:
    """Generate ~num_checkpoints logarithmically spaced steps from 0 to max_steps."""
    if max_steps <= 0:
        return {0}
    steps = {0, max_steps}
    # Log-spaced from 10 to max_steps (or 1 to max_steps)
    log_min = 0.0
    log_max = math.log10(max_steps)
    for i in range(num_checkpoints):
        frac = i / max(1, num_checkpoints - 1)
        val = int(round(10 ** (log_min + frac * (log_max - log_min))))
        # Snap near eval_every or keep exact step; exact step is fine since eval uses model.eval()
        steps.add(min(max_steps, max(0, val)))
    return steps


def compute_param_l2_norm(model: torch.nn.Module) -> float:
    """Compute global L2 norm of all model parameters (accumulated in Python float64)."""
    sq_sum = 0.0
    with torch.no_grad():
        for param in model.parameters():
            sq_sum += float(param.detach().pow(2).sum().item())
    return math.sqrt(sq_sum)


def evaluate(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    """Evaluate full-batch cross-entropy loss and accuracy at the final token position."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model(x)[:, -1, :]
        loss = float(F.cross_entropy(logits, y).item())
        acc = float((logits.argmax(dim=-1) == y).to(torch.float32).mean().item())
    if was_training:
        model.train()
    return loss, acc


def build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    """Construct configured optimizer (adamw, adam, or sgd)."""
    opt_name = str(cfg["optimizer"]).lower()
    lr = float(cfg["lr"])
    wd = float(cfg["weight_decay"])
    betas = tuple(float(b) for b in cfg["betas"])

    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, weight_decay=wd)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas)
    if opt_name == "sgd":
        momentum = float(cfg.get("momentum", 0.9))
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


def build_run_id(cfg: dict[str, Any]) -> str:
    """Create a descriptive default run_id."""
    op = cfg["op"]
    opt = cfg["optimizer"]
    wd = cfg["weight_decay"]
    frac = cfg["train_frac"]
    seed = cfg["seed"]
    steps = cfg["max_steps"]
    drop = cfg.get("dropout", 0.0)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = f"{op}_{opt}_wd{wd}_frac{frac}_s{seed}_steps{steps}"
    if float(drop) > 0.0:
        base += f"_drop{drop}"
    return f"{base}_{ts}"


def save_checkpoint(
    path: Path,
    *,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    cfg: dict[str, Any],
) -> None:
    """Persist training state checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": cfg,
    }
    torch.save(payload, path)


def run_training(cfg: dict[str, Any], run_id: str | None = None, allow_resume: bool = False) -> Path:
    """Execute a single training run and write config.yaml, metrics.jsonl, and checkpoints."""
    torch.set_default_dtype(torch.float32)

    resolved_cfg = dict(DEFAULT_CONFIG)
    resolved_cfg.update(cfg)

    resolved_run_id = run_id or resolved_cfg.get("run_id") or build_run_id(resolved_cfg)
    resolved_cfg["run_id"] = resolved_run_id

    output_root = Path(resolved_cfg["output_root"])
    run_dir = output_root / resolved_run_id

    metrics_path = run_dir / "metrics.jsonl"
    config_path = run_dir / "config.yaml"
    meta_path = run_dir / "meta.json"
    ckpt_dir = run_dir / "checkpoints"
    latest_ckpt_path = ckpt_dir / "latest.pt"

    resuming = False
    if run_dir.exists():
        if allow_resume and latest_ckpt_path.exists() and metrics_path.exists():
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    old_meta = json.load(f)
                if old_meta.get("status") == "completed":
                    return run_dir
            resuming = True
        else:
            raise FileExistsError(
                f"Run directory already exists and will not be overwritten: {run_dir}. "
                "Use a new run_id."
            )

    run_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(str(resolved_cfg["device"]))
    resolved_cfg["resolved_device"] = str(device)

    seed = int(resolved_cfg["seed"])
    p = int(resolved_cfg["p"])
    op: OpType = resolved_cfg["op"]
    train_frac = float(resolved_cfg["train_frac"])

    # Deterministic dataset split on CPU
    ds = make_dataset(p=p, op=op, train_frac=train_frac, seed=seed)

    # Deterministic model initialization on CPU before moving to device
    torch.manual_seed(seed)
    model_cfg = TransformerConfig(
        vocab_size=ds.vocab_size,
        seq_len=4,
        n_layers=int(resolved_cfg["n_layers"]),
        d_model=int(resolved_cfg["d_model"]),
        n_heads=int(resolved_cfg["n_heads"]),
        d_mlp=int(resolved_cfg["d_mlp"]),
        dropout=float(resolved_cfg["dropout"]),
    )
    model = DecoderTransformer(model_cfg)
    for param in model.parameters():
        if param.dtype != torch.float32:
            raise TypeError(f"Expected float32 parameter, got {param.dtype}")

    model = model.to(device)
    train_x = ds.train_x.to(device)
    train_y = ds.train_y.to(device)
    test_x = ds.test_x.to(device)
    test_y = ds.test_y.to(device)

    optimizer = build_optimizer(model, resolved_cfg)
    warmup_steps = int(resolved_cfg["warmup_steps"])
    max_steps = int(resolved_cfg["max_steps"])
    lr_schedule = str(resolved_cfg.get("lr_schedule", "constant")).lower()
    min_lr_ratio = float(resolved_cfg.get("min_lr_ratio", 0.01))
    grad_clip_norm = resolved_cfg.get("grad_clip_norm", None)
    if grad_clip_norm is not None:
        grad_clip_norm = float(grad_clip_norm)

    if lr_schedule == "cosine":
        def _cosine_lambda(s: int) -> float:
            if warmup_steps > 0 and s < warmup_steps:
                return float(s + 1) / float(warmup_steps)
            denom = max(1, max_steps - warmup_steps)
            progress = min(1.0, max(0.0, float(s - warmup_steps) / float(denom)))
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

        scheduler: torch.optim.lr_scheduler.LRScheduler | None = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=_cosine_lambda,
        )
    elif lr_schedule == "constant":
        if warmup_steps > 0:
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda s: min(1.0, float(s + 1) / float(warmup_steps)),
            )
        else:
            scheduler = None
    else:
        raise ValueError(f"Unsupported lr_schedule: {lr_schedule}")
    eval_every = int(resolved_cfg["eval_every"])
    save_log_ckpts = bool(resolved_cfg.get("save_log_checkpoints", False))
    log_ckpt_steps = (
        compute_log_checkpoint_steps(max_steps, int(resolved_cfg.get("num_log_checkpoints", 40)))
        if save_log_ckpts
        else set()
    )

    start_step = 0
    if resuming:
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt["step"])
        # Trim any metrics lines beyond start_step to avoid duplicates on resume
        existing_records = load_jsonl(metrics_path)
        kept = [r for r in existing_records if int(r["step"]) <= start_step]
        with open(metrics_path, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
    else:
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(resolved_cfg, f, sort_keys=False, allow_unicode=True)

    meta_init = {
        "run_id": resolved_run_id,
        "status": "running",
        "device": str(device),
        "param_count": model.count_parameters(),
        "n_train": int(ds.train_x.shape[0]),
        "n_test": int(ds.test_x.shape[0]),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_init, f, indent=2)

    t0 = time.perf_counter()

    def log_step(step_idx: int, mf: Any) -> None:
        tr_loss, tr_acc = evaluate(model, train_x, train_y)
        te_loss, te_acc = evaluate(model, test_x, test_y)
        p_norm = compute_param_l2_norm(model)
        row = {
            "step": step_idx,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "test_loss": te_loss,
            "test_acc": te_acc,
            "param_norm": p_norm,
        }
        mf.write(json.dumps(row) + "\n")
        mf.flush()

    mode = "a" if resuming else "w"
    with open(metrics_path, mode, encoding="utf-8") as mf:
        if not resuming:
            log_step(0, mf)
            if 0 in log_ckpt_steps:
                save_checkpoint(
                    ckpt_dir / "step_000000.pt",
                    step=0,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    cfg=resolved_cfg,
                )

        model.train()
        for step in range(start_step + 1, max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x)[:, -1, :]
            loss = F.cross_entropy(logits, train_y)
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            if step % eval_every == 0:
                log_step(step, mf)
                # Periodic latest checkpoint for crash/resume safety in long sweeps
                if step % 10_000 == 0 and step < max_steps:
                    save_checkpoint(
                        latest_ckpt_path,
                        step=step,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        cfg=resolved_cfg,
                    )

            if step in log_ckpt_steps:
                save_checkpoint(
                    ckpt_dir / f"step_{step:06d}.pt",
                    step=step,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    cfg=resolved_cfg,
                )

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    steps_done = max(1, max_steps - start_step)

    save_checkpoint(
        ckpt_dir / "final.pt",
        step=max_steps,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        cfg=resolved_cfg,
    )
    if latest_ckpt_path.exists():
        latest_ckpt_path.unlink()

    records = load_jsonl(metrics_path)
    delay_stats = compute_delay_metrics(records)
    meta_done = {
        **meta_init,
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": elapsed,
        "ms_per_step": (elapsed * 1000.0) / steps_done,
        **delay_stats,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_done, f, indent=2)

    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a modular-arithmetic grokking model.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--run-id", type=str, default=None, help="Explicit unique run_id.")
    parser.add_argument("--op", type=str, default=None, choices=["add", "sub", "div", "poly"])
    parser.add_argument("--optimizer", type=str, default=None, choices=["adamw", "adam", "sgd"])
    parser.add_argument("--wd", type=float, default=None, help="Weight decay override.")
    parser.add_argument("--frac", type=float, default=None, help="Train fraction override.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override.")
    parser.add_argument("--lr-schedule", type=str, default=None, choices=["constant", "cosine"], help="LR schedule.")
    parser.add_argument("--min-lr-ratio", type=float, default=None, help="Minimum LR ratio for cosine schedule.")
    parser.add_argument("--grad-clip-norm", type=float, default=None, help="Optional global gradient L2 clip norm.")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout override.")
    parser.add_argument("--momentum", type=float, default=None, help="SGD momentum override.")
    parser.add_argument("--max-steps", type=int, default=None, help="Max training steps override.")
    parser.add_argument("--eval-every", type=int, default=None, help="Eval frequency override.")
    parser.add_argument("--device", type=str, default=None, help="Device: auto, cpu, mps, cuda.")
    parser.add_argument("--output-root", type=str, default=None, help="Output root for runs.")
    parser.add_argument("--save-log-checkpoints", action="store_true", help="Save ~40 log-spaced checkpoints.")
    parser.add_argument("--allow-resume", action="store_true", help="Resume incomplete run if latest.pt exists.")
    parser.add_argument("--num-threads", type=int, default=None, help="torch.set_num_threads value.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_threads is not None:
        torch.set_num_threads(args.num_threads)

    cfg: dict[str, Any] = {}
    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
            cfg.update(loaded)

    overrides = {
        "op": args.op,
        "optimizer": args.optimizer,
        "weight_decay": args.wd,
        "train_frac": args.frac,
        "seed": args.seed,
        "lr": args.lr,
        "lr_schedule": args.lr_schedule,
        "min_lr_ratio": args.min_lr_ratio,
        "grad_clip_norm": args.grad_clip_norm,
        "dropout": args.dropout,
        "momentum": args.momentum,
        "max_steps": args.max_steps,
        "eval_every": args.eval_every,
        "device": args.device,
        "output_root": args.output_root,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if args.save_log_checkpoints:
        cfg["save_log_checkpoints"] = True

    run_dir = run_training(cfg, run_id=args.run_id, allow_resume=args.allow_resume)
    print(f"Completed run: {run_dir}")


if __name__ == "__main__":
    main()
