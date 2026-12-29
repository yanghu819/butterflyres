"""Distributed checkpoints for the scaling and Qwen3 experiments."""

import json
from pathlib import Path

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)


def checkpoint_info(out_dir: Path) -> tuple[int, Path]:
    """Resolve a requested checkpoint before allocating the evaluation model."""
    info = json.loads((out_dir / "latest.json").read_text())
    path = Path(info["path"])
    if not (path / ".metadata").is_file():
        raise FileNotFoundError(f"Missing distributed checkpoint metadata at {path}")
    return int(info["step"]), path


def _barrier():
    if dist.is_initialized():
        dist.barrier()


def save_ckpt(out_dir: Path, step: int, model, opt, rank: int):
    """Publish a complete checkpoint before atomically advancing latest.json."""
    target = out_dir / f"ckpt_step_{step:06d}"
    if target.exists():
        # A termination signal can arrive immediately after a periodic save.
        if checkpoint_info(out_dir) == (step, target):
            return
        raise FileExistsError(f"Refusing to replace an existing checkpoint at {target}")

    staging = out_dir / f".{target.name}.tmp"
    if rank == 0:
        staging.mkdir(parents=True, exist_ok=True)
    _barrier()
    weights, optimizer = get_state_dict(model, opt)
    state = {"model": weights, "optimizer": optimizer, "step": step}
    dcp.save(state, checkpoint_id=str(staging))
    _barrier()
    if rank == 0:
        staging.rename(target)
        marker = out_dir / ".latest.json.tmp"
        marker.write_text(json.dumps({"step": step, "path": str(target)}) + "\n")
        marker.replace(out_dir / "latest.json")
    _barrier()


def load_ckpt(out_dir: Path, model, opt) -> int:
    """Start at step zero only when there is no published training checkpoint."""
    if not (out_dir / "latest.json").exists():
        if any(out_dir.glob("ckpt_step_*")):
            raise FileNotFoundError(f"Missing latest.json for existing checkpoints in {out_dir}")
        return 0
    step, path = checkpoint_info(out_dir)
    weights, optimizer = get_state_dict(model, opt)
    state = {"model": weights, "optimizer": optimizer, "step": 0}
    dcp.load(state, checkpoint_id=str(path))
    if state["step"] != step:
        raise ValueError(f"Checkpoint step {state['step']} differs from latest.json step {step}")
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    _barrier()
    return step


def load_eval_checkpoint(model, checkpoint: tuple[int, Path]) -> int:
    """Load only the model and step for evaluation."""
    step, path = checkpoint
    state = {"model": get_model_state_dict(model), "step": 0}
    dcp.load(state, checkpoint_id=str(path))
    if state["step"] != step:
        raise ValueError(f"Checkpoint step {state['step']} differs from latest.json step {step}")
    set_model_state_dict(model, state["model"])
    return step
