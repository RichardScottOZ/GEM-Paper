"""
Distributed Data Parallel (DDP / torchrun) and Mixed Precision (AMP) helpers.

Works seamlessly in three modes with zero code changes in training loops:
  1. Single CPU or single GPU (`python scripts/train_*.py ...`)
  2. Multi-GPU DDP (`torchrun --nproc_per_node=8 scripts/train_*.py ...`)
  3. Mixed precision via `--amp bf16` (recommended on H20/A100/H100) or `--amp fp16`
"""
from __future__ import annotations

import contextlib
import os
import random
import warnings
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass
class DistInfo:
    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed() -> DistInfo:
    """Initialize torch.distributed when launched via `torchrun`, else single-device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        use_cuda = torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
        return DistInfo(
            distributed=True,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            device=device,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return DistInfo(
        distributed=False,
        rank=0,
        local_rank=0,
        world_size=1,
        device=device,
    )


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def seed_everything(seed: int, rank: int = 0) -> None:
    s = seed + rank
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def wrap_ddp(
    model: nn.Module,
    dist_info: DistInfo,
    find_unused_parameters: bool = False,
) -> nn.Module:
    if not dist_info.distributed:
        return model
    if dist_info.device.type == "cuda":
        return DDP(
            model,
            device_ids=[dist_info.local_rank],
            output_device=dist_info.local_rank,
            find_unused_parameters=find_unused_parameters,
        )
    return DDP(model, find_unused_parameters=find_unused_parameters)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def per_rank_batch_size(global_batch: int, world_size: int) -> int:
    """Split global batch size evenly across DDP ranks (minimum 1 per rank)."""
    if world_size <= 1:
        return global_batch
    if global_batch < world_size:
        warnings.warn(
            f"Global batch size ({global_batch}) < world_size ({world_size}); "
            f"clamping per-rank batch size to 1 (effective global batch = {world_size}).",
            RuntimeWarning,
            stacklevel=2,
        )
        return 1
    if global_batch % world_size != 0:
        warnings.warn(
            f"Global batch size ({global_batch}) is not divisible by world_size ({world_size}); "
            f"using floor division ({global_batch // world_size} per rank).",
            RuntimeWarning,
            stacklevel=2,
        )
    return global_batch // world_size


# --------------------------------------------------------------------------- #
# Automatic Mixed Precision (AMP)
# --------------------------------------------------------------------------- #
class _NoOpGradScaler:
    """Zero-overhead passthrough scaler for FP32, BF16, and CPU runs."""

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        pass

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        pass


def resolve_amp(amp_mode: Optional[str], device: torch.device):
    """Resolve CLI/config amp setting ('none'|'fp16'|'bf16') into (enabled, dtype)."""
    mode = (amp_mode or "none").lower()
    if mode in ("none", "off", "fp32", "false"):
        return False, torch.float32
    if mode == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            warnings.warn(
                "CUDA device does not natively support bf16; falling back to fp16.",
                RuntimeWarning,
                stacklevel=2,
            )
            return True, torch.float16
        return True, torch.bfloat16
    if mode == "fp16":
        if device.type != "cuda":
            warnings.warn(
                "AMP fp16 is only supported on CUDA; falling back to bf16 on CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            return True, torch.bfloat16
        return True, torch.float16
    raise ValueError(f"Unknown amp mode '{amp_mode}'. Choose from 'none', 'fp16', 'bf16'.")


@contextlib.contextmanager
def amp_autocast(amp_mode: Optional[str], device: torch.device) -> Iterator[None]:
    enabled, dtype = resolve_amp(amp_mode, device)
    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
        yield


def make_grad_scaler(amp_mode: Optional[str], device: torch.device):
    """Return a CUDA GradScaler for fp16, or a no-op scaler for fp32/bf16/CPU."""
    enabled, dtype = resolve_amp(amp_mode, device)
    if enabled and dtype == torch.float16 and device.type == "cuda":
        return torch.amp.GradScaler("cuda", enabled=True)
    return _NoOpGradScaler()
