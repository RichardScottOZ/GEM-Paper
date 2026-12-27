"""
Stage 3: GEM unified multi-task adversarial fine-tuning (Sec. 3.4 & Fig. 1c).

Supports:
  - Unified multi-task + instance-level prompting (`--task mixed`, default per Eq. 1)
    or single-task training (`--task fault|horizon|channel|karst|rgt|prop`).
  - Both architectural presets (`--preset light` ~67.5M, `--preset base` ~0.671B)
    or explicit `--config <yaml>`.
  - Multi-GPU DDP via `torchrun --nproc_per_node=8 scripts/train_finetune.py ...`
  - Mixed precision via `--amp bf16|fp16|none` and Stage 2 gradient checkpointing.

Loss Eq. (6):  L_GEM = alpha * L1 + 0.01 * L_SAP + L_adv + L_LPIPS
               alpha cosine-annealed 30.0 -> 2.0; TTUR Adam (G 1e-3, D 4e-3, betas=(0, 0.9)).
               Per Fig. 1c, L_SAP and L_LPIPS are selectively applied to dense items
               (RGT / property) inside mixed batches while sparse masks use L1 + L_adv.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.loader import load_config
from data.prompts import PromptConfig, PromptSampler
from data.synthetic import SyntheticGEMDataset
from losses import GEMGeneratorLoss, RelativisticGANLosses, SAPLoss, SliceLPIPSLoss, cosine_alpha
from models.backbone import load_pretrained_encoder
from models.discriminator import PatchDiscriminator3D
from models.gem import GEM_PRESETS, GEMGenerator
from models.perceptual import SAP_PRESETS, StructureAwarePerceptualNet
from utils.distributed import (
    DistInfo,
    amp_autocast,
    cleanup_distributed,
    init_distributed,
    make_grad_scaler,
    per_rank_batch_size,
    seed_everything,
    unwrap_model,
    wrap_ddp,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Path to YAML config (e.g. configs/gem_light.yaml)")
    ap.add_argument("--preset", default="base", choices=["light", "base"])
    ap.add_argument("--out_dir", default="./ckpts_finetune")
    ap.add_argument("--task", default=None,
                    choices=["mixed", "fault", "horizon", "channel", "karst", "rgt", "prop"],
                    help="Default 'mixed' trains one unified model across all tasks & instances")
    ap.add_argument("--pretrain_ckpt", default="")
    ap.add_argument("--sap_ckpt", default="")
    ap.add_argument("--total_iters", type=int, default=None)
    ap.add_argument("--stage1_iters", type=int, default=None)
    ap.add_argument("--stage1_shape", type=int, nargs=3, default=None)
    ap.add_argument("--stage2_shape", type=int, nargs=3, default=None)
    ap.add_argument("--batch", type=int, default=None, help="Global batch size (split across DDP ranks)")
    ap.add_argument("--g_lr", type=float, default=None)
    ap.add_argument("--d_lr", type=float, default=None)
    ap.add_argument("--alpha_start", type=float, default=None)
    ap.add_argument("--alpha_end", type=float, default=None)
    ap.add_argument("--sap_weight", type=float, default=None)
    ap.add_argument("--lpips_slices", type=int, default=None)
    ap.add_argument("--amp", default=None, choices=["none", "fp16", "bf16"])
    ap.add_argument("--checkpoint", action="store_true",
                    help="Enable PyTorch gradient checkpointing from Stage 1 onward")
    ap.add_argument("--no_instance", action="store_true",
                    help="Disable instance-level sampling for structural/geobody tasks")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="Tiny smoke-test run.")
    return ap.parse_args()


def make_loader(
    task: str,
    shape,
    local_batch: int,
    n_workers: int,
    num_struct_classes: int,
    instance_level: bool,
    dist_info: DistInfo,
):
    ds = SyntheticGEMDataset(
        n_samples=10_000,
        task=task,
        shape=tuple(shape),
        instance_level=instance_level,
        return_struct_label=True,
        num_struct_classes=num_struct_classes,
    )
    sampler = (
        DistributedSampler(ds, num_replicas=dist_info.world_size, rank=dist_info.rank, shuffle=True, drop_last=True)
        if dist_info.distributed
        else None
    )
    dl = DataLoader(
        ds,
        batch_size=local_batch,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=n_workers,
        drop_last=True,
        pin_memory=(dist_info.device.type == "cuda"),
    )
    return dl, sampler


def random_transpose_HW(image: torch.Tensor, y: torch.Tensor, struct: torch.Tensor) -> tuple:
    """Randomly swap inline (H) and crossline (W) axes for augmentation."""
    if random.random() < 0.5:
        image = image.transpose(-2, -1).contiguous()
        y = y.transpose(-2, -1).contiguous()
        struct = struct.transpose(-2, -1).contiguous()
    return image, y, struct


def set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def main():
    args = parse_args()
    dist_info = init_distributed()
    seed_everything(args.seed, rank=dist_info.rank)

    try:
        cfg = load_config(args.config, args.preset)
        mcfg = dict(cfg.get("model", {}))
        pcfg = dict(cfg.get("perceptual", {}))
        ft = cfg.get("finetune", {})

        task = args.task if args.task is not None else ft.get("task", "mixed")
        stage1_iters = args.stage1_iters if args.stage1_iters is not None else ft.get("stage1_iters", 300_000)
        stage2_iters = ft.get("stage2_iters", 200_000)
        total_iters = args.total_iters if args.total_iters is not None else (stage1_iters + stage2_iters)
        stage1_shape = tuple(args.stage1_shape) if args.stage1_shape is not None else tuple(ft.get("stage1_size", [128, 320, 400]))
        stage2_shape = tuple(args.stage2_shape) if args.stage2_shape is not None else tuple(ft.get("stage2_size", [128, 512, 512]))
        stage2_ckpt = bool(ft.get("stage2_checkpoint", True))
        global_batch = args.batch if args.batch is not None else ft.get("batch_size", 8)
        g_lr = args.g_lr if args.g_lr is not None else ft.get("g_lr", 1e-3)
        d_lr = args.d_lr if args.d_lr is not None else ft.get("d_lr", 4e-3)
        betas = tuple(ft.get("betas", [0.0, 0.9]))
        alpha_start = args.alpha_start if args.alpha_start is not None else ft.get("alpha_start", 30.0)
        alpha_end = args.alpha_end if args.alpha_end is not None else ft.get("alpha_end", 2.0)
        sap_weight = args.sap_weight if args.sap_weight is not None else ft.get("sap_weight", 0.01)
        lpips_slices = args.lpips_slices if args.lpips_slices is not None else ft.get("lpips_slices_per_axis", 2)
        amp_mode = args.amp if args.amp is not None else ft.get("amp", "none")
        prompt_channels = mcfg.get("prompt_channels", 5)
        num_struct_classes = pcfg.get("num_classes", 4)
        instance_level = not args.no_instance
        num_workers = args.num_workers

        if args.smoke:
            mcfg.update(GEM_PRESETS["tiny"])
            mcfg["preset"] = "tiny"
            pcfg.update(SAP_PRESETS["tiny"])
            pcfg["preset"] = "tiny"
            total_iters, stage1_iters = 3, 2
            stage1_shape, stage2_shape = (32, 32, 32), (32, 32, 32)
            global_batch = max(2, dist_info.world_size * 2) if task == "mixed" else max(1, dist_info.world_size)
            num_workers = 0
            if args.amp is None:
                amp_mode = "none"
            args.log_every, args.save_every = 1, 3

        local_batch = per_rank_batch_size(global_batch, dist_info.world_size)
        if dist_info.is_main:
            os.makedirs(args.out_dir, exist_ok=True)

        # Unified multi-task & property models use a linear output head (no sigmoid saturation);
        # single-task binary/RGT runs can optionally keep sigmoid.
        out_activation = None if task in ("mixed", "prop") else "sigmoid"
        mcfg["out_activation"] = out_activation

        G = GEMGenerator.from_config(
            {"model": mcfg},
            image_channels=1,
            prompt_channels=prompt_channels,
            out_channels=1,
            out_activation=out_activation,
            use_checkpoint=bool(args.checkpoint or mcfg.get("use_checkpoint", False)),
        ).to(dist_info.device)

        D = PatchDiscriminator3D(image_channels=1, y_channels=1).to(dist_info.device)
        g_params = G.count_parameters()

        # Load pretrained SparK encoder safely before DDP wrapping
        if args.pretrain_ckpt and os.path.isfile(args.pretrain_ckpt):
            ckpt = torch.load(args.pretrain_ckpt, map_location="cpu", weights_only=False)
            missing, unexpected = load_pretrained_encoder(G.backbone, ckpt["encoder"])
            if dist_info.is_main:
                print(f"[finetune] loaded pretrain encoder from {args.pretrain_ckpt} "
                      f"(missing={len(missing)}, unexpected={len(unexpected)})")

        G = wrap_ddp(G, dist_info)
        D = wrap_ddp(D, dist_info)

        if dist_info.is_main:
            print(
                f"[finetune] preset={mcfg.get('preset')} task={task} instance={instance_level} "
                f"G_params={g_params/1e6:.2f}M batch={local_batch}x{dist_info.world_size} "
                f"amp={amp_mode} device={dist_info.device}"
            )

        # Frozen SAP-Net (never wrapped in DDP since it has no trainable params)
        need_dense_losses = task in ("mixed", "rgt", "prop")
        sap_loss = None
        lpips_loss = None
        if need_dense_losses:
            sap_net = StructureAwarePerceptualNet.from_config(
                {"perceptual": pcfg},
                in_channels=1,
                num_classes=num_struct_classes,
            ).to(dist_info.device)
            if args.sap_ckpt and os.path.isfile(args.sap_ckpt):
                ckpt = torch.load(args.sap_ckpt, map_location="cpu", weights_only=False)
                missing, unexpected = sap_net.load_state_dict(ckpt["model"], strict=False)
                if dist_info.is_main:
                    print(f"[finetune] loaded SAP-Net from {args.sap_ckpt} "
                          f"(missing={len(missing)}, unexpected={len(unexpected)})")
            sap_net.freeze()
            sap_loss = SAPLoss(perceptual_net=sap_net, num_classes=num_struct_classes)
            lpips_loss = SliceLPIPSLoss(n_slices_per_axis=lpips_slices)

        G_loss_fn = GEMGeneratorLoss(
            sap_loss=sap_loss, lpips_loss=lpips_loss, sap_weight=sap_weight
        ).to(dist_info.device)
        rel = RelativisticGANLosses()

        opt_G = optim.Adam(G.parameters(), lr=g_lr, betas=betas)
        opt_D = optim.Adam(D.parameters(), lr=d_lr, betas=betas)
        scaler_G = make_grad_scaler(amp_mode, dist_info.device)
        scaler_D = make_grad_scaler(amp_mode, dist_info.device)

        prompt_sampler = PromptSampler(PromptConfig(prompt_channels=prompt_channels))

        loader, sampler = make_loader(
            task, stage1_shape, local_batch, num_workers, num_struct_classes, instance_level, dist_info
        )
        epoch = 0
        if sampler is not None:
            sampler.set_epoch(epoch)
        data_iter = iter(loader)
        current_stage = 1
        t0 = time.time()

        for it in range(1, total_iters + 1):
            if current_stage == 1 and it > stage1_iters:
                if dist_info.is_main:
                    print(f"[finetune] switching to stage 2: shape={stage2_shape}, checkpointing={stage2_ckpt}")
                if stage2_ckpt:
                    unwrap_model(G).set_checkpointing(True)
                loader, sampler = make_loader(
                    task, stage2_shape, local_batch, num_workers, num_struct_classes, instance_level, dist_info
                )
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                data_iter = iter(loader)
                current_stage = 2

            try:
                batch_data = next(data_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                data_iter = iter(loader)
                batch_data = next(data_iter)

            image = batch_data["image"].to(dist_info.device, non_blocking=True)
            y_true = batch_data["y"].to(dist_info.device, non_blocking=True)
            struct_label = batch_data["struct_label"].to(dist_info.device, non_blocking=True)
            is_dense = batch_data["is_dense"].to(dist_info.device, non_blocking=True)
            batch_tasks = batch_data["task"]  # List[str] of length local_batch

            image, y_true, struct_label = random_transpose_HW(image, y_true, struct_label)

            with torch.no_grad():
                y_part = prompt_sampler.sample_for_batch(y_true, batch_tasks).to(dist_info.device)

            # ---- 1) Discriminator step ----
            set_requires_grad(D, True)
            with torch.no_grad(), amp_autocast(amp_mode, dist_info.device):
                y_fake_det = G(image, y_part)

            opt_D.zero_grad(set_to_none=True)
            with amp_autocast(amp_mode, dist_info.device):
                c_real = D(image, y_true)
                c_fake = D(image, y_fake_det)
                loss_D = rel.discriminator(c_real, c_fake)
            scaler_D.scale(loss_D).backward()
            scaler_D.step(opt_D)
            scaler_D.update()

            # ---- 2) Generator step (freeze D params to avoid unnecessary DDP grad sync) ----
            set_requires_grad(D, False)
            opt_G.zero_grad(set_to_none=True)
            alpha = cosine_alpha(it - 1, total_iters, start=alpha_start, end=alpha_end)
            with amp_autocast(amp_mode, dist_info.device):
                y_fake = G(image, y_part)
                c_real2 = D(image, y_true).detach()
                c_fake2 = D(image, y_fake)
                loss_G, logs = G_loss_fn(
                    y_hat=y_fake,
                    y_true=y_true,
                    c_real=c_real2,
                    c_fake=c_fake2,
                    alpha=alpha,
                    struct_label=struct_label,
                    is_dense=is_dense,
                )
            scaler_G.scale(loss_G).backward()
            scaler_G.step(opt_G)
            scaler_G.update()

            if dist_info.is_main and it % args.log_every == 0:
                dt = time.time() - t0
                task_summary = ",".join(batch_tasks[:4])
                print(
                    f"[ft][stage {current_stage}][it {it}/{total_iters}][{task_summary}] "
                    f"L_D={loss_D.item():.3f} L_G={logs['L_total'].item():.3f} "
                    f"L1={logs['L1'].item():.3f} SAP={logs['L_SAP'].item():.3f} "
                    f"LPIPS={logs['L_LPIPS'].item():.3f} adv={logs['L_adv_G'].item():.3f} "
                    f"alpha={alpha:.2f} time={dt:.1f}s"
                )

            if dist_info.is_main and (it % args.save_every == 0 or it == total_iters):
                path = os.path.join(args.out_dir, f"gem_ft_it{it:07d}.pt")
                torch.save({
                    "iter": it,
                    "generator": unwrap_model(G).state_dict(),
                    "discriminator": unwrap_model(D).state_dict(),
                    "model_cfg": mcfg,
                    "task": task,
                    "args": vars(args),
                }, path)
                print(f"[ft] saved {path}")
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
