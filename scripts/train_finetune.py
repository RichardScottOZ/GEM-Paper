"""
Stage 3: GEM adversarial fine-tuning (Sec. 3.4).

Supports both presets via `--preset light|base` or `--config <yaml>`:
    - Base  (~0.67B): configs/gem_base.yaml
        * Stage 1: 300k iters @ 128 x 320 x 400, batch 8
        * Stage 2: 200k iters @ 128 x 512 x 512, PyTorch checkpoint mode
    - Light (~67M)  : configs/gem_light.yaml
        * Stage 1: 60k iters @ 96 x 160 x 160, batch 2
        * Stage 2: 40k iters @ 128 x 256 x 256, PyTorch checkpoint mode

Loss Eq. (6):  L_GEM = alpha * L1 + 0.01 * L_SAP + L_adv + L_LPIPS
               alpha cosine-annealed 30.0 -> 2.0; TTUR Adam (G 1e-3, D 4e-3, betas=(0, 0.9)).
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.loader import load_config
from data.prompts import PromptConfig, PromptSampler
from data.synthetic import SyntheticGEMDataset
from losses import GEMGeneratorLoss, RelativisticGANLosses, SAPLoss, SliceLPIPSLoss, cosine_alpha
from models.backbone import load_pretrained_encoder
from models.discriminator import PatchDiscriminator3D
from models.gem import GEM_PRESETS, GEMGenerator
from models.perceptual import SAP_PRESETS, StructureAwarePerceptualNet


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Path to YAML config (e.g. configs/gem_light.yaml)")
    ap.add_argument("--preset", default="base", choices=["light", "base"])
    ap.add_argument("--out_dir", default="./ckpts_finetune")
    ap.add_argument("--task", default="rgt",
                    choices=["fault", "channel", "karst", "rgt", "prop"])
    ap.add_argument("--pretrain_ckpt", default="")
    ap.add_argument("--sap_ckpt", default="")
    ap.add_argument("--total_iters", type=int, default=None)
    ap.add_argument("--stage1_iters", type=int, default=None)
    ap.add_argument("--stage1_shape", type=int, nargs=3, default=None)  # D H W
    ap.add_argument("--stage2_shape", type=int, nargs=3, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--g_lr", type=float, default=None)
    ap.add_argument("--d_lr", type=float, default=None)
    ap.add_argument("--alpha_start", type=float, default=None)
    ap.add_argument("--alpha_end", type=float, default=None)
    ap.add_argument("--sap_weight", type=float, default=None)
    ap.add_argument("--lpips_slices", type=int, default=None)
    ap.add_argument("--checkpoint", action="store_true",
                    help="Enable PyTorch gradient checkpointing from Stage 1 onward")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="Tiny smoke-test run.")
    return ap.parse_args()


def make_loader(task: str, shape, batch: int, n_workers: int, num_struct_classes: int) -> DataLoader:
    ds = SyntheticGEMDataset(
        n_samples=10_000,
        task=task,
        shape=tuple(shape),
        return_struct_label=True,
        num_struct_classes=num_struct_classes,
    )
    return DataLoader(ds, batch_size=batch, shuffle=True, num_workers=n_workers,
                      drop_last=True, pin_memory=torch.cuda.is_available())


def random_transpose_HW(image: torch.Tensor, y: torch.Tensor, struct: torch.Tensor) -> tuple:
    """Randomly swap inline (H) and crossline (W) axes for augmentation."""
    if random.random() < 0.5:
        image = image.transpose(-2, -1).contiguous()
        y = y.transpose(-2, -1).contiguous()
        struct = struct.transpose(-2, -1).contiguous()
    return image, y, struct


def main():
    args = parse_args()
    cfg = load_config(args.config, args.preset)
    mcfg = dict(cfg.get("model", {}))
    pcfg = dict(cfg.get("perceptual", {}))
    ft = cfg.get("finetune", {})

    stage1_iters = args.stage1_iters if args.stage1_iters is not None else ft.get("stage1_iters", 300_000)
    stage2_iters = ft.get("stage2_iters", 200_000)
    total_iters = args.total_iters if args.total_iters is not None else (stage1_iters + stage2_iters)
    stage1_shape = tuple(args.stage1_shape) if args.stage1_shape is not None else tuple(ft.get("stage1_size", [128, 320, 400]))
    stage2_shape = tuple(args.stage2_shape) if args.stage2_shape is not None else tuple(ft.get("stage2_size", [128, 512, 512]))
    stage2_ckpt = bool(ft.get("stage2_checkpoint", True))
    batch = args.batch if args.batch is not None else ft.get("batch_size", 8)
    g_lr = args.g_lr if args.g_lr is not None else ft.get("g_lr", 1e-3)
    d_lr = args.d_lr if args.d_lr is not None else ft.get("d_lr", 4e-3)
    betas = tuple(ft.get("betas", [0.0, 0.9]))
    alpha_start = args.alpha_start if args.alpha_start is not None else ft.get("alpha_start", 30.0)
    alpha_end = args.alpha_end if args.alpha_end is not None else ft.get("alpha_end", 2.0)
    sap_weight = args.sap_weight if args.sap_weight is not None else ft.get("sap_weight", 0.01)
    lpips_slices = args.lpips_slices if args.lpips_slices is not None else ft.get("lpips_slices_per_axis", 2)
    prompt_channels = mcfg.get("prompt_channels", 5)
    num_struct_classes = pcfg.get("num_classes", 4)
    num_workers = args.num_workers

    if args.smoke:
        mcfg.update(GEM_PRESETS["tiny"])
        mcfg["preset"] = "tiny"
        pcfg.update(SAP_PRESETS["tiny"])
        pcfg["preset"] = "tiny"
        total_iters, stage1_iters = 3, 2
        stage1_shape, stage2_shape = (32, 32, 32), (32, 32, 32)
        batch, num_workers = 1, 0
        args.log_every, args.save_every = 1, 3

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_cfg = {
        "fault":   dict(out_channels=1, out_activation="sigmoid", is_dense=False),
        "channel": dict(out_channels=1, out_activation="sigmoid", is_dense=False),
        "karst":   dict(out_channels=1, out_activation="sigmoid", is_dense=False),
        "rgt":     dict(out_channels=1, out_activation="sigmoid", is_dense=True),
        "prop":    dict(out_channels=1, out_activation=None,      is_dense=True),
    }[args.task]

    # ---- Models ----
    G = GEMGenerator.from_config(
        {"model": mcfg},
        image_channels=1,
        prompt_channels=prompt_channels,
        out_channels=task_cfg["out_channels"],
        out_activation=task_cfg["out_activation"],
        use_checkpoint=bool(args.checkpoint or mcfg.get("use_checkpoint", False)),
    ).to(device)

    D = PatchDiscriminator3D(image_channels=1, y_channels=task_cfg["out_channels"]).to(device)
    print(f"[finetune] preset={mcfg.get('preset')} task={args.task} "
          f"G_params={G.count_parameters()/1e6:.2f}M device={device}")

    # Load pretrained SparK encoder weights safely (1-ch -> 1+prompt_ch stem adaptation)
    if args.pretrain_ckpt and os.path.isfile(args.pretrain_ckpt):
        ckpt = torch.load(args.pretrain_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = load_pretrained_encoder(G.backbone, ckpt["encoder"])
        print(f"[finetune] loaded pretrain encoder from {args.pretrain_ckpt} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    # Frozen SAP-Net
    sap_net = StructureAwarePerceptualNet.from_config(
        {"perceptual": pcfg},
        in_channels=task_cfg["out_channels"],
        num_classes=num_struct_classes,
    ).to(device)
    if args.sap_ckpt and os.path.isfile(args.sap_ckpt):
        ckpt = torch.load(args.sap_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = sap_net.load_state_dict(ckpt["model"], strict=False)
        print(f"[finetune] loaded SAP-Net from {args.sap_ckpt} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
    sap_net.freeze()

    # Losses
    sap_loss = SAPLoss(perceptual_net=sap_net, num_classes=num_struct_classes) if task_cfg["is_dense"] else None
    lpips_loss = SliceLPIPSLoss(n_slices_per_axis=lpips_slices) if task_cfg["is_dense"] else None
    G_loss_fn = GEMGeneratorLoss(sap_loss=sap_loss, lpips_loss=lpips_loss,
                                 sap_weight=sap_weight).to(device)
    rel = RelativisticGANLosses()

    # Optimizers (TTUR)
    opt_G = optim.Adam(G.parameters(), lr=g_lr, betas=betas)
    opt_D = optim.Adam(D.parameters(), lr=d_lr, betas=betas)

    prompt_sampler = PromptSampler(PromptConfig(prompt_channels=prompt_channels))

    loader = make_loader(args.task, stage1_shape, batch, num_workers, num_struct_classes)
    data_iter = iter(loader)
    current_stage = 1
    t0 = time.time()

    for it in range(1, total_iters + 1):
        if current_stage == 1 and it > stage1_iters:
            print(f"[finetune] switching to stage 2: shape={stage2_shape}, checkpointing={stage2_ckpt}")
            if stage2_ckpt:
                G.set_checkpointing(True)
            loader = make_loader(args.task, stage2_shape, batch, num_workers, num_struct_classes)
            data_iter = iter(loader)
            current_stage = 2

        try:
            batch_data = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch_data = next(data_iter)

        image = batch_data["image"].to(device, non_blocking=True)
        y_true = batch_data["y"].to(device, non_blocking=True)
        struct_label = batch_data["struct_label"].to(device, non_blocking=True)

        image, y_true, struct_label = random_transpose_HW(image, y_true, struct_label)

        with torch.no_grad():
            y_part = prompt_sampler.sample(y_true).to(device)

        # ---- 1) Discriminator step ----
        with torch.no_grad():
            y_fake = G(image, y_part)
        c_real = D(image, y_true)
        c_fake = D(image, y_fake)
        loss_D = rel.discriminator(c_real, c_fake)

        opt_D.zero_grad(set_to_none=True)
        loss_D.backward()
        opt_D.step()

        # ---- 2) Generator step ----
        y_fake = G(image, y_part)
        c_real = D(image, y_true).detach()
        c_fake = D(image, y_fake)

        alpha = cosine_alpha(it - 1, total_iters, start=alpha_start, end=alpha_end)
        loss_G, logs = G_loss_fn(
            y_hat=y_fake,
            y_true=y_true,
            c_real=c_real,
            c_fake=c_fake,
            alpha=alpha,
            struct_label=struct_label,
            is_dense=task_cfg["is_dense"],
        )

        opt_G.zero_grad(set_to_none=True)
        loss_G.backward()
        opt_G.step()

        if it % args.log_every == 0:
            dt = time.time() - t0
            print(
                f"[ft][stage {current_stage}][it {it}/{total_iters}] "
                f"L_D={loss_D.item():.3f} L_G={logs['L_total'].item():.3f} "
                f"L1={logs['L1'].item():.3f} SAP={logs['L_SAP'].item():.3f} "
                f"LPIPS={logs['L_LPIPS'].item():.3f} adv={logs['L_adv_G'].item():.3f} "
                f"alpha={alpha:.2f} time={dt:.1f}s"
            )

        if it % args.save_every == 0 or it == total_iters:
            path = os.path.join(args.out_dir, f"gem_ft_it{it:07d}.pt")
            torch.save({
                "iter": it,
                "generator": G.state_dict(),
                "discriminator": D.state_dict(),
                "model_cfg": mcfg,
                "task": args.task,
                "args": vars(args),
            }, path)
            print(f"[ft] saved {path}")


if __name__ == "__main__":
    main()
