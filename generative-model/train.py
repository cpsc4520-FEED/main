"""
train.py — train the latent DDPM.

Usage:
    python generative-model/train.py --K 150 --preset mid
    python generative-model/train.py --K 50  --preset smoke   # ~1-2 min smoke test
    python generative-model/train.py --resume generative-model/checkpoints/<file>.pt
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.dirname(os.path.abspath(__file__))
if GEN_DIR not in sys.path:
    sys.path.insert(0, GEN_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from config import CKPT_DIR, get_config
from latents import LatentDataset
from model import ConditionalUNet1D, count_params
from diffusion import Diffusion
from ema import EMA


def cosine_lr(step: int, total: int, base: float, min_frac: float = 0.1) -> float:
    import math
    if step >= total:
        return base * min_frac
    return base * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * step / total)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=150)
    ap.add_argument("--preset", default="mid", choices=["smoke", "mid", "full"])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--steps", type=int, default=None, help="override preset steps")
    ap.add_argument("--out", default=None, help="ckpt prefix (default: K{K}_{preset})")
    args = ap.parse_args()

    cfg = get_config(args.preset, args.K)
    if args.steps is not None:
        cfg["steps"] = args.steps
    out_prefix = args.out or f"K{args.K}_{args.preset}"

    # data
    # NOTE: seed is set AFTER datasets are constructed. Loading the cached latent
    # bundle on MPS shifts global RNG state in a way that makes subsequent model
    # init NaN-prone on Apple Silicon (torch 2.10 + MPS quirk). Seeding here gives
    # us deterministic + finite training.
    ds_tr = LatentDataset(args.K, "train")
    ds_va = LatentDataset(args.K, "val")
    torch.manual_seed(cfg["seed"])
    print(f"[train] K={args.K}  preset={args.preset}  device={cfg['device']}")
    print(f"[train] train {len(ds_tr)}  val {len(ds_va)}")
    loader = DataLoader(
        ds_tr, batch_size=cfg["batch"], shuffle=True, drop_last=True,
        num_workers=0, pin_memory=False,
    )

    # model + diffusion
    model = ConditionalUNet1D(
        K=args.K, n_classes=cfg["n_classes"],
        base_ch=cfg["base_ch"], ch_mults=cfg["ch_mults"],
        time_emb_dim=cfg["time_emb"], class_emb_dim=cfg["class_emb"],
        attn_at_bottleneck=cfg["attn_at_bottleneck"],
    ).to(cfg["device"])
    print(f"[train] params {count_params(model)/1e6:.2f}M")
    diff = Diffusion(
        T=cfg["T"], schedule=cfg["schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        device=cfg["device"],
    )
    ema = EMA(model, decay=cfg["ema"])

    # optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)

    # resume
    start_step = 0
    loss_log = []
    if args.resume:
        ckpt = torch.load(args.resume, map_location=cfg["device"], weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        start_step = ckpt["step"]
        loss_log = ckpt.get("loss_log", [])
        print(f"[train] resumed from step {start_step}")

    # streaming progress log (JSONL — one event per line, flushed every step,
    # so a crash mid-training still leaves a usable record).
    progress_path = os.path.join(CKPT_DIR, f"{out_prefix}_progress.jsonl")
    progress_f = open(progress_path, "a", buffering=1)  # line-buffered
    print(f"[train] streaming progress -> {progress_path}")
    cfg_summary = {k: (str(v) if k == "device" else v) for k, v in cfg.items() if k != "device"}
    progress_f.write(json.dumps({"event": "start", "step": start_step,
                                  "total_steps": cfg["steps"],
                                  "out_prefix": out_prefix,
                                  "cfg": cfg_summary,
                                  "wall": time.time()}) + "\n")

    # train loop
    t0 = time.time()
    step = start_step
    running = 0.0
    n_run = 0
    data_iter = iter(loader)
    while step < cfg["steps"]:
        try:
            z0, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            z0, y = next(data_iter)

        # NOTE: do NOT pass non_blocking=True here. On Apple Silicon MPS (torch 2.10),
        # non-blocking host-to-device copies can return uninitialized device memory,
        # which produces NaN data and propagates through training.
        z0 = z0.to(cfg["device"])
        y = y.to(cfg["device"])

        # cosine LR
        lr = cosine_lr(step, cfg["steps"], cfg["lr"])
        for g in opt.param_groups:
            g["lr"] = lr

        loss = diff.p_losses(model, z0, y, cfg_drop=cfg["cfg_drop"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        ema.update(model)

        running += loss.item()
        n_run += 1
        step += 1

        if step % cfg["log_every"] == 0:
            avg = running / max(n_run, 1)
            running = 0.0
            n_run = 0
            elapsed = time.time() - t0
            its = step / max(elapsed, 1e-6)
            eta = (cfg["steps"] - step) / max(its, 1e-6)
            print(f"[train] step {step:>6d} / {cfg['steps']}  loss {avg:.4f}  "
                  f"lr {lr:.2e}  {its:.1f} it/s  eta {eta/60:.1f} min",
                  flush=True)
            entry = {"event": "train", "step": step, "loss": avg, "lr": lr,
                     "it_per_s": round(its, 2), "eta_min": round(eta / 60, 1),
                     "wall": time.time()}
            loss_log.append({"step": step, "loss": avg, "lr": lr})
            progress_f.write(json.dumps(entry) + "\n")

        if step % cfg["val_every"] == 0:
            # tiny val: average MSE over val set
            model.eval()
            with torch.no_grad():
                vloss = 0.0
                vn = 0
                for vb_idx in range(min(8, max(1, len(ds_va) // cfg["batch"]))):
                    sl = slice(vb_idx * cfg["batch"], (vb_idx + 1) * cfg["batch"])
                    z0v = ds_va.Z[sl].to(cfg["device"])
                    yv = ds_va.Y[sl].to(cfg["device"])
                    if z0v.shape[0] == 0:
                        continue
                    vloss += diff.p_losses(model, z0v, yv, cfg_drop=0.0).item()
                    vn += 1
                vloss /= max(vn, 1)
                print(f"[val]   step {step:>6d}  val_loss {vloss:.4f}", flush=True)
                loss_log.append({"step": step, "val_loss": vloss})
                progress_f.write(json.dumps({"event": "val", "step": step,
                                              "val_loss": vloss, "wall": time.time()}) + "\n")
            model.train()

        if step % cfg["ckpt_every"] == 0 or step == cfg["steps"]:
            ck = {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "step": step,
                "loss_log": loss_log,
                "cfg": {k: (str(v) if k == "device" else v) for k, v in cfg.items() if k != "device"},
            }
            path = os.path.join(CKPT_DIR, f"{out_prefix}_step{step}.pt")
            torch.save(ck, path)
            # also save EMA-only for sampling
            ema_path = os.path.join(CKPT_DIR, f"{out_prefix}_ema_step{step}.pt")
            torch.save({"model": ema.state_dict(), "step": step,
                        "cfg": ck["cfg"]}, ema_path)
            with open(os.path.join(CKPT_DIR, f"{out_prefix}_loss_log.json"), "w") as f:
                json.dump(loss_log, f)
            print(f"[ckpt]  saved {path} and {ema_path}", flush=True)
            progress_f.write(json.dumps({"event": "ckpt", "step": step, "path": path,
                                          "ema_path": ema_path, "wall": time.time()}) + "\n")

    progress_f.write(json.dumps({"event": "done", "step": step,
                                  "total_seconds": round(time.time() - t0, 1),
                                  "wall": time.time()}) + "\n")
    progress_f.close()
    print(f"[done]  total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
