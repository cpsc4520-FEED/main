"""
diffusion.py — Gaussian DDPM forward process + DDIM deterministic reverse with
classifier-free guidance.

Notation follows Ho et al. 2020 (DDPM):
    α_t = 1 - β_t
    ᾱ_t = ∏_{s≤t} α_s
    forward:  q(z_t | z_0) = N( z_t; √ᾱ_t z_0, (1-ᾱ_t) I )
    reverse parameterized to predict ε (noise).

Sampling: DDIM (Song et al. 2021), η=0 deterministic, with classifier-free guidance
    ε̂ = (1+w) ε_θ(z_t, t, y)  -  w ε_θ(z_t, t, ∅)

Convention here: w=0 means "use class only" (no guidance), w>0 sharpens to class.
(Some papers parameterize w differently; see ARCHITECTURE.md.)
"""
from __future__ import annotations
from typing import Optional, Tuple

import torch


def make_beta_schedule(T: int, schedule: str, beta_start: float, beta_end: float) -> torch.Tensor:
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, T, dtype=torch.float32)
    if schedule == "cosine":
        # Nichol & Dhariwal cosine schedule; included for future ablation.
        s = 0.008
        steps = T + 1
        x = torch.linspace(0, T, steps, dtype=torch.float32)
        f = torch.cos(((x / T) + s) / (1 + s) * torch.pi / 2) ** 2
        ac = f / f[0]
        betas = 1 - (ac[1:] / ac[:-1])
        return betas.clamp(1e-6, 0.999)
    raise ValueError(f"unknown schedule: {schedule}")


class Diffusion:
    """Holds the noise schedule + provides q_sample, p_losses, and DDIM sampling."""

    def __init__(
        self,
        T: int = 1000,
        schedule: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: torch.device = torch.device("cpu"),
    ):
        self.T = T
        self.device = device
        betas = make_beta_schedule(T, schedule, beta_start, beta_end).to(device)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = ac
        self.sqrt_ac = ac.sqrt()
        self.sqrt_one_minus_ac = (1.0 - ac).sqrt()

    # ----- forward ----------
    def q_sample(self, z0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(z0)
        a = self.sqrt_ac[t][:, None]
        b = self.sqrt_one_minus_ac[t][:, None]
        return a * z0 + b * noise, noise

    # ----- training loss ----------
    def p_losses(
        self,
        model: torch.nn.Module,
        z0: torch.Tensor,
        y: torch.Tensor,
        cfg_drop: float = 0.1,
    ) -> torch.Tensor:
        """Standard noise-prediction MSE with classifier-free guidance dropout."""
        B = z0.shape[0]
        t = torch.randint(0, self.T, (B,), device=z0.device)
        zt, noise = self.q_sample(z0, t)
        # CFG: drop label with probability cfg_drop -> unconditional with zero label.
        if cfg_drop > 0.0:
            mask = (torch.rand(B, device=z0.device) < cfg_drop).float()[:, None]
            y_in = y * (1.0 - mask)
        else:
            y_in = y
        eps_hat = model(zt, t, y_in)
        return torch.mean((eps_hat - noise) ** 2)

    # ----- sampling (DDIM) ----------
    @torch.no_grad()
    def ddim_sample(
        self,
        model: torch.nn.Module,
        y: torch.Tensor,
        steps: int = 100,
        cfg_scale: float = 2.0,
        eta: float = 0.0,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """
        Deterministic (η=0) DDIM sampler with classifier-free guidance.

        Args:
            y: (B, n_classes) multi-hot label tensor on the same device as model.
            cfg_scale w: ε̂ = (1+w) ε(z, t, y)  -  w ε(z, t, ∅).
                w=0 disables guidance.
        Returns:
            z0_hat: (B, K) — final denoised latent (un-decoded).
            (or trajectory: (steps+1, B, K) if return_trajectory=True)
        """
        device = y.device
        B = y.shape[0]
        K = model.K
        z = torch.randn(B, K, device=device)

        # subsample timesteps: indices into the full T schedule
        ts = torch.linspace(0, self.T - 1, steps, device=device).round().long()
        ts = torch.flip(ts, dims=[0])  # T-1, ..., 0

        traj = [z.clone()] if return_trajectory else None
        y_null = torch.zeros_like(y)

        for i in range(len(ts) - 1):
            t = ts[i].repeat(B)
            t_next = ts[i + 1].repeat(B)
            ac_t = self.alphas_cumprod[t][:, None]
            ac_next = self.alphas_cumprod[t_next][:, None]

            if cfg_scale != 0.0:
                eps_c = model(z, t, y)
                eps_u = model(z, t, y_null)
                eps = (1.0 + cfg_scale) * eps_c - cfg_scale * eps_u
            else:
                eps = model(z, t, y)

            # x0 prediction
            z0_pred = (z - (1.0 - ac_t).sqrt() * eps) / ac_t.sqrt()
            # DDIM update (η=0 -> deterministic)
            sigma = eta * ((1 - ac_next) / (1 - ac_t)).sqrt() * (1 - ac_t / ac_next).sqrt()
            dir_zt = (1 - ac_next - sigma**2).clamp_min(0).sqrt() * eps
            noise = sigma * torch.randn_like(z) if eta > 0 else 0.0
            z = ac_next.sqrt() * z0_pred + dir_zt + noise

            if return_trajectory:
                traj.append(z.clone())

        # final step: t = ts[-1] (= 0) — emit z0_pred directly
        t_final = ts[-1].repeat(B)
        if cfg_scale != 0.0:
            eps_c = model(z, t_final, y)
            eps_u = model(z, t_final, y_null)
            eps = (1.0 + cfg_scale) * eps_c - cfg_scale * eps_u
        else:
            eps = model(z, t_final, y)
        ac_final = self.alphas_cumprod[t_final][:, None]
        z0 = (z - (1.0 - ac_final).sqrt() * eps) / ac_final.sqrt()
        if return_trajectory:
            traj.append(z0.clone())
            return torch.stack(traj, dim=0)
        return z0


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from model import ConditionalUNet1D

    K = 50
    diff = Diffusion(T=200, beta_start=1e-4, beta_end=2e-2)
    m = ConditionalUNet1D(K=K, n_classes=4, base_ch=32, ch_mults=(1, 2, 2))
    z0 = torch.randn(4, K)
    y = torch.randint(0, 2, (4, 4)).float()
    loss = diff.p_losses(m, z0, y)
    print(f"q_sample + p_losses OK; loss = {loss.item():.4f}")
    m.eval()
    samples = diff.ddim_sample(m, y, steps=20, cfg_scale=1.5)
    print(f"ddim_sample OK; samples {tuple(samples.shape)}  mean {samples.mean():.3f} std {samples.std():.3f}")
    traj = diff.ddim_sample(m, y, steps=10, cfg_scale=1.5, return_trajectory=True)
    print(f"trajectory OK; shape {tuple(traj.shape)}")
