"""Model wrappers for the SLC benchmark: trigamma-schedule DDPM and rectified
flow matching, sharing the same UNet backbone (utils.unet.Unet).

The DDPM reproduces the pilot formulation (bucket/trigamma schedule, L-indexed
starting timestep, local-eps reverse steps). Flow matching learns a velocity
field along straight paths between the speckled and clean normalized log-domain
images and never invokes the Gaussian approximation to log-Gamma noise.
"""

import torch
import torch.nn as nn

from utils.bucket_schedule import _BASE_T_EDGES, make_betas
from utils.unet import Unet


def l_to_t_table(timesteps=1000, device="cpu"):
    """Starting timestep for each look count L in [1, 64], from the bucket edges.

    Bucket edges pair Ls [100, 64, 63, ..., 1, 0] with _BASE_T_EDGES; the state
    of an L-look image corresponds to the edge where bucket L begins.
    Index table returned for L = 0..65 (L=0 unused, L=65 => t=0 for 'clean').
    """
    scale = timesteps / 1000.0
    edges = [int(round(t * scale)) for t in _BASE_T_EDGES]
    edges[-1] = timesteps
    table = torch.zeros(66, dtype=torch.long, device=device)
    for L in range(1, 65):
        table[L] = edges[65 - L]  # L=64 -> edges[1], L=1 -> edges[64]
    table[65] = 0
    return table


class SpeckleDDPM(nn.Module):
    def __init__(self, timesteps=1000, time_embedding_dim=256, in_channels=1,
                 base_dim=64, dim_mults=(1, 2, 4, 8)):
        super().__init__()
        self.timesteps = timesteps
        betas = make_betas(timesteps=timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=-1)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("l_to_t", l_to_t_table(timesteps))
        self.model = Unet(timesteps, time_embedding_dim, in_channels,
                          in_channels, base_dim, list(dim_mults))

    def training_loss(self, x_L_norm, L):
        """x_L_norm: speckled tiles in normalized log domain, treated as the
        diffusion state at t_start(L). Bridge Gaussian noise to a sampled
        t >= t_start and predict it (pilot formulation)."""
        B = x_L_norm.shape[0]
        Lc = L.long().clamp(1, 65)
        t_start = self.l_to_t[Lc]
        t_next = self.l_to_t[(Lc - 1).clamp(1, 65)]
        t_next = torch.where(Lc <= 1, torch.full_like(t_next, self.timesteps), t_next)
        span = (t_next - t_start).clamp(min=1).float()
        t = (t_start + (torch.rand(B, device=x_L_norm.device) * span).floor().long()
             ).clamp(0, self.timesteps - 1)

        abar_t = self.alphas_cumprod.gather(0, t).view(B, 1, 1, 1)
        abar_s = self.alphas_cumprod.gather(0, t_start.clamp(0, self.timesteps - 1)
                                            ).view(B, 1, 1, 1)
        fact = (abar_t / abar_s).clamp(max=1.0)
        eps = torch.randn_like(x_L_norm)
        x_t = torch.sqrt(fact) * x_L_norm + torch.sqrt(1.0 - fact) * eps
        pred = self.model(x_t, t)
        return nn.functional.mse_loss(pred, eps)

    # forward = training loss so DDP gradient hooks fire when wrapped
    forward = training_loss

    @torch.no_grad()
    def denoise(self, x_L_norm, L):
        """Reverse from t_start(L)-1 down to 0 with local-eps steps.
        L: scalar int or (B,) tensor with identical entries per call."""
        if not torch.is_tensor(L):
            L = torch.tensor([L], device=x_L_norm.device)
        t_start = int(self.l_to_t[int(L.reshape(-1)[0].clamp(1, 65))].item())
        x = x_L_norm.clone()
        B = x.shape[0]
        for i in range(t_start - 1, -1, -1):
            t = torch.full((B,), i, device=x.device, dtype=torch.long)
            eps_hat = self.model(x, t)
            beta = self.betas[i]
            alpha = self.alphas[i]
            mu = (x - torch.sqrt(beta) * eps_hat) / torch.sqrt(alpha)
            if i == 0:
                x = mu
            else:
                abar_t = self.alphas_cumprod[i]
                abar_tm1 = self.alphas_cumprod[i - 1]
                var = beta * (1.0 - abar_tm1) / (1.0 - abar_t)
                x = mu + torch.sqrt(var) * torch.randn_like(x)
        return x


class FlowMatcher(nn.Module):
    """Rectified flow between p0 (speckled, normalized log) and p1 (clean)."""

    def __init__(self, t_bins=1000, time_embedding_dim=256, in_channels=1,
                 base_dim=64, dim_mults=(1, 2, 4, 8)):
        super().__init__()
        self.t_bins = t_bins
        self.model = Unet(t_bins, time_embedding_dim, in_channels,
                          in_channels, base_dim, list(dim_mults))

    def training_loss(self, x0_noisy_norm, x1_clean_norm):
        B = x0_noisy_norm.shape[0]
        t = torch.rand(B, device=x0_noisy_norm.device)
        tb = t.view(B, 1, 1, 1)
        x_t = (1.0 - tb) * x0_noisy_norm + tb * x1_clean_norm
        v_target = x1_clean_norm - x0_noisy_norm
        t_idx = (t * (self.t_bins - 1)).long()
        v_pred = self.model(x_t, t_idx)
        return nn.functional.mse_loss(v_pred, v_target)

    forward = training_loss

    @torch.no_grad()
    def denoise(self, x0_noisy_norm, steps=8):
        x = x0_noisy_norm.clone()
        B = x.shape[0]
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((B,), k * dt, device=x.device)
            t_idx = (t * (self.t_bins - 1)).long()
            x = x + dt * self.model(x, t_idx)
        return x


PSI1_1 = float(torch.polygamma(1, torch.tensor(1.0)))  # pi^2/6


def t_of_L(L):
    """Flow-path entry time for an L-look image: t = 1 - sqrt(psi1(L)/psi1(1)).

    At this time the linear interpolant's log-domain noise std, which scales
    as (1-t)*sqrt(psi1(1)), equals the Fisher-Tippett std sqrt(psi1(L)) of
    real L-look speckle — the flow-matching analog of the trigamma schedule.
    """
    if not torch.is_tensor(L):
        L = torch.tensor(float(L))
    return 1.0 - torch.sqrt(torch.polygamma(1, L.float()) / PSI1_1)


class FlowMatcherT(nn.Module):
    """Rectified flow with a look-indexed time axis.

    Training anchors the real Gamma(L) speckled image at t(L) and
    interpolates linearly to clean at t=1; all samples at time u then carry
    noise std sqrt(psi1(1))*(1-u) irrespective of L, and target velocities
    have uniform magnitude. Inference enters at t(L) from the looks backplane
    and integrates to 1 — no noise-level guessing from appearance.

    cond_dim > 0 additionally conditions the UNet (FiLM at every scale) on a
    global continuous vector — for Cassini, [log sigma_along, log sigma_cross]
    of the speckle PSF, filled at inference from the measured ACF profile.
    Same move as putting L on the time axis: the directional correlation state
    is delivered, not inferred from appearance.
    """

    def __init__(self, t_bins=1000, time_embedding_dim=256, in_channels=1,
                 base_dim=64, dim_mults=(1, 2, 4, 8), cond_dim=0):
        super().__init__()
        self.t_bins = t_bins
        self.cond_dim = cond_dim
        self.model = Unet(t_bins, time_embedding_dim, in_channels,
                          in_channels, base_dim, list(dim_mults),
                          cond_dim=cond_dim)

    def training_loss(self, x_L_norm, x1_clean_norm, L, cond=None, kprime=None):
        """kprime (optional, per-sample): the teacher's residual look count
        RELATIVE to the flow endpoint state — inf for a teacher AT the
        endpoint (full path, the default), finite for a teacher noisier than
        the endpoint (measured ENL below L*). A finite K' anchors the
        segment's TARGET at mid-trajectory time t(K') instead of 1, and the
        entry time at the composed residual (psi1 is additive for
        independent multiplicative Gamma factors), so low-ENL stacks
        legally supervise the early flow without claiming an endpoint they
        cannot vouch for."""
        B = x_L_norm.shape[0]
        loss_w = None
        if kprime is None:
            tL = t_of_L(L).to(x_L_norm.device).clamp(0.0, 0.999)
            t_end = torch.ones_like(tL)
        else:
            kp = kprime.to(x_L_norm.device).float().clamp(1.0, 1e7)
            psi_L = torch.polygamma(1, L.to(x_L_norm.device).float().clamp(1.0, 1e7))
            psi_K = torch.polygamma(1, kp)
            t_end = (1.0 - torch.sqrt(psi_K / PSI1_1)).clamp(0.001, 1.0)
            tL = (1.0 - torch.sqrt((psi_L + psi_K) / PSI1_1)).clamp(0.0, 0.999)
            tL = torch.minimum(tL, t_end - 1e-3)
            # Short partial segments compress an INDEPENDENT noise increment
            # (std ~ sqrt(psi1(L))) into a small dt, inflating the target-
            # velocity variance by ~psi1(K')/psi1(L) — irreducible, so it
            # would dominate the loss. Normalize each sample's squared error
            # by its theoretical target variance: w = psi1(1)*dt^2/psi1(L),
            # which is exactly 1 for full-path samples (dt = sqrt(psi1(L)/
            # psi1(1))) and < 1 for short segments. The learned field is
            # unchanged in conditional mean; gradients are equalized.
            loss_w = (PSI1_1 * (t_end - tL) ** 2 / psi_L).clamp(0.0, 1.0)
        u = tL + (t_end - tL) * torch.rand(B, device=x_L_norm.device)
        w = ((t_end - u) / (t_end - tL)).view(B, 1, 1, 1)
        x_u = x1_clean_norm + w * (x_L_norm - x1_clean_norm)
        v_target = (x1_clean_norm - x_L_norm) / (t_end - tL).view(B, 1, 1, 1)
        t_idx = (u.clamp(0.0, 1.0) * (self.t_bins - 1)).long()
        v_pred = self.model(x_u, t_idx, cond=cond)
        if loss_w is None:
            return nn.functional.mse_loss(v_pred, v_target)
        per = ((v_pred - v_target) ** 2).mean(dim=(1, 2, 3))
        return (loss_w * per).mean()

    forward = training_loss

    @torch.no_grad()
    def denoise(self, x_norm, L, steps=8, cond=None):
        """L: scalar or (B,) looks per sample; each sample integrates its own
        [t(L_i), 1] segment in `steps` Euler steps. cond: (B, cond_dim) or
        None."""
        B = x_norm.shape[0]
        if not torch.is_tensor(L):
            L = torch.full((B,), float(L))
        L = L.to(x_norm.device).float().clamp(1.0, 512.0)
        t0 = t_of_L(L).clamp(0.0, 0.999)
        dt = (1.0 - t0) / steps
        x = x_norm.clone()
        for k in range(steps):
            u = t0 + k * dt
            t_idx = (u * (self.t_bins - 1)).long()
            x = x + dt.view(B, 1, 1, 1) * self.model(x, t_idx, cond=cond)
        return x


class DirectUnet(nn.Module):
    """Plain UNet regressor used by the unsupervised baselines.

    utils.unet.Unet has a latent bug when t is None (skips conv0's output),
    so a constant t=0 embedding is passed instead of None.
    """

    def __init__(self, in_channels=1, base_dim=64, dim_mults=(1, 2, 4, 8)):
        super().__init__()
        self.model = Unet(1, 256, in_channels, in_channels, base_dim,
                          list(dim_mults))

    def forward(self, x):
        t0 = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return self.model(x, t0)
