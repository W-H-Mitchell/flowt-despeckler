"""flowt v12 SAR despeckler: load the checkpoint and denoise one single-look intensity image.

Command line (2-D float32 .npy in, same shape out):

    python flowt_v12.py --input intensity.npy --output denoised.npy [--device cuda|cpu|mps]

From Python:

    import sys; sys.path.insert(0, "<this folder>")
    import flowt_v12
    model, device = flowt_v12.load_model()          # reads best.pt next to this file
    out, info = flowt_v12.denoise(intensity, model, device)

`intensity` is linear single-look intensity |s|^2 on the product's native slant-plane grid (see README.md).
The output is linear intensity in the SAME units as the input, NaN where the input was not > 0.

This file reproduces the production chain used on MIT Engaging (capella_pipeline.denoise_native with
--align manifest, and slc_pipeline.cassini_infer.tiled_inference with 8 Euler steps entering at L = 1).
Only the network definition is imported, from ./code (verbatim copies of the cluster files).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from slc_pipeline.models_slc import FlowMatcherT  # noqa: E402

EULER_GAMMA = 0.5772156649015329
_NORM = json.loads((HERE / "normalization.json").read_text())
KAPPA = _NORM["kappa"]
LOG_MEAN = _NORM["log_mean"]
LOG_STD = _NORM["log_std"]
WEIGHTS_ONLY = True  # torch.load safe mode; the packaging check confirmed it loads this checkpoint


def load_model(ckpt=HERE / "best.pt", device=None):
    """Build the network and load the EMA weights (as slc_pipeline.eval_bench.load_checkpoint does)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location=device, weights_only=WEIGHTS_ONLY)
    a = ck["args"]
    if a["method"] != "flowt":
        raise ValueError(f"expected a flowt checkpoint, got {a['method']}")
    model = FlowMatcherT(t_bins=a["timesteps"], base_dim=a["base_dim"],
                         dim_mults=tuple(a["dim_mults"]))
    sd = {k.removeprefix("module."): v for k, v in ck["ema"].items() if k.startswith("module.")}
    model.load_state_dict(sd)
    model.to(device).eval()
    return model, device



def content_mask(x, valid, block=32, drop_db=20.0):
    """valid & not fill: 32-px blocks whose mean is more than drop_db below the median block
    mean are out-of-swath fill or open no-return. Used only to set the level, not to mask output."""
    H, W = x.shape
    hb, wb = max(1, H // block), max(1, W // block)
    bh, bw = min(block, H), min(block, W)
    xs = np.where(valid, x, 0).astype(np.float32)[:hb * bh, :wb * bw]
    s = xs.reshape(hb, bh, wb, bw).sum((1, 3), dtype=np.float64)
    n = valid[:hb * bh, :wb * bw].reshape(hb, bh, wb, bw).sum((1, 3))
    ok = n > bh * bw // 4
    bm = np.zeros(s.shape)
    bm[ok] = s[ok] / n[ok]
    pos = ok & (bm > 0)
    if not pos.any():
        return valid
    good = ok & (bm > np.median(bm[pos]) * 10 ** (-drop_db / 10))
    rows = np.minimum(np.arange(H) // bh, hb - 1)
    cols = np.minimum(np.arange(W) // bw, wb - 1)
    return valid & good[rows][:, cols]


def model_frame_scale(x, target, kappa, iters=60):
    """Scale s such that mean(log(x*s + kappa)) == target (bisection in log s). x > 0."""
    x = np.asarray(x, np.float64)
    lx = np.log(x)
    lo = target - lx.mean() - 20.0
    hi = target - lx.mean() + 20.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.mean(np.log(x * np.exp(mid) + kappa)) > target:
            hi = mid
        else:
            lo = mid
    return float(np.exp(0.5 * (lo + hi)))


def hann2d(n):
    w = np.hanning(n + 2)[1:-1].astype(np.float32)
    return np.outer(w, w)


@torch.no_grad()
def tiled_inference(x_norm, valid, model, device, tile=192, stride=96, batch=48, flow_steps=8,
                    min_valid=0.3):
    """Hann-weighted overlap-add over 192 px tiles; every tile enters the flow at L = 1."""
    H, W = x_norm.shape
    out = np.zeros((H, W), dtype=np.float64)
    wsum = np.zeros((H, W), dtype=np.float64)
    win = hann2d(tile)
    ys = sorted(set(list(range(0, max(H - tile, 0) + 1, stride)) + [max(H - tile, 0)]))
    xs = sorted(set(list(range(0, max(W - tile, 0) + 1, stride)) + [max(W - tile, 0)]))
    coords, tiles = [], []

    def flush():
        nonlocal coords, tiles
        if not tiles:
            return
        tb = torch.from_numpy(np.stack(tiles)).unsqueeze(1).to(device)
        Lb = torch.ones(len(tiles), device=device, dtype=torch.float32)
        yb = model.denoise(tb, Lb, steps=flow_steps).squeeze(1).float().cpu().numpy()
        for (r0, c0), yt in zip(coords, yb):
            out[r0:r0 + tile, c0:c0 + tile] += yt * win
            wsum[r0:r0 + tile, c0:c0 + tile] += win
        coords, tiles = [], []

    for r0 in ys:
        for c0 in xs:
            v = valid[r0:r0 + tile, c0:c0 + tile]
            vf = v.mean()
            if vf < min_valid:
                continue
            t = x_norm[r0:r0 + tile, c0:c0 + tile].copy()
            if vf < 1.0:
                t[~v] = np.median(t[v])  # neutral fill; masked out after stitching
            coords.append((r0, c0))
            tiles.append(t)
            if len(tiles) >= batch:
                flush()
        flush()
    result = np.where(wsum > 0, out / np.maximum(wsum, 1e-12), np.nan)
    result[~valid] = np.nan
    return result.astype(np.float32)


def denoise(intensity, model, device, flow_steps=8):
    """Despeckle one single-look intensity image. Returns (denoised, info).

    The scene is rescaled so that its log-mean matches the training input statistic (the model frame),
    denoised there, and rescaled back, so the output is in the input's own units.
    """
    x = np.asarray(intensity, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {x.shape}")
    valid = x > 0  # zero, negative and NaN pixels are treated as no data
    content = content_mask(x, valid)
    if not content.any():
        raise ValueError("no valid (> 0) pixels")
    target = LOG_MEAN - EULER_GAMMA  # log-mean of the training INPUT (clean x Gamma(1,1))
    sub = x[content][::max(1, int(content.sum() // 5_000_000))].astype(np.float64)
    scale = model_frame_scale(sub, target, KAPPA)
    noisy = x * np.float32(scale)
    achieved = float(np.mean(np.log(noisy[content].astype(np.float64) + KAPPA)))
    if abs(achieved - target) * 10 / np.log(10) > 0.2:
        raise RuntimeError("model-frame levelling did not converge")
    near_floor = float(np.mean(noisy[content] < 10 * KAPPA))
    x_norm = ((torch.log(torch.from_numpy(noisy) + KAPPA) - LOG_MEAN) / LOG_STD).numpy()
    den = tiled_inference(x_norm, valid, model, device, flow_steps=flow_steps)
    y = (torch.exp(torch.from_numpy(den) * LOG_STD + LOG_MEAN) - KAPPA).clamp(min=0).numpy()
    out = (y / np.float32(scale)).astype(np.float32)
    info = {"input_scale_applied": scale,
            "content_excluded_frac": 1.0 - float(content.sum()) / max(1, int(valid.sum())),
            "frac_near_model_floor": near_floor,
            "flow_steps": flow_steps, "entry_looks": 1.0}
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="2-D .npy of linear single-look intensity")
    ap.add_argument("--output", required=True, help=".npy for the denoised intensity (input units)")
    ap.add_argument("--ckpt", default=str(HERE / "best.pt"))
    ap.add_argument("--device", default=None, help="cuda, cpu or mps (default: cuda if available)")
    ap.add_argument("--flow-steps", type=int, default=8)
    a = ap.parse_args()
    model, device = load_model(a.ckpt, a.device)
    out, info = denoise(np.load(a.input), model, device, a.flow_steps)
    np.save(a.output, out)
    print(json.dumps(info))
    if info["frac_near_model_floor"] > 0.25:
        print("WARNING: over 25% of the scene sits near the model's dark floor (water or no-return); "
              "those areas come out flat", file=sys.stderr)


if __name__ == "__main__":
    main()
