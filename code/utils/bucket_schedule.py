import math
import torch

_BASE_T_EDGES = [
    0, 15, 30, 46, 61, 76, 92, 107, 123, 138, 153, 169,
    184, 200, 215, 230, 246, 261, 276, 292, 307, 323, 338, 353,
    369, 384, 400, 415, 430, 446, 461, 476, 492, 507, 523, 538,
    553, 569, 584, 600, 615, 630, 646, 661, 676, 692, 707, 723,
    738, 753, 769, 784, 800, 815, 830, 846, 861, 876, 892, 907,
    923, 938, 953, 969, 984, 1000,]

def bucket_schedule(T, bucket_edges, alpha_bar_edges):
    """
    Build a beta schedule by specifying alpha_bar at certain bucket edges
    and linearly interpolating in log-space between them.
    """
    u = torch.full((T + 1,), float('nan'))
    for t_edge, a_edge in zip(bucket_edges, alpha_bar_edges):
        u[t_edge] = math.log(a_edge)

    # linear interpolation in log-ᾱ between edges
    for (ta, tb) in zip(bucket_edges[:-1], bucket_edges[1:]):
        ua, ub = u[ta], u[tb]
        L = tb - ta
        k = torch.arange(1, L + 1)
        u[ta + 1 : tb + 1] = ua + k * (ub - ua) / L

    alpha_bar = u.exp()
    alphas = alpha_bar[1:] / alpha_bar[:-1]
    betas = 1.0 - alphas
    return betas


def get_ratio(Lm1, L):
    """
    Moment-matching ratio: ensures Gaussian noise variance matches
    log-Gamma variance transition from L to L-1.
    
    This is derived from: r = (ψ₁(L-1) - 1) / (ψ₁(L) - 1)
    where ψ₁ is the trigamma function.
    """
    return (torch.polygamma(1, torch.tensor(Lm1)) - 1) / (
        torch.polygamma(1, torch.tensor(L)) - 1
    )

def make_betas(timesteps=1000):
    """
    Create gamma-adjusted beta schedule for SAR denoising.
    
    The schedule is designed so that bucket boundaries correspond to
    L values from 64 down to 0, with alpha_bar ratios matching the
    moment-matching condition for log-Gamma noise.
    
    Args:
        timesteps: Total number of diffusion timesteps. The base schedule
                   (designed for T=1000) is scaled proportionally.
    
    Returns:
        betas: Tensor of shape (timesteps,) containing beta values.
    """
    T = timesteps
    scale = timesteps / 1000.0
    
    # Scale bucket edges proportionally
    t_edges = [int(round(t * scale)) for t in _BASE_T_EDGES]
    t_edges[-1] = timesteps  # Ensure last edge is exactly T
    
    # Remove any duplicate edges that might occur from rounding
    t_edges_unique = []
    for t in t_edges:
        if not t_edges_unique or t > t_edges_unique[-1]:
            t_edges_unique.append(t)
    t_edges = t_edges_unique
    
    # L values: 100 (clean), 64, 63, ..., 1, 0
    # We need len(t_edges) alpha_bar values
    Ls = [100] + list(range(64, 0, -1)) + [0]
    
    # Trim Ls to match t_edges length if needed (due to duplicate removal)
    if len(Ls) > len(t_edges):
        # Keep first, last, and evenly sample middle
        n_needed = len(t_edges)
        indices = [0] + list(range(1, len(Ls) - 1, (len(Ls) - 2) // (n_needed - 2)))[:n_needed - 2] + [len(Ls) - 1]
        Ls = [Ls[i] for i in indices[:n_needed]]
    
    # Compute alpha_bar at each bucket edge using moment-matching ratios
    alpha_bar_edges = [1.0]
    for i in range(len(Ls) - 1):
        L = Ls[i]
        Lm1 = Ls[i + 1]
        if Lm1 > 0 and L > 0:
            ratio = get_ratio(float(Lm1), float(L))
            alpha_bar_edges.append(alpha_bar_edges[-1] * ratio.item())
        else:
            # Handle edge cases (L=0 or Lm1=0)
            alpha_bar_edges.append(alpha_bar_edges[-1] * 0.5)
    
    # Override final values for numerical stability
    if len(alpha_bar_edges) >= 2:
        alpha_bar_edges[-2] = 0.2
        alpha_bar_edges[-1] = 0.01

    alpha_bar_edges = torch.tensor(alpha_bar_edges[: len(t_edges)])

    betas = bucket_schedule(T, t_edges, alpha_bar_edges)
    
    # Sanity checks
    assert len(betas) == timesteps, f"Expected {timesteps} betas, got {len(betas)}"
    assert (betas > 0).all(), "All betas must be positive"
    assert (betas < 1).all(), "All betas must be < 1"
    
    return betas

def verify_moment_matching(timesteps=1000, min_L=3):
    """
    Verify that moment-matching holds at bucket boundaries.
    
    Note: Moment-matching only works for L >= 3 approximately, because
    ψ₁(L) < 1 for L <= 2, making the ratio formula produce negative values.
    The final bucket edges (L=2,1,0) are hardcoded empirically.
    
    Args:
        timesteps: Number of diffusion timesteps
        min_L: Minimum L value to check (default 3, since L<=2 uses hardcoded values)
    """
    scale = timesteps / 1000.0
    t_edges = [int(round(t * scale)) for t in _BASE_T_EDGES]
    t_edges[-1] = timesteps
    
    betas = make_betas(timesteps)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    
    # Prepend 1.0 for t=0
    alpha_bar_full = torch.cat([torch.tensor([1.0]), alpha_bar])
    
    Ls = [100] + list(range(64, 0, -1)) + [0]
    
    print(f"Verifying moment-matching for T={timesteps}")
    print(f"(Checking L >= {min_L}; smaller L values use empirical overrides)")
    print("-" * 60)
    
    errors = []
    for i, (t_edge, L) in enumerate(zip(t_edges[:-1], Ls[:-1])):
        if i == 0:
            continue
        
        L_prev = Ls[i - 1]
        t_prev = t_edges[i - 1]
        
        # Skip small L values where moment-matching doesn't apply
        # (ψ₁(L) < 1 for L <= 2, giving negative ratios)
        if L < min_L or L_prev < min_L:
            continue
        
        # Actual ratio from schedule
        actual_ratio = (alpha_bar_full[t_edge] / alpha_bar_full[t_prev]).item()
        
        # Expected ratio from moment-matching
        expected_ratio = get_ratio(float(L), float(L_prev)).item()
        
        error = abs(actual_ratio - expected_ratio)
        errors.append(error)
        
        if error > 1e-4:
            print(f"  t={t_edge:5d} (L={L:2d}): ratio={actual_ratio:.6f}, "
                  f"expected={expected_ratio:.6f}, error={error:.2e}")
    
    max_error = max(errors) if errors else 0
    
    if max_error < 1e-4:
        print(f"\n✓ Moment-matching verified for L >= {min_L}!")
        print(f"  Max error: {max_error:.2e}")
    else:
        print(f"\n✗ Errors detected (max: {max_error:.2e})")
    
    # Also print info about the schedule
    print(f"\nSchedule info:")
    print(f"  Total timesteps: {timesteps}")
    print(f"  Bucket edges: {len(t_edges)} (L=100 to L=0)")
    print(f"  α̅ range: [{alpha_bar.min():.6f}, {alpha_bar.max():.6f}]")
    print(f"  β range: [{betas.min():.6f}, {betas.max():.6f}]")
    
    return max_error

if __name__ == "__main__":

    for T in [1000, 5000, 10000]:
        print(f"\n{'='*60}")
        betas = make_betas(T)
        print(f"T={T}: betas shape={betas.shape}, "
              f"min={betas.min():.6f}, max={betas.max():.6f}")
        verify_moment_matching(T)