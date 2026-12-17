"""Hourly BikeNYC grids, in chronological order."""
import numpy as np
import torch
from torch.utils.data import TensorDataset

HOURS = (1, 2, 4)


def read_grid(path):
    import h5py
    with h5py.File(path, "r") as source:
        grid = source["data"][:].astype(np.float32)
    if grid.shape[1:] != (2, 16, 8) or not np.isfinite(grid).all():
        raise ValueError("Expected finite hourly grids [time, 2, 16, 8]")
    return torch.from_numpy(grid)


def synthetic(hours=360):
    rng = np.random.default_rng(7)
    t = np.arange(hours)[:, None, None, None]
    phase = np.array([7, 17])[None, :, None, None]
    base = rng.uniform(1, 8, (1, 2, 16, 8))
    rate = base * (2 + np.cos((t - phase) * np.pi / 12))
    return torch.tensor(rng.poisson(rate), dtype=torch.float32)


def windows(series):
    # unfold appends the time axis last. Targets include the first future hour.
    chunks = series.unfold(0, 10, 1).movedim(-1, 1)
    cumulative = chunks[:, 6:].cumsum(dim=1)
    return TensorDataset(chunks[:, :6], cumulative[:, [h - 1 for h in HOURS]])


def split(grid):
    a, b = int(.7 * len(grid)), int(.8 * len(grid))
    if min(a, b - a, len(grid) - b) < 10:
        raise ValueError("Each split needs at least ten hours")
    lo = grid[:a].amin(dim=(0, 2, 3), keepdim=True)
    scale = (grid[:a].amax(dim=(0, 2, 3), keepdim=True) - lo).clamp_min(1)
    scaled = (grid - lo) / scale
    sets = [windows(part) for part in (scaled[:a], scaled[a:b], scaled[b:])]
    return sets, lo, scale
