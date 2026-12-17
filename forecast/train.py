import argparse
import copy

import torch
from torch.utils.data import DataLoader

from .data import HOURS, read_grid, split, synthetic
from .model import FlowGRU


def train(train_set, validation, epochs, patience=8):
    torch.manual_seed(17)
    model = FlowGRU()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    loss = torch.nn.MSELoss()
    batches = DataLoader(train_set, batch_size=64, shuffle=True)
    best = float("inf")
    checkpoint = None
    for epoch in range(epochs):
        model.train()
        for x, target in batches:
            optimizer.zero_grad()
            error = loss(model(x), target)
            error.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            x, target = validation.tensors
            score = loss(model(x), target).item()
        if score < best:
            checkpoint = copy.deepcopy(model.state_dict())
            best, best_epoch = score, epoch
        elif checkpoint is None or epoch - best_epoch >= patience:
            break
    if checkpoint is None:
        raise ValueError("No finite validation loss")
    model.load_state_dict(checkpoint)
    return model.eval()


@torch.no_grad()
def evaluate(model, dataset, lo, scale):
    x, y = dataset.tensors
    outputs = model(x)
    for idx, hours in enumerate(HOURS):
        truth = y[:, idx] * scale + hours * lo
        predictions = {
            "last-hour": x[:, -1] * hours,
            "conv-gru": outputs[:, idx],
        }
        for name, pred in predictions.items():
            diff = (pred * scale + hours * lo - truth).abs()
            for channel, direction in enumerate(("in", "out")):
                d = diff[:, channel]
                actual = truth[:, channel].abs()
                mask = actual > 1e-6
                mape = (d[mask] / actual[mask]).mean() * 100 if mask.any() else float("nan")
                print(f"{name:10} {hours}h {direction:3} MAE {d.mean():.3f} "
                      f"RMSE {d.square().mean().sqrt():.3f} MAPE {mape:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", help="BikeNYC HDF5 file with a data array")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    torch.set_num_threads(1)
    grid = read_grid(args.h5) if args.h5 else synthetic()
    print("Dataset:", "HDF5" if args.h5 else "synthetic")
    (training, validation, test), lo, scale = split(grid)
    evaluate(train(training, validation, args.epochs), test, lo, scale)
