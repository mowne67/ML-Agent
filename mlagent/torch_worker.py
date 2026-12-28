"""Trains networks with PyTorch, one request after another, in a process of its own.

PyTorch hangs or crashes beside LightGBM and XGBoost on a Mac, so it never enters MLAgent's process.
This file runs as a script under the Python that holds PyTorch and imports nothing of MLAgent.
engines.py is the other end. A request is one JSON line and its arrays as 32-bit floats; so is the
answer, which holds plain weights and no Python objects.
"""
import json
import os
import sys

import numpy as np

out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)   # anything a library prints goes to the log, not into an answer

import torch  # noqa: E402
from torch import nn  # noqa: E402

# More threads were no faster on tables, and their number changes the last bits of the weights.
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "logistic": nn.Sigmoid, "leaky_relu": nn.LeakyReLU,
               "gelu": lambda: nn.GELU(approximate="tanh"), "silu": nn.SiLU}
PATIENCE, TOLERANCE = 10, 1e-4   # as in scikit-learn's networks


def build(cfg, width):
    parts = []
    for layer in cfg["layers"]:
        parts.append(nn.Linear(width, layer["units"]))
        width = layer["units"]
        if layer.get("batch_norm"):
            parts.append(nn.BatchNorm1d(width))
        parts.append(ACTIVATIONS[layer.get("activation") or cfg["activation"]]())
        if layer.get("dropout"):
            parts.append(nn.Dropout(layer["dropout"]))
    return nn.Sequential(*parts, nn.Linear(width, cfg["outputs"]))


def losses(cfg, scores, y):
    if cfg["loss"] == "squared":
        return nn.functional.mse_loss(scores[:, 0], y, reduction="none")
    if cfg["loss"] == "binary":
        return nn.functional.binary_cross_entropy_with_logits(scores[:, 0], y, reduction="none")
    return nn.functional.cross_entropy(scores, y.long(), reduction="none")


def train(cfg, X, y, w, *held):
    torch.manual_seed(cfg["seed"])
    net, n, parent = build(cfg, X.shape[1]), len(X), os.getppid()
    size = min(cfg["batch_size"], n)
    # scikit-learn divides its penalty by the batch size. The same setting means the same thing here.
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["alpha"] / size)
    best, stale, kept = float("inf"), 0, None
    for _ in range(cfg["max_iter"]):
        if os.getppid() != parent:
            sys.exit()   # nobody is waiting for the answer any more
        net.train()
        total = 0.0
        for rows in torch.randperm(n).split(size):
            if len(rows) < 2 and n > 1:
                continue   # batch normalization has nothing to normalize in one row
            optimizer.zero_grad()
            loss = (losses(cfg, net(X[rows]), y[rows]) * w[rows]).mean()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        score = total / n
        if held:
            net.eval()
            with torch.no_grad():
                score = (losses(cfg, net(held[0]), held[1]) * held[2]).mean().item()
        if not np.isfinite(score):
            raise ValueError("Training diverged. Lower the learning rate.")
        stale = 0 if score < best - TOLERANCE else stale + 1
        if score < best:
            best = score
            if held:
                kept = {k: v.clone() for k, v in net.state_dict().items()}
        if stale > PATIENCE:
            break
    if kept:
        net.load_state_dict(kept)
    weights = []
    for part in net:
        if isinstance(part, nn.Linear):
            weights += [part.weight.detach().numpy().T, part.bias.detach().numpy()]
        elif isinstance(part, nn.BatchNorm1d):
            weights += [t.detach().numpy() for t in (part.weight, part.bias, part.running_mean, part.running_var)]
    return weights


def main():
    while line := sys.stdin.buffer.readline():
        cfg = json.loads(line)
        arrays = [np.frombuffer(bytearray(sys.stdin.buffer.read(4 * int(np.prod(shape)))), np.float32).reshape(shape)
                  for shape in cfg["shapes"]]
        try:
            weights, answer = train(cfg, *map(torch.from_numpy, arrays)), {}
        except Exception as exc:
            weights, answer = [], {"error": str(exc)}
        out.write(json.dumps({**answer, "shapes": [array.shape for array in weights]}).encode() + b"\n")
        for array in weights:
            out.write(array.tobytes())
        out.flush()


if __name__ == "__main__":
    main()
