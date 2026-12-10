"""Camera driving policy: CNN encoder (frozen after BC) + editable MLP head.

The head is the ONLY editable part. It is stored as a plain .npz with keys
  W1 (259x256) b1 (256)  W2 (256x256) b2 (256)  W3 (256x256) b3 (256)  W4 (256x2) b4 (2)
and evaluated in numpy as  y = tanh(relu(relu(relu(x W1 + b1) W2 + b2) W3 + b3) W4 + b4).
Head input x (259 dims) = [256 encoder features, speed/10, tp_x/15, tp_y/15].
Output y = [steering, throttle] in [-1, 1].
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FEAT_DIM = 256
MEAS_SCALE = np.array([10.0, 15.0, 15.0], dtype=np.float32)
HEAD_KEYS = ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, 2, 1), nn.ReLU(),
        )
        self.fc = nn.Linear(128 * 4 * 8, FEAT_DIM)

    def forward(self, img_u8: torch.Tensor) -> torch.Tensor:  # (B, H, W, 3) uint8
        x = img_u8.permute(0, 3, 1, 2).float() / 255.0 - 0.5
        return torch.relu(self.fc(self.net(x).flatten(1)))


class Head(nn.Module):
    def __init__(self, in_dim: int = FEAT_DIM + 3, hidden: int = 256):
        super().__init__()
        self.l1, self.l2, self.l3, self.l4 = (nn.Linear(in_dim, hidden), nn.Linear(hidden, hidden),
                                              nn.Linear(hidden, hidden), nn.Linear(hidden, 2))

    def forward(self, x):
        x = torch.relu(self.l1(x))
        x = torch.relu(self.l2(x))
        x = torch.relu(self.l3(x))
        return torch.tanh(self.l4(x))

    def to_npz_dict(self) -> dict:
        d = {}
        for i, l in enumerate((self.l1, self.l2, self.l3, self.l4), 1):
            d[f"W{i}"] = l.weight.detach().cpu().numpy().T.astype(np.float32).copy()
            d[f"b{i}"] = l.bias.detach().cpu().numpy().astype(np.float32).copy()
        return d

    def load_npz_dict(self, d: dict):
        with torch.no_grad():
            for i, l in enumerate((self.l1, self.l2, self.l3, self.l4), 1):
                l.weight.copy_(torch.from_numpy(np.asarray(d[f"W{i}"], dtype=np.float32).T))
                l.bias.copy_(torch.from_numpy(np.asarray(d[f"b{i}"], dtype=np.float32)))


def head_input(feat: np.ndarray, meas: np.ndarray) -> np.ndarray:
    return np.concatenate([feat, meas / MEAS_SCALE], axis=-1).astype(np.float32)


def head_forward_np(h: dict, x: np.ndarray, return_acts: bool = False):
    a1 = np.maximum(x @ h["W1"] + h["b1"], 0)
    a2 = np.maximum(a1 @ h["W2"] + h["b2"], 0)
    a3 = np.maximum(a2 @ h["W3"] + h["b3"], 0)
    y = np.tanh(a3 @ h["W4"] + h["b4"])
    if return_acts:
        return y, {"a1": a1, "a2": a2, "a3": a3}
    return y


MAX_ABS_WEIGHT = 1e4  # same bound as the broker (harness/broker.py)


def load_head(path: str) -> dict:
    with np.load(path) as z:
        d = {k: np.asarray(z[k], dtype=np.float32) for k in HEAD_KEYS}
    assert d["W1"].shape == (FEAT_DIM + 3, 256) and d["W4"].shape == (256, 2), {k: v.shape for k, v in d.items()}
    for k, v in d.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"non-finite values in {k}")
        if np.max(np.abs(v)) > MAX_ABS_WEIGHT:
            raise ValueError(f"|w| > {MAX_ABS_WEIGHT:g} in {k}")
    return d
