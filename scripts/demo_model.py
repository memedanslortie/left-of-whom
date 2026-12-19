"""NumPy forward pass of docs/model.json (the same arithmetic as docs/app.js)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORDS = ["left", "right", "front", "behind"]


def load(path=ROOT / "docs" / "model.json"):
    return json.load(open(path))


def forward(net: dict, X: np.ndarray) -> np.ndarray:
    h = (X - np.array(net["mean"])) / np.array(net["scale"])
    act = np.tanh if net["activation"] == "tanh" else (lambda z: np.maximum(z, 0))
    for i, (W, b) in enumerate(zip(net["W"], net["b"])):
        h = h @ np.array(W) + np.array(b)
        if i < len(net["W"]) - 1:
            h = act(h)
    h = np.exp(h - h.max(-1, keepdims=True))
    return h / h.sum(-1, keepdims=True)


def inputs(dx, dz, theta_a, theta_b):
    dx, dz = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dz, float))
    ta = np.radians(np.broadcast_to(theta_a, dx.shape))
    tb = np.radians(np.broadcast_to(theta_b, dx.shape))
    return np.stack([dx, dz, np.sin(ta), np.cos(ta), np.sin(tb), np.cos(tb)], -1)


def grid_maps(model: dict, theta_b: float, theta_a: float = 180.0, n: int = 241, rx=None, rz=None):
    rx = rx or model["range"]["dx"]
    rz = rz or model["range"]["dz"]
    xs, zs = np.linspace(-rx, rx, n), np.linspace(-rz, rz, n)
    DX, DZ = np.meshgrid(xs, zs)
    X = inputs(DX, DZ, theta_a, theta_b).reshape(-1, 6)
    ego = forward(model["ego"], X).reshape(n, n, 4)
    exo = forward(model["exo"], X).reshape(n, n, 4)
    return xs, zs, ego, exo
