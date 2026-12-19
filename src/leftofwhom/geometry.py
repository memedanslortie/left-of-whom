"""A rule-based baseline: no learning, just geometry.

Seen from above, with the camera at the bottom looking up (``x`` to the right, ``z`` away from the
camera), A and B are two points and B faces some direction.

* **Egocentric** relation of A to B: the axis (lateral or depth) on which A and B differ the most,
  in the camera's frame. Left/right comes from ``x``, front/behind from ``z`` (closer = in front).
* **Exocentric** relation of A to B: the same thing after rotating the scene into B's frame, using
  B's body orientation (MEBOW convention: 0° = back to the camera, 180° = facing the camera).

Pseudo-3D coordinates come from the features (``normalized_x_diff`` and ``normalized_z_diff``,
i.e. A − B), so the only free parameters are how to weigh depth against lateral offset, and the
sign convention of the orientation angle. Both are chosen on the training split.
"""
from __future__ import annotations

import numpy as np

WORDS = np.array(["left", "right", "front", "behind"])


def body_frame(theta_deg, sign: int = 1):
    """Unit vectors (forward, right) of a person, in the camera's top-down frame (x, z)."""
    phi = np.radians(sign * np.asarray(theta_deg, dtype=float))
    forward = np.stack([np.sin(phi), np.cos(phi)], axis=-1)
    right = np.stack([np.cos(phi), -np.sin(phi)], axis=-1)
    return forward, right


def dominant_word(lateral, depth_fwd, depth_weight: float):
    """lateral > 0 means 'right'; depth_fwd > 0 means 'front'."""
    lateral, depth_fwd = np.asarray(lateral, float), np.asarray(depth_fwd, float)
    use_depth = np.abs(depth_fwd) * depth_weight > np.abs(lateral)
    return np.where(use_depth, np.where(depth_fwd > 0, "front", "behind"),
                    np.where(lateral > 0, "right", "left"))


def ego_relation(dx, dz, depth_weight: float = 1.0):
    """A relative to B from the camera. dx, dz = A − B. A is 'in front' when closer (dz < 0)."""
    return dominant_word(dx, -np.asarray(dz, float), depth_weight)


def exo_relation(dx, dz, theta_ref, depth_weight: float = 1.0, sign: int = 1):
    """A relative to B from B's point of view (theta_ref = B's orientation)."""
    f, r = body_frame(theta_ref, sign)
    d = np.stack([np.asarray(dx, float), np.asarray(dz, float)], axis=-1)
    return dominant_word((d * r).sum(-1), (d * f).sum(-1), depth_weight)


def fit(dx, dz, theta_b, ego_true, exo_true, weights=np.geomspace(0.05, 20, 61)):
    """Grid search of the two depth weights and of the angle sign, on training pairs."""
    best_ego = max(weights, key=lambda w: (ego_relation(dx, dz, w) == ego_true).mean())
    best = (-1.0, None, None)
    for sign in (1, -1):
        for w in weights:
            acc = (exo_relation(dx, dz, theta_b, w, sign) == exo_true).mean()
            if acc > best[0]:
                best = (acc, w, sign)
    return {"ego_depth_weight": float(best_ego), "exo_depth_weight": float(best[1]), "sign": int(best[2])}
