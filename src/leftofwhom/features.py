"""Geometric features for a pair of people (A, B) in one image.

Inputs are the two instance masks (COCO) and a monocular depth map (ZoeDepth, metric).
The output is the 39-dimensional vector used by every model of the project.

Cleaned-up version of the extraction notebook (``notebooks/original/03_extract_geometric_features.py``).
Two things changed on purpose:

* ``angle_2d`` is kept in ``(-180, 180]`` for both orders of the pair. The original augmentation
  mapped swapped pairs to ``[0, 360)``, so a model could tell a swapped pair from an original one
  from this single feature.
* ratios use a small epsilon instead of returning ``None``.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6

FEATURE_COLUMNS = [
    "bbox_center_A_x", "bbox_center_A_y", "bbox_center_B_x", "bbox_center_B_y",
    "dist_2d_pixels", "angle_2d", "orientation_A", "orientation_B",
    "bbox_width_A", "bbox_height_A", "bbox_width_B", "bbox_height_B",
    "bbox_area_A", "bbox_area_B",
    "avg_depth_A", "median_depth_A", "min_depth_A", "max_depth_A", "std_depth_A", "depth_range_A",
    "depth_variance_A", "surface_area_A",
    "avg_depth_B", "median_depth_B", "min_depth_B", "max_depth_B", "std_depth_B", "depth_range_B",
    "depth_variance_B", "surface_area_B",
    "depth_diff_AB", "depth_ratio_AB", "dist_3d",
    "normalized_x_diff", "normalized_y_diff", "normalized_z_diff",
    "area_ratio", "depth_std_ratio", "depth_range_ratio",
]

# Feature families, used for the ablation study.
FAMILIES = {
    "position": ["bbox_center_A_x", "bbox_center_A_y", "bbox_center_B_x", "bbox_center_B_y",
                 "dist_2d_pixels", "angle_2d", "normalized_x_diff", "normalized_y_diff"],
    "size": ["bbox_width_A", "bbox_height_A", "bbox_width_B", "bbox_height_B", "bbox_area_A",
             "bbox_area_B", "surface_area_A", "surface_area_B", "area_ratio"],
    "depth": ["avg_depth_A", "median_depth_A", "min_depth_A", "max_depth_A", "std_depth_A",
              "depth_range_A", "depth_variance_A", "avg_depth_B", "median_depth_B", "min_depth_B",
              "max_depth_B", "std_depth_B", "depth_range_B", "depth_variance_B", "depth_diff_AB",
              "depth_ratio_AB", "dist_3d", "normalized_z_diff", "depth_std_ratio", "depth_range_ratio"],
    "orientation": ["orientation_A", "orientation_B"],
}


def binary_mask(mask: np.ndarray) -> np.ndarray:
    """COCO masks are exported as grey images; the object is the brightest value."""
    return (mask == mask.max()).astype(bool)


def bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("empty mask")
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def depth_stats(depth: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if mask.shape != depth.shape:
        raise ValueError(f"mask {mask.shape} and depth {depth.shape} differ; resize the mask first")
    v = depth[mask]
    if v.size == 0:
        raise ValueError("mask has no pixel")
    return {
        "avg_depth": float(v.mean()),
        "median_depth": float(np.median(v)),
        "min_depth": float(v.min()),
        "max_depth": float(v.max()),
        "std_depth": float(v.std()),
        "depth_range": float(v.max() - v.min()),
        "depth_variance": float(v.var()),
        "surface_area": float(mask.sum()),
    }


def backproject(x: float, y: float, z: float, w: int, h: int) -> tuple[float, float, float]:
    """Crude pinhole back-projection used throughout the project (no intrinsics available):
    the image plane is mapped to [-1, 1] and scaled by depth."""
    return (x - w / 2) / (w / 2) * z, (y - h / 2) / (h / 2) * z, z


def pair_features(mask_a: np.ndarray, mask_b: np.ndarray, depth: np.ndarray,
                  orientation_a: float, orientation_b: float) -> dict[str, float]:
    """All 39 features for the ordered pair (A, B). Masks must already be boolean and
    have the depth map's resolution."""
    h, w = depth.shape
    feats: dict[str, float] = {}
    centers = {}
    for who, m in (("A", mask_a), ("B", mask_b)):
        x0, y0, x1, y1 = bbox(m)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        centers[who] = (cx, cy)
        feats.update({
            f"bbox_center_{who}_x": cx, f"bbox_center_{who}_y": cy,
            f"bbox_width_{who}": x1 - x0, f"bbox_height_{who}": y1 - y0,
            f"bbox_area_{who}": (x1 - x0) * (y1 - y0),
        })
        feats.update({f"{k}_{who}": v for k, v in depth_stats(depth, m).items()})
    feats["orientation_A"], feats["orientation_B"] = float(orientation_a), float(orientation_b)

    (xa, ya), (xb, yb) = centers["A"], centers["B"]
    za, zb = feats["avg_depth_A"], feats["avg_depth_B"]
    Xa, Ya, _ = backproject(xa, ya, za, w, h)
    Xb, Yb, _ = backproject(xb, yb, zb, w, h)
    feats.update({
        "dist_2d_pixels": float(np.hypot(xa - xb, ya - yb)),
        "angle_2d": float(np.degrees(np.arctan2(yb - ya, xb - xa))),
        "depth_diff_AB": za - zb,
        "depth_ratio_AB": za / (zb + EPS),
        "dist_3d": float(np.sqrt((Xa - Xb) ** 2 + (Ya - Yb) ** 2 + (za - zb) ** 2)),
        "normalized_x_diff": Xa - Xb,
        "normalized_y_diff": Ya - Yb,
        "normalized_z_diff": za - zb,
        "area_ratio": feats["bbox_area_A"] / (feats["bbox_area_B"] + EPS),
        "depth_std_ratio": feats["std_depth_A"] / (feats["std_depth_B"] + EPS),
        "depth_range_ratio": feats["depth_range_A"] / (feats["depth_range_B"] + EPS),
    })
    return {k: feats[k] for k in FEATURE_COLUMNS}


def wrap180(angle: float) -> float:
    """Map any angle in degrees to (-180, 180]."""
    a = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def swap_pair(f: dict[str, float]) -> dict[str, float]:
    """Features of the pair (B, A) computed from those of (A, B), without touching the image.

    This is the augmentation of the project: each annotated pair gives two training pairs,
    since ESCRIME annotates both ``rel01`` (A relative to B) and ``rel10`` (B relative to A).
    """
    g = dict(f)
    for k in FEATURE_COLUMNS:
        if k.endswith("_A") or "_A_" in k:
            kb = k.replace("_A", "_B")
            g[k], g[kb] = f[kb], f[k]
    for k in ("depth_diff_AB", "normalized_x_diff", "normalized_y_diff", "normalized_z_diff"):
        g[k] = -f[k]
    for k in ("depth_ratio_AB", "area_ratio", "depth_std_ratio", "depth_range_ratio"):
        g[k] = 1.0 / f[k] if f[k] else f[k]
    g["angle_2d"] = wrap180(f["angle_2d"] + 180.0)
    return g
