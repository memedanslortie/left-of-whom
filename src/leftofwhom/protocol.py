"""From annotated pairs to training samples.

Task: given an image with two people A and B and a direction word ``w`` (left, right, front,
behind), say whether "A is ``w`` of B" holds

* from the **camera's** point of view (egocentric), and/or
* from **B's own** point of view (exocentric, B's left is not the camera's left when B faces us).

Each sample therefore has two binary targets (ego, exo), which give four classes:
``both``, ``egocentric``, ``exocentric``, ``neither``.

Two protocols are implemented:

``sampled``  the internship protocol: for each pair, the correct words, plus one wrong word drawn
             at random as a ``neither`` example;
``full``     the protocol used in this repository's evaluation: the four words are asked for every
             pair, so nothing depends on a random draw and every pair weighs the same.
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, swap_pair

WORDS = ["left", "right", "front", "behind"]
CLASSES = ["both", "egocentric", "exocentric", "neither"]


def label(ego_true: bool, exo_true: bool) -> str:
    if ego_true and exo_true:
        return "both"
    if ego_true:
        return "egocentric"
    if exo_true:
        return "exocentric"
    return "neither"


def to_classes(p_ego, p_exo, threshold: float = 0.5) -> np.ndarray:
    e = np.asarray(p_ego) > threshold
    x = np.asarray(p_exo) > threshold
    return np.where(e & x, "both", np.where(e, "egocentric", np.where(x, "exocentric", "neither")))


def ordered_pairs(pairs: pd.DataFrame):
    """Yield (row, order, features, ego_rel, exo_rel) for A→B ("01") and B→A ("10")."""
    for _, r in pairs.iterrows():
        f = {c: float(r[c]) for c in FEATURE_COLUMNS}
        yield r, "01", f, r["ego_rel01"], r["exo_rel01"]
        yield r, "10", swap_pair(f), r["ego_rel10"], r["exo_rel10"]


def full_protocol(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r, order, f, er, xr in ordered_pairs(pairs):
        if er not in WORDS or xr not in WORDS:
            continue
        for w in WORDS:
            rows.append({"image_id": r["image_id"], "split": r["split"], "order": order, "word": w,
                         "ego_rel": er, "exo_rel": xr, "ego_true": int(w == er), "exo_true": int(w == xr),
                         "label": label(w == er, w == xr), **f})
    return pd.DataFrame(rows)


def sampled_protocol(pairs: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for r, order, f, er, xr in ordered_pairs(pairs):
        if er not in WORDS or xr not in WORDS:
            continue
        words = [er] if er == xr else [er, xr]
        wrong = [w for w in WORDS if w not in words]
        for w in words + [rng.choice(wrong)]:
            rows.append({"image_id": r["image_id"], "split": r["split"], "order": order, "word": w,
                         "ego_rel": er, "exo_rel": xr, "ego_true": int(w == er), "exo_true": int(w == xr),
                         "label": label(w == er, w == xr), **f})
    return pd.DataFrame(rows)
