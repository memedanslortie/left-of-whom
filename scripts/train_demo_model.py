"""A small model for the browser demo, trained on the top-down geometry only.

The demo lets you move two people on a map seen from above and turn them around. To answer
live, it needs a model whose inputs are exactly what the map shows:

    dx, dz            A − B in the pseudo-3D frame of the project (lateral, depth)
    sin/cos θA, θB    body orientations

Two small MLPs (16-16, tanh) are trained on train + val, one for the camera relation and one for
B's relation, each a 4-way softmax over left / right / front / behind. Their weights are written
to ``docs/model.json`` and evaluated in plain JavaScript (``docs/app.js``).

Also writes ``results/demo_model.json`` (test accuracy of this reduced model) and the decision maps
used by ``scripts/make_figures.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import ordered  # noqa: E402
from leftofwhom.protocol import WORDS  # noqa: E402

INPUTS = ["dx", "dz", "sin_A", "cos_A", "sin_B", "cos_B"]


def demo_inputs(df: pd.DataFrame) -> np.ndarray:
    ta, tb = np.radians(df.orientation_A), np.radians(df.orientation_B)
    return np.column_stack([df.normalized_x_diff, df.normalized_z_diff,
                            np.sin(ta), np.cos(ta), np.sin(tb), np.cos(tb)])


def export(scaler: StandardScaler, clf: MLPClassifier) -> dict:
    order = [list(clf.classes_).index(w) for w in WORDS]  # output columns in WORDS order
    W = [w.tolist() for w in clf.coefs_]
    b = [x.tolist() for x in clf.intercepts_]
    W[-1] = np.asarray(clf.coefs_[-1])[:, order].round(5).tolist()
    b[-1] = np.asarray(clf.intercepts_[-1])[order].round(5).tolist()
    W = [np.round(np.asarray(w), 5).tolist() for w in W]
    b = [np.round(np.asarray(x), 5).tolist() for x in b]
    return {"mean": scaler.mean_.round(5).tolist(), "scale": scaler.scale_.round(5).tolist(),
            "W": W, "b": b, "activation": clf.activation, "classes": WORDS}


def main():
    pairs = pd.read_csv(ROOT / "data" / "pairs.csv")
    od = ordered(pairs[pairs.split.isin(["train", "val", "test"])])
    fit_df, te = od[od.split != "test"], od[od.split == "test"]
    X, Xte = demo_inputs(fit_df), demo_inputs(te)
    sc = StandardScaler().fit(X)
    out, res = {"inputs": INPUTS, "words": WORDS}, {}
    # range of the map: 2nd-98th percentile of the offsets
    out["range"] = {"dx": np.percentile(np.abs(od.normalized_x_diff), 95).round(3).item(),
                    "dz": np.percentile(np.abs(od.normalized_z_diff), 95).round(3).item()}
    for target in ("ego", "exo"):
        clf = MLPClassifier((16, 16), activation="tanh", alpha=1e-3, max_iter=2000,
                            early_stopping=True, random_state=0, n_iter_no_change=40)
        clf.fit(sc.transform(X), fit_df[f"{target}_rel"])
        acc = float((clf.predict(sc.transform(Xte)) == te[f"{target}_rel"]).mean())
        res[f"{target}_rel_acc_test"] = acc
        out[target] = export(sc, clf)
        print(target, "test relation accuracy", round(acc, 3))
    (ROOT / "docs").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "docs" / "model.json", "w"), separators=(",", ":"))
    json.dump(res, open(ROOT / "results" / "demo_model.json", "w"), indent=2)
    json.dump(res, open(ROOT / "docs" / "demo_metrics.json", "w"))


if __name__ == "__main__":
    main()
