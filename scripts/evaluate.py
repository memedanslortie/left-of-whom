"""Evaluate every approach on the same footing, on the held-out test split.

Inputs (produced by ``kaggle/export_assets.ipynb``, not distributed, see README):
    data/pairs.csv            one row per image: relations, split, the 39 features
    data/predictions_all.csv  the two trained networks' probabilities for every image × order × word

Outputs:
    results/metrics.json      every number quoted in the README
    results/confusion_*.json  4-class confusion matrices

Two views of the same task are reported.

* **Relation accuracy** (the readable one): for each ordered pair, which of the four words is true
  from the camera, and which is true from B. Chance = 25 %. For the networks, the predicted word is
  the one with the highest probability.
* **4-class accuracy** (the internship's metric): ask every word for every ordered pair and score the
  answer both / egocentric / exocentric / neither. "Always neither" already gets ~58 %.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from leftofwhom import geometry  # noqa: E402
from leftofwhom.features import FAMILIES, FEATURE_COLUMNS, swap_pair  # noqa: E402
from leftofwhom.protocol import CLASSES, WORDS, label  # noqa: E402

DATA, RES = ROOT / "data", ROOT / "results"
RES.mkdir(exist_ok=True)


# ---------------------------------------------------------------- data
def ordered(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per ordered pair (A→B and B→A), with the right features and relations."""
    out = []
    for _, r in pairs.iterrows():
        f = {c: float(r[c]) for c in FEATURE_COLUMNS}
        for order, feats, er, xr in (("01", f, r.ego_rel01, r.exo_rel01),
                                     ("10", swap_pair(f), r.ego_rel10, r.exo_rel10)):
            if er in WORDS and xr in WORDS:
                out.append({"image_id": r.image_id, "split": r.split, "order": order,
                            "ego_rel": er, "exo_rel": xr, **feats})
    return pd.DataFrame(out)


def engineered(df: pd.DataFrame) -> pd.DataFrame:
    """The 39 features plus sin/cos of the orientations (an angle of 359° is next to 1°)."""
    X = df[FEATURE_COLUMNS].copy()
    for who in "AB":
        t = np.radians(df[f"orientation_{who}"])
        X[f"sin_{who}"], X[f"cos_{who}"] = np.sin(t), np.cos(t)
    return X


# ---------------------------------------------------------------- scoring
def four_class_from_relations(ego_pred, exo_pred, ego_true, exo_true):
    """Score relation predictions with the internship's protocol: ask the 4 words."""
    y, p = [], []
    for ep, xp, et, xt in zip(ego_pred, exo_pred, ego_true, exo_true):
        for w in WORDS:
            y.append(label(w == et, w == xt))
            p.append(label(w == ep, w == xp))
    return np.array(y), np.array(p)


def confusion(y, p):
    m = pd.crosstab(pd.Categorical(y, CLASSES), pd.Categorical(p, CLASSES), dropna=False)
    return m.reindex(index=CLASSES, columns=CLASSES, fill_value=0).values.tolist()


def summary(name, ego_pred, exo_pred, ego_true, exo_true):
    ego_pred, exo_pred = np.asarray(ego_pred), np.asarray(exo_pred)
    ego_true, exo_true = np.asarray(ego_true), np.asarray(exo_true)
    y, p = four_class_from_relations(ego_pred, exo_pred, ego_true, exo_true)
    differ = ego_true != exo_true
    s = {
        "ego_rel_acc": float((ego_pred == ego_true).mean()),
        "exo_rel_acc": float((exo_pred == exo_true).mean()),
        "both_rel_acc": float(((ego_pred == ego_true) & (exo_pred == exo_true)).mean()),
        "exo_rel_acc_when_ego_differs": float((exo_pred[differ] == exo_true[differ]).mean()),
        "acc4": float((y == p).mean()),
        "n_ordered_pairs": int(len(ego_true)),
    }
    for c in CLASSES:  # per-class F1 of the 4-class view
        tp = ((y == c) & (p == c)).sum()
        prec, rec = tp / max((p == c).sum(), 1), tp / max((y == c).sum(), 1)
        s[f"f1_{c}"] = float(2 * prec * rec / max(prec + rec, 1e-9))
    print(f"  {name:<34} ego {s['ego_rel_acc']:.3f}  exo {s['exo_rel_acc']:.3f}  "
          f"both {s['both_rel_acc']:.3f}  acc4 {s['acc4']:.3f}")
    return s, confusion(y, p)


# ---------------------------------------------------------------- approaches
def networks(pred: pd.DataFrame, split: str):
    """Relations predicted by the trained networks: argmax of the probability over the 4 words."""
    out = {}
    sub = pred[pred.split == split]
    for col in [c[:-4] for c in pred.columns if c.endswith("_ego") and c not in ("ego_rel_ego",)]:
        if col + "_exo" not in pred.columns:
            continue
        g = sub.pivot_table(index=["image_id", "order"], columns="word", values=[col + "_ego", col + "_exo"])
        rel = sub.drop_duplicates(["image_id", "order"]).set_index(["image_id", "order"])[["ego_rel", "exo_rel"]]
        rel = rel.loc[g.index]
        keep = rel.ego_rel.isin(WORDS) & rel.exo_rel.isin(WORDS)
        g, rel = g[keep.values], rel[keep.values]
        ego = g[col + "_ego"][WORDS].values.argmax(1)
        exo = g[col + "_exo"][WORDS].values.argmax(1)
        # how often the network says "true" for exactly one word, as it should
        n_ego = (g[col + "_ego"][WORDS].values > .5).sum(1)
        n_exo = (g[col + "_exo"][WORDS].values > .5).sum(1)
        out[col] = (np.array(WORDS)[ego], np.array(WORDS)[exo], rel.ego_rel.values, rel.exo_rel.values,
                    {"one_word_ego": float((n_ego == 1).mean()), "one_word_exo": float((n_exo == 1).mean())})
    return out


def sk_models():
    return {
        "logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                    max_leaf_nodes=15, l2_regularization=1.0,
                                                                    random_state=0),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 64), alpha=1e-3, max_iter=600,
                                                                     early_stopping=True, random_state=0)),
    }


def main():
    pairs = pd.read_csv(DATA / "pairs.csv")
    pairs = pairs[pairs.split.isin(["train", "val", "test"])]
    od = ordered(pairs)
    tr, va, te = (od[od.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    trva = pd.concat([tr, va], ignore_index=True)
    M, C = {"n_images": {s: int((pairs.split == s).sum()) for s in ("train", "val", "test")}}, {}

    # label statistics
    M["label_stats"] = {
        "ego_equals_exo_share": float((od.ego_rel == od.exo_rel).mean()),
        "ego_distribution": od.ego_rel.value_counts(normalize=True).round(4).to_dict(),
        "exo_distribution": od.exo_rel.value_counts(normalize=True).round(4).to_dict(),
    }
    print("ego == exo on", round(M["label_stats"]["ego_equals_exo_share"] * 100, 1), "% of ordered pairs")

    print("\nTEST split (never used for training or model selection)")
    res = {}
    # trivial baselines
    for name, e, x in [("always neither", ["none"] * len(te), ["none"] * len(te)),
                       ("majority word", [tr.ego_rel.mode()[0]] * len(te), [tr.exo_rel.mode()[0]] * len(te)),
                       ("exo := ego (ignore the viewpoint)", None, None)]:
        if e is None:  # predict the camera relation, perfectly, for both
            e, x = te.ego_rel.values, te.ego_rel.values
        res[name], C[name] = summary(name, e, x, te.ego_rel, te.exo_rel)

    # geometric rule
    params = geometry.fit(tr.normalized_x_diff, tr.normalized_z_diff, tr.orientation_B, tr.ego_rel, tr.exo_rel)
    params_A = geometry.fit(tr.normalized_x_diff, tr.normalized_z_diff, tr.orientation_A, tr.ego_rel, tr.exo_rel)
    acc_B = (geometry.exo_relation(tr.normalized_x_diff, tr.normalized_z_diff, tr.orientation_B,
                                   params["exo_depth_weight"], params["sign"]) == tr.exo_rel).mean()
    acc_A = (geometry.exo_relation(tr.normalized_x_diff, tr.normalized_z_diff, tr.orientation_A,
                                   params_A["exo_depth_weight"], params_A["sign"]) == tr.exo_rel).mean()
    M["geometry_params"] = {**params, "train_exo_acc_ref_B": float(acc_B), "train_exo_acc_ref_A": float(acc_A)}
    print("  geometry fitted on train:", M["geometry_params"])
    e = geometry.ego_relation(te.normalized_x_diff, te.normalized_z_diff, params["ego_depth_weight"])
    x = geometry.exo_relation(te.normalized_x_diff, te.normalized_z_diff, te.orientation_B,
                              params["exo_depth_weight"], params["sign"])
    res["geometric rule"], C["geometric rule"] = summary("geometric rule", e, x, te.ego_rel, te.exo_rel)

    # learned on the features (train + val, the networks used val for early stopping)
    Xtr, Xte = engineered(trva), engineered(te)
    fitted = {}
    for name, make in sk_models().items():
        me, mx = make().fit(Xtr, trva.ego_rel), make().fit(Xtr, trva.exo_rel)
        fitted[name] = (me, mx)
        res[name], C[name] = summary(name, me.predict(Xte), mx.predict(Xte), te.ego_rel, te.exo_rel)

    # the two networks from the internship
    pred = pd.read_csv(DATA / "predictions_all.csv")
    for name, (e, x, et, xt, cons) in networks(pred, "test").items():
        res[name], C[name] = summary(name, e, x, et, xt)
        res[name].update(cons)
    M["test"] = res

    # ablation: drop one family at a time (gradient boosting)
    print("\nAblation (gradient boosting, test)")
    abl = {}
    for fam, cols in FAMILIES.items():
        drop = set(cols) | ({"sin_A", "cos_A", "sin_B", "cos_B"} if fam == "orientation" else set())
        keep = [c for c in Xtr.columns if c not in drop]
        mk = sk_models()["gradient_boosting"]
        me, mx = mk().fit(Xtr[keep], trva.ego_rel), mk().fit(Xtr[keep], trva.exo_rel)
        abl[f"without_{fam}"], _ = summary(f"without {fam}", me.predict(Xte[keep]), mx.predict(Xte[keep]),
                                           te.ego_rel, te.exo_rel)
    M["ablation"] = abl

    # the networks on every split, internship metric (to compare with the numbers of the time)
    M["networks_full_protocol"] = {}
    for s in ("train", "val", "test"):
        for name, (e, x, et, xt, cons) in networks(pred, s).items():
            M["networks_full_protocol"].setdefault(name, {})[s], _ = summary(f"{name} [{s}]", e, x, et, xt)

    json.dump(M, open(RES / "metrics.json", "w"), indent=2)
    json.dump(C, open(RES / "confusion.json", "w"), indent=1)
    print("\nwritten", RES / "metrics.json")


if __name__ == "__main__":
    main()
