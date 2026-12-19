"""Every figure of the README, written to assets/.

Needs data/ (Kaggle export), results/ (scripts/evaluate.py) and docs/model.json
(scripts/train_demo_model.py).

Colour encoding, used everywhere: blue = the camera's point of view (egocentric),
orange = person B's point of view (exocentric). Depth maps are grey (no viewpoint).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patches  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import demo_model as dm  # noqa: E402

ASSETS, DATA, RES = ROOT / "assets", ROOT / "data", ROOT / "results"
ASSETS.mkdir(exist_ok=True)

# ---------------------------------------------------------------- style
EGO, EXO = "#257de0", "#f47230"             # validated pair (CVD ΔE 18+, normal 35)
EGO_T = ["#e6f0fc", "#c4dcf8"]              # tints: lateral words, depth words
EXO_T = ["#fdebe1", "#fbd2bb"]
INK, INK2, GRID, ACCENT = "#1d2433", "#5b6475", "#dfe3ea", "#06668C"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})
WORD_TINT = {"left": 0, "right": 0, "front": 1, "behind": 1}
PHRASE = {"left": "to the left of", "right": "to the right of", "front": "in front of", "behind": "behind"}


def save(fig, name, dpi=150):
    fig.savefig(ASSETS / name, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- top-down helpers
def facing(theta):
    """Unit facing vector on the top-down map (x right, z away from the camera).
    Sign convention chosen on the training data (see src/leftofwhom/geometry.py)."""
    t = np.radians(theta)
    return np.array([-np.sin(t), np.cos(t)])


def draw_person(ax, xy, theta, color, label, r=0.2, z=5):
    x, y = xy
    f = facing(theta)
    side = np.array([f[1], -f[0]])
    nose = np.array([x, y]) + f * r * 2.1
    ax.add_patch(patches.Polygon([nose, np.array([x, y]) + side * r * 0.75, np.array([x, y]) - side * r * 0.75],
                                 closed=True, fc=color, ec="white", lw=1.5, zorder=z))
    ax.add_patch(patches.Circle((x, y), r, fc=color, ec="white", lw=2, zorder=z + 1))
    ax.text(x, y, label, ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=z + 2)


def draw_camera(ax, x, y, s=0.22):
    ax.add_patch(patches.FancyBboxPatch((x - s * 1.4, y - s * 0.7), s * 2.8, s * 1.4,
                                        boxstyle="round,pad=0.02,rounding_size=0.06", fc=INK, ec="none",
                                        clip_on=False, zorder=6))
    ax.add_patch(patches.Polygon([(x - s * 0.5, y + s * 0.7), (x + s * 0.5, y + s * 0.7), (x + s * 0.8, y + s * 1.2),
                                  (x - s * 0.8, y + s * 1.2)], fc=INK, ec="none", clip_on=False, zorder=6))
    ax.add_patch(patches.Circle((x, y), s * 0.42, fc="white", ec="none", clip_on=False, zorder=7))
    ax.text(x, y - s * 1.45, "camera", ha="center", va="top", fontsize=9, color=INK2, clip_on=False)


def region_map(ax, xs, zs, P, tints, words_alpha=1.0):
    lab = P.argmax(-1)
    rgb = np.zeros(lab.shape + (3,))
    for k, w in enumerate(dm.WORDS):
        c = matplotlib.colors.to_rgb(tints[WORD_TINT[w]])
        rgb[lab == k] = c
    # 2px-ish white borders between regions
    edge = np.zeros(lab.shape, bool)
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    rgb[edge] = 1.0
    ax.imshow(rgb, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], interpolation="nearest", zorder=0)
    # direct labels at the region's centre of mass (inside the region)
    X, Z = np.meshgrid(xs, zs)
    for k, w in enumerate(dm.WORDS):
        m = lab == k
        if m.sum() < 150:
            continue
        # pick the region point farthest from B but well inside: median of the outer half
        d = np.hypot(X[m], Z[m])
        sel = d > np.percentile(d, 55)
        cx, cz = np.median(X[m][sel]), np.median(Z[m][sel])
        ax.text(cx, cz, w, ha="center", va="center", fontsize=11, color=INK, alpha=words_alpha, zorder=3)
    return lab


def style_map(ax, rx, rz):
    ax.set_xlim(-rx, rx)
    ax.set_ylim(-rz, rz)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- hero animation
def hero_gif():
    model = dm.load()
    rx, rz = 3.0, 2.0
    A = np.array([-1.75, 0.35])
    thetas = np.arange(0, 360, 6)
    frames = []
    for th in thetas:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.17, wspace=0.08)
        xs, zs, ego, exo = dm.grid_maps(model, th, theta_a=180, n=241, rx=rx, rz=rz)
        pa = dm.forward(model["ego"], dm.inputs(A[0], A[1], 180, th)[None])[0]
        px = dm.forward(model["exo"], dm.inputs(A[0], A[1], 180, th)[None])[0]
        for ax, P, tints, col, title, p in ((axes[0], ego, EGO_T, EGO, "From the camera", pa),
                                            (axes[1], exo, EXO_T, EXO, "From B's point of view", px)):
            region_map(ax, xs, zs, P, tints)
            style_map(ax, rx, rz)
            draw_person(ax, (0, 0), th, INK, "B")
            draw_person(ax, A, 180, "#7a8394", "A", r=0.17)
            draw_camera(ax, 0, -rz - 0.32)
            ax.text(-rx + 0.32, rz + 0.22, title, fontsize=13, color=INK, va="center", clip_on=False)
            ax.add_patch(patches.Rectangle((-rx, rz + 0.12), 0.2, 0.2, color=col, clip_on=False))
            word = dm.WORDS[int(p.argmax())]
            ax.text(rx, -rz - 0.32, f"A is {PHRASE[word]} B", ha="right", va="center", fontsize=13,
                    fontweight="bold", color=INK, clip_on=False)
        fig.suptitle(f"Same scene, two answers  ·  B turns around ({th:.0f}°)", x=0.02, ha="left",
                     fontsize=12, color=INK2)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    # hold the first frame a little, then loop
    # one shared palette built from several frames; octree keeps the flat colours (white) exact
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * 4))
    for i, k in enumerate(range(0, len(frames), max(1, len(frames) // 4))[:4]):
        strip.paste(frames[k], (0, h * i))
    pal = strip.quantize(colors=96, method=Image.Quantize.FASTOCTREE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durations = [900 if th % 90 == 0 else 70 for th in thetas]
    q[0].save(ASSETS / "hero.gif", save_all=True, append_images=q[1:], duration=durations, loop=0,
              optimize=True, disposal=1)
    print("wrote hero.gif", round((ASSETS / "hero.gif").stat().st_size / 1e6, 2), "MB")


# ---------------------------------------------------------------- scenes
def load_scene(sid):
    d = DATA / "scenes" / str(sid)
    return json.load(open(d / "scene.json")), Image.open(d / "image.jpg").convert("RGB"), d


def draw_masks(ax, s, lw=2.2, fill=0.18):
    for k, (o, col) in enumerate(zip(s["objects"], ("#ffffff", "#ffffff"))):
        for poly in o["polygons"]:
            p = np.array(poly)
            ax.add_patch(patches.Polygon(p, closed=True, fc=(1, 1, 1, fill), ec=INK, lw=lw + 1.6, zorder=2))
            ax.add_patch(patches.Polygon(p, closed=True, fc="none", ec="white", lw=lw, zorder=3))
        cx, cy = o["center"]
        ax.text(cx, cy, "AB"[k], ha="center", va="center", fontsize=13, fontweight="bold", color="white",
                bbox=dict(boxstyle="circle,pad=0.25", fc=INK, ec="white", lw=1.5), zorder=4)




def box_to_aspect(ax, w, h, aspect=1.0):
    """Letterbox an image in an axes of fixed aspect, so captions line up across panels."""
    if w / h > aspect:
        H = w / aspect
        ax.set_xlim(0, w)
        ax.set_ylim(h + (H - h) / 2, -(H - h) / 2)
    else:
        W = h * aspect
        ax.set_xlim(-(W - w) / 2, w + (W - w) / 2)
        ax.set_ylim(h, 0)
    ax.set_box_aspect(1 / aspect)


def predicted_relation(s, view, order="01", model="dualhead_bert"):
    probs = {w: s["predictions"][f"{order}_{w}"][f"{model}_{view}"] for w in dm.WORDS}
    return max(probs, key=probs.get)


def fig_scenes(ids):
    fig, axes = plt.subplots(1, len(ids), figsize=(3.9 * len(ids), 4.5))
    for ax, sid in zip(axes, ids):
        s, im, _ = load_scene(sid)
        ax.imshow(im)
        draw_masks(ax, s)
        box_to_aspect(ax, im.width, im.height, 1.0)
        ax.set_axis_off()
        r = s["relations"]
        pe, px = predicted_relation(s, "ego"), predicted_relation(s, "exo")
        lines = [("the camera", r["ego_rel01"], pe, EGO), ("B", r["exo_rel01"], px, EXO)]
        for i, (who, truth, pred, col) in enumerate(lines):
            y = -0.05 - i * 0.085
            ax.add_patch(patches.Rectangle((0, y - 0.022), 0.02, 0.044, color=col, transform=ax.transAxes,
                                           clip_on=False))
            ax.text(0.04, y, f"for {who}: A is {PHRASE[truth]} B", transform=ax.transAxes, va="center",
                    fontsize=11, color=INK)
            ok = truth == pred
            ax.text(1.0, y, "✓" if ok else "✗", transform=ax.transAxes, va="center", ha="right", fontsize=12,
                    color=INK if ok else "#b3261e", fontweight="bold")
            if not ok:
                ax.text(0.04, -0.05 - 2 * 0.085, f"model: A is {PHRASE[pred]} B (for {who})", transform=ax.transAxes,
                        va="center", fontsize=10.5, color="#b3261e")
    fig.subplots_adjust(wspace=0.06)
    save(fig, "scenes.png", dpi=110)


def fig_depth(sid):
    s, im, d = load_scene(sid)
    panels = [("Photo (COCO) + the two people", None)]
    for tag, name in (("zoe", "ZoeDepth (metric, kept)"), ("marigold", "Marigold (relative, tried)")):
        if (d / f"depth_{tag}.png").exists():
            panels.append((name, tag))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
    for ax, (title, tag) in zip(axes, panels):
        if tag is None:
            ax.imshow(im)
            draw_masks(ax, s, fill=0.0)
        else:
            dep = np.asarray(Image.open(d / f"depth_{tag}.png")).astype(float) / 65535
            # near = bright, far = dark; ZoeDepth gives distances, Marigold gives depth too (larger = farther)
            ax.imshow(1 - dep, cmap="gray", vmin=0, vmax=1, extent=[0, im.width, im.height, 0])
            for k, o in enumerate(s["objects"]):
                for poly in o["polygons"]:
                    ax.add_patch(patches.Polygon(np.array(poly), closed=True, fc="none", ec="#ffd24d", lw=1.2))
                if tag == "zoe":
                    cx, cy = o["center"]
                    ax.text(cx, cy, f"{'AB'[k]}  {o['depth_median']:.1f} m", ha="center", va="center", fontsize=10,
                            color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
        ax.set_title(title, fontsize=11, loc="left", color=INK)
        ax.set_axis_off()
    save(fig, "depth.png", dpi=110)


# ---------------------------------------------------------------- results
NAMES = {
    "exo := ego (ignore the viewpoint)": "Copy the camera's answer",
    "geometric rule": "Geometric rule (2 parameters)",
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
    "mlp": "MLP (scikit-learn)",
    "dualhead_bert": "DualHead BERT (internship)",
    "simple_concat": "SimpleConcat (internship)",
}


def fig_results():
    M = json.load(open(RES / "metrics.json"))["test"]
    keys = [k for k in NAMES if k in M]
    y = np.arange(len(keys))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    h = 0.36
    for off, key, col, lab in ((h / 2, "ego_rel_acc", EGO, "from the camera"),
                               (-h / 2, "exo_rel_acc", EXO, "from B's point of view")):
        v = np.array([M[k][key] for k in keys]) * 100
        ax.barh(y + off, v, height=h - 0.04, color=col, label=lab, zorder=2)
        for yi, vi in zip(y + off, v):
            ax.text(vi + 0.8, yi, f"{vi:.0f}", va="center", fontsize=9.5, color=INK2)
    ax.axvline(25, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(25.6, y[-1] - 0.62, "chance (25 %)", fontsize=9, color=INK2)
    ax.set_yticks(y, [NAMES[k] for k in keys])
    for t, k in zip(ax.get_yticklabels(), keys):
        if k in ("dualhead_bert", "simple_concat"):
            t.set_fontweight("bold")
    ax.set_xlim(0, 105)
    ax.set_xlabel("relation accuracy on the held-out test split (%)  ·  which of left / right / front / behind")
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10)
    save(fig, "results.png")


def fig_ablation():
    R = json.load(open(RES / "metrics.json"))
    base = R["test"]["gradient_boosting"]
    fams = [("orientation", "body orientation (2)"), ("position", "position in the image (8)"),
            ("depth", "depth (20)"), ("size", "size (9)")]
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    y = np.arange(len(fams))[::-1]
    h = 0.36
    for off, key, col, lab in ((h / 2, "ego_rel_acc", EGO, "from the camera"),
                               (-h / 2, "exo_rel_acc", EXO, "from B's point of view")):
        v = np.array([(R["ablation"][f"without_{f}"][key] - base[key]) * 100 for f, _ in fams])
        ax.barh(y + off, v, height=h - 0.04, color=col, label=lab, zorder=2)
        for yi, vi in zip(y + off, v):
            ax.text(vi - 0.6 if vi < 0 else vi + 0.4, yi, f"{vi:+.1f}", va="center",
                    ha="right" if vi < 0 else "left", fontsize=9.5, color=INK2)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y, [f"without {n}" for _, n in fams])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-36, 4)
    ax.set_xlabel("change in test accuracy when a family of features is removed (points)")
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    save(fig, "ablation.png")


def fig_confusion():
    """Relation confusions of the main network on test, ego and exo side by side."""
    import pandas as pd
    pred = pd.read_csv(DATA / "predictions_all.csv")
    sub = pred[(pred.split == "test") & pred.ego_rel.isin(dm.WORDS) & pred.exo_rel.isin(dm.WORDS)]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, view, col in ((axes[0], "ego", EGO), (axes[1], "exo", EXO)):
        g = sub.pivot_table(index=["image_id", "order"], columns="word", values=f"dualhead_bert_{view}")[dm.WORDS]
        truth = sub.drop_duplicates(["image_id", "order"]).set_index(["image_id", "order"]).loc[g.index, f"{view}_rel"]
        p = np.array(dm.WORDS)[g.values.argmax(1)]
        C = pd.crosstab(pd.Categorical(truth.values, dm.WORDS), pd.Categorical(p, dm.WORDS), normalize="index",
                        dropna=False).values * 100
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("m", ["#ffffff", col])
        ax.imshow(C, cmap=cmap, vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{C[i, j]:.0f}", ha="center", va="center", fontsize=11,
                        color="white" if C[i, j] > 60 else INK)
        ax.set_xticks(range(4), dm.WORDS)
        ax.set_yticks(range(4), dm.WORDS)
        ax.set_xlabel("predicted")
        if view == "ego":
            ax.set_ylabel("annotated")
        ax.set_title({"ego": "From the camera", "exo": "From B's point of view"}[view], loc="left", fontsize=12)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(wspace=0.18)
    fig.suptitle("DualHead BERT on the test split, row-normalised (%)", x=0.02, ha="left", color=INK2, fontsize=11)
    save(fig, "confusion.png")


def fig_journey():
    steps = [
        ("May 2025", "Exo relation\n6 classes", "random forest 59 %\nResNet18 pixels alone 25 %", "pixels < geometry"),
        ("May 2025", "Depth maps\n4 803 images", "Marigold vs ZoeDepth\n→ ZoeDepth, metric", "depth = the 3rd axis"),
        ("June 2025", "DualHead\nVisualBERT", "ViT + ResNet ROI + BERT\n+ 17 features", "first dual-head design"),
        ("July 2025", "DualHead text\n+ 39 features", "80.3 % (val, 4 classes)", "best model"),
        ("July 2025", "Tri-modal DINOv2\non captions", "collapses to 40 %\n(always \"neither\")", "dropped"),
        ("Aug 2025", "A↔B swap\naugmentation", "×2 data, BERT ≈ embedding\n75.5 % vs 75.6 %", "BERT is not needed"),
    ]
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set_xlim(-0.6, len(steps) - 0.4)
    ax.set_ylim(-1.45, 1.05)
    ax.axis("off")
    ax.plot([-0.4, len(steps) - 0.6], [0.55, 0.55], color=GRID, lw=3, zorder=0)
    for i, (date, title, result, lesson) in enumerate(steps):
        good = i == 3
        ax.add_patch(patches.Circle((i, 0.55), 0.09, fc=ACCENT if good else "white", ec=ACCENT, lw=2, zorder=2))
        ax.text(i, 0.85, date, ha="center", fontsize=10, color=INK2)
        ax.text(i, 0.25, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK, linespacing=1.2)
        ax.text(i, -0.32, result, ha="center", va="top", fontsize=9.5, color=INK, linespacing=1.3)
        ax.text(i, -1.12, lesson, ha="center", va="top", fontsize=9.5, color=ACCENT if good else INK2,
                style="italic")
    save(fig, "journey.png", dpi=130)


if __name__ == "__main__":
    which = sys.argv[1:] or ["hero", "scenes", "depth", "results", "ablation", "confusion", "journey"]
    if "hero" in which:
        hero_gif()
    if "scenes" in which:
        fig_scenes([475658, 34810, 552052, 198169])
    if "depth" in which:
        fig_depth(552052)
    if "results" in which:
        fig_results()
    if "ablation" in which:
        fig_ablation()
    if "confusion" in which:
        fig_confusion()
    if "journey" in which:
        fig_journey()
