# Left of whom?

**Egocentric vs exocentric spatial relations between two people in a photo.**
Research internship, LIPADE (Université Paris Cité), 2025 — cleaned up and re-evaluated on held-out data.

<p align="center">
  <img src="assets/hero.gif" alt="Two top-down maps. Left: the camera's answer, fixed. Right: B's answer, which turns as B turns around." width="860">
</p>

<p align="center"><b><a href="https://memedanslortie.github.io/left-of-whom/">▶ Try the interactive demo</a></b>
 — real photos, depth maps, and a map where you can turn people around.</p>

---

## The question

*"The man to the left of the woman."* Left for whom? For the photographer, or for the woman?
If she faces the camera, the two answers are **opposite**.

Vision-language models usually assume the camera's point of view (**egocentric**). People often speak
from the point of view of someone in the scene (**exocentric**). The ESCRIME dataset annotates both, for
two people A and B in a COCO photo: *is A left / right / in front of / behind B, for the camera, and for B?*

The two answers agree in only **23 %** of the cases. The goal: predict both from a single image.

<p align="center"><img src="assets/scenes.png" alt="Four test photos with the two people outlined and both answers" width="100%"></p>

The last photo is a miss: A is both to the left of B and closer to the camera, and the model picked the wrong axis.
That is the typical error (see [below](#where-it-fails)).

## How it works

```mermaid
flowchart LR
  P[Photo] --> M[Masks of A and B<br/>COCO]
  P --> D[Metric depth map<br/>ZoeDepth]
  O[Body orientation of A and B<br/>MEBOW annotations] --> F
  M --> F[39 geometric features<br/>position · size · depth · orientation]
  D --> F
  W["Direction word<br/>left · right · front · behind"] --> T[BERT<br/>or a plain embedding]
  F --> L[Linear 39 → 768]
  T --> X[2-layer Transformer]
  L --> X
  X --> E(["P(true for the camera)"])
  X --> B(["P(true for B)"])
```

1. **Where are they?** The two masks and a metric depth map ([ZoeDepth](https://github.com/isl-org/ZoeDepth))
   give each person a position in a pseudo-3D frame: *x* across the image, *z* away from the camera.
   I also computed [Marigold](https://marigoldmonodepth.github.io/) depth for the 4 803 images and kept ZoeDepth,
   which is metric.
2. **Which way do they face?** Body orientation from the MEBOW annotations (0° = back to the camera, 180° = facing it).
3. **Two heads, one per point of view.** The word and the 39 features are fused by a small Transformer;
   each head says whether the word is true from its point of view. Trained with a focal loss, and with
   **A↔B swap augmentation**: every annotated pair gives a second example, B relative to A, without touching
   the image ([`features.swap_pair`](src/leftofwhom/features.py)).

<p align="center"><img src="assets/depth.png" alt="A photo and its two depth maps; A is 2.9 m away, B 1.5 m" width="92%"></p>

## Results

Everything below is measured on the **test split (721 images) that was never used during the internship**,
with the question asked for every ordered pair: *which of the four words is true for the camera, and for B?*
Chance is 25 %. ([`scripts/evaluate.py`](scripts/evaluate.py), numbers in [`results/metrics.json`](results/metrics.json).)

<p align="center"><img src="assets/results.png" alt="Bar chart of relation accuracy for each approach, camera vs B" width="88%"></p>

| Approach | camera | B | both right |
|---|---:|---:|---:|
| Copy the camera's answer for B | 100 % | 20.5 % | 20.5 % |
| Geometric rule, no learning (2 parameters fitted on train) | 81.9 % | 65.9 % | 56.9 % |
| Logistic regression on the 39 features | 84.4 % | 45.8 % | 41.2 % |
| Gradient boosting on the 39 features | 86.8 % | 75.8 % | 66.8 % |
| MLP (scikit-learn) on the 39 features | **87.0 %** | **78.6 %** | **69.5 %** |
| **DualHead BERT** (internship model) | 85.9 % | 77.3 % | 67.2 % |
| **SimpleConcat** (internship model, no BERT) | 85.1 % | 77.7 % | 67.1 % |
| Demo network: 6 numbers in, 2 × 16 neurons | 81.4 % | 75.8 % | |

What this says:

- **The point of view matters.** Answering for B what the camera sees is right 20 % of the time, below chance.
- **Geometry does the work, not the language model.** The text input is one word out of four, so BERT has
  nothing to understand: SimpleConcat, with a plain embedding table instead of BERT (a third of the parameters),
  is as good, and so is a scikit-learn MLP on the same features. I had seen it during the internship
  (75.5 % vs 75.6 %); the held-out test confirms it.
- **A linear model cannot take someone else's point of view** (46 % for B). B's answer depends on the
  position *rotated by B's orientation*: a product of two inputs, which a linear model does not form.
- **The demo network learned the rotation by itself.** With only the offset between A and B and the two
  orientations, its regions turn with B (animation at the top). Nobody told it about rotations.

### Which features matter

Removing one family of features at a time (gradient boosting, test split):

<p align="center"><img src="assets/ablation.png" alt="Ablation: without orientation, B's accuracy drops by 29 points; the camera's does not move" width="88%"></p>

Orientation is useless for the camera and essential for B (−29 points). Position in the image carries the
camera's left/right. Depth helps a little, size not at all.

### Where it fails

<p align="center"><img src="assets/confusion.png" alt="Confusion matrices of the main network on the test split" width="80%"></p>

The model almost never confuses opposites (left/right, front/behind: ≤ 1 % for the camera). Its errors are about
**which axis dominates**: when A is both a bit to the side and a bit in front, it answers with the wrong axis.
These are borderline cases, where both axes are plausible.

One more weakness: each head scores the four words independently, and only 87 % (camera) and 79 % (B) of the
time does it say "true" for exactly one word. A softmax over the four words would enforce it.

## The journey

<p align="center"><img src="assets/journey.png" alt="Timeline of the internship experiments, May to August 2025" width="100%"></p>

What did not work is part of the result: raw pixels (ResNet features alone) stayed around 25 % on the 6-class
exocentric relation, against 59 % for a random forest on geometric features; and a tri-modal model with DINOv2 image features trained on the free-text captions collapsed to
always answering "neither".

> **About the numbers of the time.** The internship reported a 4-class accuracy (*both / egocentric / exocentric /
> neither*) on the validation set, with one wrong word drawn at random per pair: 80.3 % in July (without swap
> augmentation), 75.5 % in August (with it, larger validation set). Re-running the August weights gives 75.1 % /
> 75.3 % on that protocol (the random draw differs), and 80.8 % / 80.6 % on the test split when every word is asked.
> The relation accuracy used above is easier to read and does not depend on a random draw.

## Reproduce

The data is not redistributed here: ESCRIME annotations come from
[its repository](https://github.com/Logan-wilson/ESCRIME), images from [COCO](https://cocodataset.org), body
orientations from the MEBOW authors (on request), depth from ZoeDepth.

1. [`kaggle/export_assets.ipynb`](kaggle/export_assets.ipynb) runs on Kaggle next to the data and the trained
   weights. It writes `pairs.csv` (39 features + relations per image), `predictions_all.csv` (both networks,
   every image × order × word) and the example scenes. Unzip its output into `data/`.
2. Then, locally (no GPU needed):

```bash
pip install -r requirements.txt
python scripts/evaluate.py          # every approach on the test split  -> results/
python scripts/train_demo_model.py  # the small network of the demo     -> docs/model.json
python scripts/make_figures.py      # README figures                    -> assets/
python scripts/build_demo_data.py   # example scenes for the demo       -> docs/scenes/
```

The demo is static (`docs/`, plain HTML + JS, no build step); the small network runs in the browser.

## Repository

```
src/leftofwhom/
  features.py     the 39 geometric features and the A↔B swap
  protocol.py     samples, labels, the two evaluation protocols
  geometry.py     the no-learning baseline (camera frame vs B's frame)
  models.py       DualHead BERT and SimpleConcat, as trained in 2025, and the loss
scripts/          evaluation, demo network, figures, demo data
kaggle/           the notebook that exports predictions and scenes from Kaggle
notebooks/original/  the internship notebooks, exported as scripts (comments in French)
docs/             the interactive demo (GitHub Pages)
results/          metrics and confusion matrices
```

## Next steps

- Predict the body orientation (e.g. Orient Anything) instead of using annotations, for a fully automatic pipeline.
- Use the camera's intrinsics when known: the pseudo-3D frame stretches the lateral axis.
- One softmax per point of view over the four words, instead of four independent yes/no answers.

## Credits

- **ESCRIME** — Ego/exo Spatial Relations in Images, by Logan Servant: <https://github.com/Logan-wilson/ESCRIME>
- Images: [COCO](https://cocodataset.org) (each image belongs to its author, used under the COCO terms);
  referring expressions: RefCOCO+.
- Body orientation: MEBOW (Wu et al., CVPR 2020). Depth: ZoeDepth (Bhat et al., 2023), Marigold (Ke et al., CVPR 2024).

Code under the MIT licence. — Auguste Calmanovic-Plescoff
