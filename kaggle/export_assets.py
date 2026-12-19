# %% [markdown]
# # left-of-whom · export des prédictions et des scènes
#
# Ce notebook tourne sur Kaggle, là où se trouvent les données du stage (images COCO de ESCRIME,
# masques, cartes de profondeur ZoeDepth et Marigold) et les poids des deux modèles entraînés en août 2025.
#
# Il produit `/kaggle/working/left_of_whom_assets.zip` :
# - `predictions_all.csv` : pour chaque image, chaque ordre (A→B, B→A) et chaque mot (left/right/front/behind),
#   les probabilités ego et exo des deux modèles ;
# - `pairs.csv` : les 39 features géométriques, le split et les relations de chaque image ;
# - `scenes/` : une trentaine de scènes d'exemple (image, contours des personnes, profondeur) pour la démo ;
# - `metrics.json`, `log.txt`.

# %%
import os, json, glob, random, time, zipfile, math, shutil, traceback
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

OUT = "/kaggle/working/out"
os.makedirs(f"{OUT}/scenes", exist_ok=True)
LOG = open(f"{OUT}/log.txt", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log("device", DEV, "torch", torch.__version__)

# --- Index de tous les fichiers d'entrée (les chemins Kaggle changent selon les versions) ---
t0 = time.time()
index, big_dirs = {}, []
for root, ds, fs in os.walk("/kaggle/input"):
    if len(fs) > 200:
        big_dirs.append((root, len(fs), sorted(fs)[0]))
    for f in fs:
        index.setdefault(f, []).append(os.path.join(root, f))
log("indexed", sum(len(v) for v in index.values()), "files in", round(time.time() - t0, 1), "s")
for d in big_dirs:
    log("BIGDIR", d)
for name in ["extracted_features.csv", "UTF-8split_combined_updatedbis.json", "egoexo_annotations.json",
             "ESCRIME_human_captions.json", "escrime_dataset.csv"]:
    log("FILE", name, index.get(name))
WEIGHTS = [p for k, v in index.items() if k.endswith((".pt", ".pth")) for p in v]
log("WEIGHTS", WEIGHTS)
misc = [p for v in index.values() for p in v
        if ("orient" in p.lower() or "marigold" in p.lower()) and not p.lower().endswith((".npy", ".png", ".jpg"))]
log("MISC orient/marigold", misc[:30])


def find_dir(pred):
    for root, n, f0 in big_dirs:
        if pred(root.lower(), f0.lower()):
            return root
    return None


IMG_DIR = find_dir(lambda r, f: f.endswith(".jpg") and "image" in r)
MASK_DIR = find_dir(lambda r, f: "mask" in r)
ZOE_DIR = find_dir(lambda r, f: f.endswith(".npy") and "zoe" in r) or \
    find_dir(lambda r, f: f.endswith(".npy") and "marigold" not in r)
MARI_DIR = find_dir(lambda r, f: "marigold" in r and f.endswith((".npy", ".png")))
log("IMG_DIR", IMG_DIR, "| MASK_DIR", MASK_DIR, "| ZOE_DIR", ZOE_DIR, "| MARI_DIR", MARI_DIR)

# %%
# --- Données : features géométriques (ZoeDepth) + splits + annotations ---
def pick_csv():
    best = None
    for p in index.get("extracted_features.csv", []):
        cols = pd.read_csv(p, nrows=2).columns
        log("csv candidate", p, len(cols))
        if "depth_ratio_AB" in cols and (best is None or "zd" in p):
            best = p
    return best


CSV_PATH = pick_csv()
ANNOT_PATH = index["UTF-8split_combined_updatedbis.json"][0]
FULL_ANN_PATH = (index.get("egoexo_annotations.json") or [None])[0]
CAP_PATH = (index.get("ESCRIME_human_captions.json") or [None])[0]
log("CSV_PATH", CSV_PATH)

df = pd.read_csv(CSV_PATH)
df["image_id"] = df["image_id"].astype(float).astype(int)
ann = json.load(open(ANNOT_PATH))
full_ann = json.load(open(FULL_ANN_PATH)) if FULL_ANN_PATH else {}
caps = json.load(open(CAP_PATH, encoding="utf-8")) if CAP_PATH else {}
log("features", df.shape, "| split sizes", {k: len(v) for k, v in ann.items()})
k0 = next(iter(ann["train"]))
log("split example", k0, json.dumps(ann["train"][k0])[:700])
if full_ann:
    k1 = next(iter(full_ann))
    log("full ann example", k1, json.dumps(full_ann[k1])[:700])

# %%
# --- Code repris tel quel du notebook « best-model-of-transformer-2-classif-bert » (août 2025) ---
POV_CLASSES = ["both", "egocentric", "exocentric", "neither"]
VALID_DIRECTIONS = ["left", "right", "front", "behind"]
POV_FEATURE_COLUMNS = [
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


def swap_features(row):
    new_row = row.copy()
    for fa in [c for c in row.index if c.endswith("_A")]:
        fb = fa.replace("_A", "_B")
        if fb in row.index:
            new_row[fa] = row[fb]
            new_row[fb] = row[fa]
    for col in ["depth_diff_AB", "normalized_x_diff", "normalized_y_diff", "normalized_z_diff"]:
        if col in new_row:
            new_row[col] = -row[col]
    for col in ["depth_ratio_AB", "area_ratio", "depth_std_ratio", "depth_range_ratio"]:
        if col in new_row and row[col] != 0:
            new_row[col] = 1.0 / row[col]
    if "angle_2d" in new_row:
        new_row["angle_2d"] = (row["angle_2d"] + 180.0) % 360.0
    for ax in ["x", "y"]:
        a, b = f"bbox_center_A_{ax}", f"bbox_center_B_{ax}"
        if a in new_row and b in new_row:
            new_row[a], new_row[b] = row[b], row[a]
    return new_row


def create_dataset(base_df, annotations):
    rows = []

    def sample(image_id, text, ego_rel, exo_rel, pov_label, split, data_row):
        return {"image_id": image_id, "text": text, "ego_rel01": ego_rel, "exo_rel01": exo_rel,
                "pov_label": pov_label, "split": split,
                **{c: data_row[c] for c in POV_FEATURE_COLUMNS if c in data_row}}

    for _, row in base_df.iterrows():
        img_id, split = str(row["image_id"]), row["split"]
        a = annotations[split].get(img_id, {})
        e01, x01 = a.get("ego", {}).get("rel01"), a.get("exo", {}).get("rel01")
        e10, x10 = a.get("ego", {}).get("rel10"), a.get("exo", {}).get("rel10")
        if not all([e01, x01, e10, x10]):
            continue
        for data, er, xr in [(row, e01, x01), (swap_features(row), e10, x10)]:
            if er == xr:
                rows.append(sample(img_id, er, er, xr, "both", split, data))
                others = [d for d in VALID_DIRECTIONS if d != er]
                rows.append(sample(img_id, random.choice(others), er, xr, "neither", split, data))
            else:
                rows.append(sample(img_id, er, er, xr, "egocentric", split, data))
                rows.append(sample(img_id, xr, er, xr, "exocentric", split, data))
                others = [d for d in VALID_DIRECTIONS if d not in [er, xr]]
                if others:
                    rows.append(sample(img_id, random.choice(others), er, xr, "neither", split, data))
    return pd.DataFrame(rows)


def get_split(i):
    i = str(i)
    for s in ["train", "val", "test"]:
        if i in ann.get(s, {}):
            return s
    return None


df["split"] = df["image_id"].map(get_split)
log("split counts", df["split"].value_counts(dropna=False).to_dict())

random.seed(42)
orig = create_dataset(df[df["split"].isin(["train", "val"])], ann)
orig_train = orig[orig["split"] == "train"].reset_index(drop=True)
orig_val = orig[orig["split"] == "val"].reset_index(drop=True)
pov_columns = [c for c in POV_FEATURE_COLUMNS if c in orig_train.columns]
scaler = StandardScaler().fit(orig_train[pov_columns].fillna(0).values)
log("original protocol: train", len(orig_train), "val", len(orig_val), "| features", len(pov_columns))

# %%
from transformers import AutoTokenizer, BertModel


class DualHeadTextPOVBERTModel(nn.Module):
    def __init__(self, text_feature_dim=768, pov_feature_dim=39):
        super().__init__()
        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        self.combined_projection = nn.Sequential(nn.Linear(text_feature_dim * 2, text_feature_dim), nn.Dropout(0.3))
        self.multimodal_layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=text_feature_dim, nhead=8, dim_feedforward=2048, dropout=0.2,
                                       batch_first=True), num_layers=2)
        self.ego_head = nn.Linear(text_feature_dim, 1)
        self.exo_head = nn.Linear(text_feature_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features, **kw):
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        comb = torch.cat([out.pooler_output, self.pov_projection(pov_features)], dim=1)
        comb = self.combined_projection(comb).unsqueeze(1)
        seq = torch.cat([comb, out.last_hidden_state], dim=1)
        mask = torch.cat([torch.ones(input_ids.size(0), 1, device=input_ids.device), attention_mask], dim=1)
        fused = self.multimodal_layers(seq, src_key_padding_mask=(mask == 0))[:, 0, :]
        return torch.sigmoid(self.ego_head(fused).squeeze(-1)), torch.sigmoid(self.exo_head(fused).squeeze(-1))


class SimpleConcatPosIDModel(nn.Module):
    def __init__(self, vocab_size=30522, text_feature_dim=768, pov_feature_dim=39, nhead=8, max_len=128):
        super().__init__()
        self.text_embedding = nn.Embedding(vocab_size, text_feature_dim, padding_idx=0)
        self.positional_encoding = nn.Embedding(max_len, text_feature_dim)
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        self.token_type_embeddings = nn.Embedding(2, text_feature_dim)
        layer = nn.TransformerEncoderLayer(d_model=text_feature_dim, nhead=nhead, dim_feedforward=text_feature_dim * 4,
                                           dropout=0.1, activation="gelu", batch_first=True)
        self.fusion_transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.ego_head = nn.Linear(text_feature_dim, 1)
        self.exo_head = nn.Linear(text_feature_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features, **kw):
        b, n = input_ids.shape
        pos = torch.arange(0, n, device=input_ids.device).unsqueeze(0)
        t = self.text_embedding(input_ids) + self.positional_encoding(pos) + \
            self.token_type_embeddings(torch.zeros_like(input_ids))
        p = self.pov_projection(pov_features).unsqueeze(1) + \
            self.token_type_embeddings(torch.ones(b, 1, dtype=torch.long, device=input_ids.device))
        seq = torch.cat([t, p], dim=1)
        mask = torch.cat([attention_mask, torch.ones(b, 1, device=input_ids.device)], dim=1)
        fused = self.fusion_transformer(seq, src_key_padding_mask=(mask == 0))[:, 0, :]
        return torch.sigmoid(self.ego_head(fused).squeeze(-1)), torch.sigmoid(self.exo_head(fused).squeeze(-1))


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
_tok_cache = {}


def tok(text):
    if text not in _tok_cache:
        e = tokenizer(text, padding="max_length", truncation=True, max_length=32, return_tensors="pt")
        _tok_cache[text] = (e["input_ids"][0], e["attention_mask"][0])
    return _tok_cache[text]


def load_models():
    models = {}
    for p in WEIGHTS:
        name = p.replace("/kaggle/input/", "").split("/")[0] + "/" + os.path.basename(p)
        for arch_name, ctor in [("dualhead_bert", DualHeadTextPOVBERTModel),
                                ("simple_concat", lambda: SimpleConcatPosIDModel(vocab_size=tokenizer.vocab_size))]:
            try:
                m = ctor()
                sd = torch.load(p, map_location="cpu")
                if isinstance(sd, dict) and "state_dict" in sd:
                    sd = sd["state_dict"]
                res = m.load_state_dict(sd, strict=False)
                bad = [k for k in res.missing_keys if "position_ids" not in k]
                if bad or res.unexpected_keys:
                    raise RuntimeError(f"missing={bad[:5]} unexpected={res.unexpected_keys[:5]}")
                models[f"{arch_name}::{name}"] = m.to(DEV).eval()
                log("LOADED", arch_name, "<-", p)
                break
            except Exception as e:
                log("no match", arch_name, "<-", p, "|", str(e)[:200])
    return models


MODELS = load_models()


@torch.no_grad()
def predict(model, X, texts, bs=1024):
    ids = torch.stack([tok(t)[0] for t in texts])
    am = torch.stack([tok(t)[1] for t in texts])
    Xt = torch.tensor(X, dtype=torch.float32)
    ego, exo = [], []
    for i in range(0, len(texts), bs):
        e, x = model(ids[i:i + bs].to(DEV), am[i:i + bs].to(DEV), Xt[i:i + bs].to(DEV))
        ego.append(e.float().cpu().numpy())
        exo.append(x.float().cpu().numpy())
    return np.concatenate(ego), np.concatenate(exo)


def to4(e, x):
    e, x = np.asarray(e) > 0.5, np.asarray(x) > 0.5
    return np.where(e & x, "both", np.where(e, "egocentric", np.where(x, "exocentric", "neither")))


metrics = {}

# %%
# --- 1) Vérification : protocole d'origine (val, négatif « neither » tiré au hasard) ---
for mname, m in MODELS.items():
    try:
        X = scaler.transform(orig_val[pov_columns].fillna(0).values)
        e, x = predict(m, X, orig_val["text"].tolist())
        acc = float((to4(e, x) == orig_val["pov_label"].values).mean())
        metrics[f"orig_val_acc::{mname}"] = acc
        log("ORIGINAL PROTOCOL val acc", mname, round(acc * 100, 2))
    except Exception:
        log("orig protocol failed", mname, traceback.format_exc()[-800:])

# %%
# --- 2) Protocole complet : chaque image × chaque ordre × les 4 mots, sur train/val/test ---
WORDS = VALID_DIRECTIONS
rows, feats = [], []
for _, r in df[df["split"].notna()].iterrows():
    a = ann[r["split"]].get(str(r["image_id"]), {})
    rel = {o: (a.get("ego", {}).get(f"rel{o}"), a.get("exo", {}).get(f"rel{o}")) for o in ["01", "10"]}
    for order, data in [("01", r), ("10", swap_features(r))]:
        er, xr = rel[order]
        f = data[pov_columns].astype(float).fillna(0).values
        for w in WORDS:
            rows.append({"image_id": int(r["image_id"]), "split": r["split"], "order": order, "word": w,
                         "ego_rel": er, "exo_rel": xr, "ego_true": int(w == er), "exo_true": int(w == xr)})
            feats.append(f)
full = pd.DataFrame(rows)
Xfull = scaler.transform(np.array(feats))
for mname, m in MODELS.items():
    short = mname.split("::")[0]
    if f"{short}_ego" in full.columns:
        short = mname.replace("::", "_").replace("/", "_").replace(".pt", "")
    e, x = predict(m, Xfull, full["word"].tolist())
    full[f"{short}_ego"], full[f"{short}_exo"] = e, x
full.to_csv(f"{OUT}/predictions_all.csv", index=False)
log("predictions_all", full.shape, list(full.columns))

valid = full["ego_rel"].isin(WORDS) & full["exo_rel"].isin(WORDS)
lab = np.where(full.ego_true & full.exo_true, "both",
               np.where(full.ego_true, "egocentric", np.where(full.exo_true, "exocentric", "neither")))
for col in [c for c in full.columns if c.endswith("_ego")]:
    base = col[:-4]
    pred = to4(full[f"{base}_ego"], full[f"{base}_exo"])
    for s in ["train", "val", "test"]:
        mk = valid & (full["split"] == s)
        metrics[f"full::{base}::{s}"] = {
            "n": int(mk.sum()),
            "acc4": float((pred[mk] == lab[mk]).mean()),
            "ego_acc": float(((full.loc[mk, f"{base}_ego"] > .5) == full.loc[mk, "ego_true"].astype(bool)).mean()),
            "exo_acc": float(((full.loc[mk, f"{base}_exo"] > .5) == full.loc[mk, "exo_true"].astype(bool)).mean()),
        }
        log("FULL", base, s, metrics[f"full::{base}::{s}"])

# %%
# --- 3) Table des paires (features + relations + objets) ---
def objects_of(img_id):
    s = get_split(img_id)
    for src in [full_ann.get(str(img_id)), ann.get(s, {}).get(str(img_id)) if s else None,
                caps.get(str(img_id))]:
        if src and len(src.get("objects", [])) >= 2:
            return src["objects"]
    return None


pair_rows = []
for _, r in df.iterrows():
    img_id = int(r["image_id"])
    s = r["split"]
    a = ann.get(s, {}).get(str(img_id), {}) if isinstance(s, str) else {}
    objs = objects_of(img_id) or [{}, {}]
    cap = caps.get(str(img_id), {}).get("objects", [{}, {}])
    d = {"image_id": img_id, "split": s,
         "ego_rel01": a.get("ego", {}).get("rel01"), "ego_rel10": a.get("ego", {}).get("rel10"),
         "exo_rel01": a.get("exo", {}).get("rel01"), "exo_rel10": a.get("exo", {}).get("rel10"),
         "mask_A": objs[0].get("mask_id"), "mask_B": objs[1].get("mask_id"),
         "caption_A": (objs[0].get("caption") or (cap[0].get("caption") if len(cap) > 0 else None)),
         "caption_B": (objs[1].get("caption") or (cap[1].get("caption") if len(cap) > 1 else None)),
         "in_escrime_captions": str(img_id) in caps}
    if IMG_DIR:
        try:
            with Image.open(f"{IMG_DIR}/{img_id}.jpg") as im:
                d["width"], d["height"] = im.size
        except Exception:
            pass
    d.update({c: r[c] for c in pov_columns})
    pair_rows.append(d)
pairs = pd.DataFrame(pair_rows)
pairs.to_csv(f"{OUT}/pairs.csv", index=False)
log("pairs", pairs.shape, pairs["split"].value_counts(dropna=False).to_dict())

# %%
# --- 4) Scènes d'exemple pour la démo (test d'abord, jamais vues à l'entraînement) ---
def mask_bin(img_id, mask_id):
    p = f"{MASK_DIR}/{img_id}_{mask_id}.png"
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    return (m == m.max()).astype(np.uint8)


def polygons(mb, scale, max_polys=4):
    cs, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted(cs, key=cv2.contourArea, reverse=True)[:max_polys]
    out = []
    for c in cs:
        if cv2.contourArea(c) < 30:
            continue
        c = cv2.approxPolyDP(c, 1.2, True)[:, 0, :] * scale
        out.append([[round(float(x), 1), round(float(y), 1)] for x, y in c])
    return out


def J(v):
    """Rend un objet sérialisable en JSON strict (pas de NaN, pas de types numpy)."""
    if isinstance(v, dict):
        return {str(k): J(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [J(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def load_depth(dirpath, img_id):
    if not dirpath:
        return None
    for ext in [".npy", ".png"]:
        p = f"{dirpath}/{img_id}{ext}"
        if os.path.exists(p):
            d = np.load(p) if ext == ".npy" else cv2.imread(p, cv2.IMREAD_UNCHANGED)
            d = np.squeeze(d).astype(np.float32)
            return d if d.ndim == 2 else d[..., 0]
    return None


main_model = next((c[:-4] for c in full.columns if c.startswith("dualhead_bert") and c.endswith("_ego")), None)
log("main model column", main_model)
scored = full[valid].copy()
if main_model:
    scored["ok"] = to4(scored[f"{main_model}_ego"], scored[f"{main_model}_exo"]) == \
        np.where(scored.ego_true & scored.exo_true, "both", np.where(scored.ego_true, "egocentric",
                 np.where(scored.exo_true, "exocentric", "neither")))
else:
    scored["ok"] = True
per_img = scored.groupby(["image_id", "split"]).agg(n=("ok", "size"), ok=("ok", "sum")).reset_index()
per_img = per_img[per_img["n"] == 8].merge(pairs, on=["image_id", "split"])
per_img["area_min"] = np.minimum(per_img["bbox_area_A"], per_img["bbox_area_B"]) / \
    (per_img["width"] * per_img["height"])
per_img["differ"] = per_img["ego_rel01"] != per_img["exo_rel01"]
cand = per_img[(per_img["area_min"] > 0.012) & per_img["mask_A"].notna()]
rng = np.random.RandomState(7)
pick = []
for s in ["test", "val"]:
    c = cand[cand["split"] == s]
    pick += list(c[(c.ok == 8) & c.differ].sample(frac=1, random_state=rng).image_id[:18])
    pick += list(c[(c.ok == 8) & ~c.differ].sample(frac=1, random_state=rng).image_id[:5])
    pick += list(c[c.ok <= 5].sample(frac=1, random_state=rng).image_id[:5])
    if len(pick) >= 26:
        break
pick = list(dict.fromkeys(pick))[:30]
log("scenes picked", len(pick), pick)

scene_index = []
for img_id in pick:
    try:
        r = pairs[pairs.image_id == img_id].iloc[0]
        im = Image.open(f"{IMG_DIR}/{img_id}.jpg").convert("RGB")
        W, H = im.size
        sc = min(1.0, 800 / max(W, H))
        im_s = im.resize((round(W * sc), round(H * sc)), Image.LANCZOS)
        d = f"{OUT}/scenes/{img_id}"
        os.makedirs(d, exist_ok=True)
        im_s.save(f"{d}/image.jpg", quality=88)
        scene = {"image_id": int(img_id), "split": r["split"], "size": list(im_s.size), "orig_size": [W, H],
                 "relations": {k: r[k] for k in ["ego_rel01", "ego_rel10", "exo_rel01", "exo_rel10"]},
                 "captions": [r["caption_A"], r["caption_B"]], "objects": []}
        for who in ["A", "B"]:
            mb = mask_bin(img_id, r[f"mask_{who}"])
            scene["objects"].append({
                "polygons": polygons(mb, sc) if mb is not None else [],
                "center": [float(r[f"bbox_center_{who}_x"]) * sc, float(r[f"bbox_center_{who}_y"]) * sc],
                "bbox_wh": [float(r[f"bbox_width_{who}"]) * sc, float(r[f"bbox_height_{who}"]) * sc],
                "orientation": float(r[f"orientation_{who}"]),
                "depth_median": float(r[f"median_depth_{who}"]), "depth_avg": float(r[f"avg_depth_{who}"]),
            })
        scene["features"] = {c: float(r[c]) for c in pov_columns}
        preds = {}
        sub = full[full.image_id == img_id]
        for _, p in sub.iterrows():
            key = f"{p['order']}_{p['word']}"
            preds[key] = {c: round(float(p[c]), 4) for c in sub.columns if c.endswith(("_ego", "_exo"))}
        scene["predictions"] = preds
        for tag, dirpath in [("zoe", ZOE_DIR), ("marigold", MARI_DIR)]:
            dep = load_depth(dirpath, img_id)
            if dep is None:
                continue
            dep_s = cv2.resize(dep, (im_s.size[0] // 2, im_s.size[1] // 2), interpolation=cv2.INTER_AREA)
            lo, hi = float(np.percentile(dep_s, 1)), float(np.percentile(dep_s, 99))
            q = np.clip((dep_s - lo) / max(hi - lo, 1e-6), 0, 1)
            cv2.imwrite(f"{d}/depth_{tag}.png", (q * 65535).astype(np.uint16))
            scene[f"depth_{tag}"] = {"lo": lo, "hi": hi, "raw_shape": list(dep.shape)}
        json.dump(J(scene), open(f"{d}/scene.json", "w"), ensure_ascii=False)
        scene_index.append(int(img_id))
    except Exception:
        log("scene failed", img_id, traceback.format_exc()[-600:])
json.dump(scene_index, open(f"{OUT}/scenes/index.json", "w"))
log("scenes exported", len(scene_index))

# %%
# --- 5) Fichiers annexes (orientation Orient Anything, captions) + zip ---
for p in misc:
    if p.lower().endswith((".csv", ".json")) and os.path.getsize(p) < 20e6:
        shutil.copy(p, f"{OUT}/extra_{os.path.basename(p)}")
json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2)
LOG.close()
zpath = "/kaggle/working/left_of_whom_assets.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(OUT):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), OUT))
print("ZIP", zpath, round(os.path.getsize(zpath) / 1e6, 1), "MB")
