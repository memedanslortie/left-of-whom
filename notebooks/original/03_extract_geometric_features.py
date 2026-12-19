# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 243389961)
# Exporté tel quel, sans modification.

# %% [0] code
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
from torch.utils.data import TensorDataset, DataLoader



root_path = "/kaggle/input/egoexo/EgoExo/EgoExo" 
image_path = os.path.join(root_path, "images")
depth_path = os.path.join(root_path, "depthmaps")
mask_path = os.path.join(root_path, "masks")
annotations_path = os.path.join(root_path, "egoexo_annotations.json")

with open(annotations_path, "r") as f:
    annotations = json.load(f)



image_id = list(annotations.keys())[54] 
image_file = os.path.join(image_path, f"{image_id}.jpg")
depth_file = os.path.join(depth_path, f"{image_id}.png")

if os.path.exists(image_file):
    image = plt.imread(image_file)
else:
    print(f"Image non trouvée : {image_file}")

if os.path.exists(depth_file):
    depth = plt.imread(depth_file)
else:
    print(f"Carte de profondeur non trouvée : {depth_file}")

mask_files = []
for obj in annotations[image_id]["objects"]:
    mask_id = obj["mask_id"]
    mask_file = os.path.join(mask_path, f"{image_id}_{mask_id}.png")
    if os.path.exists(mask_file):
        mask_files.append(plt.imread(mask_file))
    else:
        print(f"Masque non trouvé : {mask_file}")

fig, axes = plt.subplots(1, len(mask_files) + 2, figsize=(15, 5))

axes[0].imshow(image)
axes[0].set_title("Image RGB")
axes[0].axis("off")

axes[1].imshow(depth, cmap="gray")
axes[1].set_title("Carte de profondeur")
axes[1].axis("off")

for i, mask in enumerate(mask_files):
    axes[i + 2].imshow(mask, cmap="gray")
    axes[i + 2].set_title(f"Masque {i+1}")
    axes[i + 2].axis("off")

plt.show()


import cv2
import numpy as np
import matplotlib.pyplot as plt

def get_bounding_box(mask_path):
    """Extrait la bbox en ne prenant que les pixels de valeur maximale."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Erreur : masque non trouvé {mask_path}")
        return None
    
    max_val = np.max(mask) 
    binary_mask = (mask == max_val).astype(np.uint8)  

    coords = np.column_stack(np.where(binary_mask > 0)) 
    if coords.size > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        return (x_min, y_min, x_max, y_max)  
    return None

def visualize_bbox(mask_path):
    """Affiche le masque avec la bounding box calculée."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    bbox = get_bounding_box(mask_path)
    
    plt.figure(figsize=(5, 5))
    plt.imshow(mask, cmap="magma")
    
    if bbox:
        x_min, y_min, x_max, y_max = bbox
        plt.gca().add_patch(plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                          edgecolor='cyan', facecolor='none', lw=2, label="BBox"))
    plt.title(f"Bbox sur {mask_path.split('/')[-1]}")
    plt.legend()
    plt.show()

# Test avec un masque
mask_test_path = "/kaggle/input/egoexo/EgoExo/EgoExo/masks/10005_205677.png" 
visualize_bbox(mask_test_path)

# %% [1] code
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import json
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

json_path = "/kaggle/input/egoexo/EgoExo/EgoExo/egoexo_annotations.json"
images_path = "/kaggle/input/egoexo/EgoExo/EgoExo/images"
depth_path = "/kaggle/input/newn-dm-absolute/depth_maps"
masks_path = "/kaggle/input/egoexo/EgoExo/EgoExo/masks"

image_id = "10265"

with open(json_path, "r") as f:
    annotations = json.load(f)

if image_id not in annotations:
    raise ValueError(f"{image_id} non présent dans les annotations.")

image_file = os.path.join(images_path, f"{image_id}.jpg")
image = cv2.imread(image_file)
if image is None:
    raise FileNotFoundError(f"Image non trouvée : {image_file}")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

depth_file = os.path.join(depth_path, f"{image_id}.npy")
if not os.path.exists(depth_file):
    raise FileNotFoundError(f"Depth map non trouvée : {depth_file}")
depth_map = np.load(depth_file).squeeze()

custom_colors = [(0, 0, 0.5), (0, 0.5, 1), (0.5, 0, 0.5), (1, 0, 0), (1, 1, 0)]
cmap = LinearSegmentedColormap.from_list("depth_colormap", custom_colors, N=100)

depth_viz = depth_map.copy()
valid = depth_viz[depth_viz > 0]
if len(valid) > 0:
    min_d, max_d = np.percentile(valid, [1, 99])
    depth_viz = np.clip(depth_viz, min_d, max_d)
    depth_viz = (depth_viz - min_d) / (max_d - min_d)

fig, axs = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle(f"Analyse de la depth map pour l'image {image_id}", fontsize=16)

axs[0, 0].imshow(image)
axs[0, 0].set_title("Image RGB")
axs[0, 0].axis("off")

im = axs[0, 1].imshow(depth_viz, cmap=cmap)
axs[0, 1].set_title("Carte de Profondeur")
axs[0, 1].axis("off")
fig.colorbar(im, ax=axs[0, 1], fraction=0.046, pad=0.04, label="Profondeur normalisée")

axs[1, 0].imshow(depth_viz, cmap=cmap)
axs[1, 0].set_title("Depth Map avec Masques")
axs[1, 0].axis("off")

depth_data = []
legend_handles = []
legend_labels = []

rgba_colors = [
    (1, 0, 0, 0.5), (0, 1, 0, 0.5), (0, 0, 1, 0.5), (1, 1, 0, 0.5),
    (1, 0, 1, 0.5), (0, 1, 1, 0.5), (1, 0.5, 0, 0.5), (0.5, 0, 1, 0.5)
]

for i, obj in enumerate(annotations[image_id]["objects"]):
    mask_id = obj["mask_id"]
    obj_id = obj.get("id", i)
    mask_file = os.path.join(masks_path, f"{image_id}_{mask_id}.png")
    if not os.path.exists(mask_file):
        continue

    mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
    if mask.shape != depth_map.shape:
        mask = cv2.resize(mask, (depth_map.shape[1], depth_map.shape[0]), interpolation=cv2.INTER_NEAREST)

    binary_mask = (mask == np.max(mask)).astype(np.uint8)
    masked_depth = np.where(binary_mask > 0, depth_map, np.nan)
    avg = np.nanmean(masked_depth)
    dmin = np.nanmin(masked_depth)
    dmax = np.nanmax(masked_depth)

    depth_data.append({
        "ID": obj_id,
        "Profondeur Moy (m)": avg,
        "Profondeur Min (m)": dmin,
        "Profondeur Max (m)": dmax,
        "Plage (m)": dmax - dmin
    })

    color_idx = i % len(rgba_colors)
    rgba = rgba_colors[color_idx]
    mask_overlay = np.zeros((*binary_mask.shape, 4))
    for c in range(3):
        mask_overlay[:, :, c] = rgba[c]
    mask_overlay[:, :, 3] = binary_mask * rgba[3]

    axs[1, 0].imshow(mask_overlay)

    yx = np.column_stack(np.where(binary_mask > 0))
    if yx.size > 0:
        cx, cy = yx.mean(axis=0)[1], yx.mean(axis=0)[0]
        axs[1, 0].text(cx, cy, f"ID:{obj_id}\n{avg:.2f}m",
                       color="white", ha="center", va="center",
                       fontsize=9, bbox=dict(facecolor='black', alpha=0.5, boxstyle='round'))

    legend_handles.append(plt.Rectangle((0, 0), 1, 1, color=rgba[:3], alpha=0.5))
    legend_labels.append(f"ID:{obj_id} - {avg:.2f}m")

axs[1, 0].legend(legend_handles, legend_labels, loc="upper right", bbox_to_anchor=(1.15, 1))

axs[1, 1].axis("off")
table_data = pd.DataFrame(depth_data)
table = axs[1, 1].table(
    cellText=table_data.values,
    colLabels=table_data.columns,
    cellLoc='center',
    loc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)
axs[1, 1].set_title("Profondeurs par objet")

plt.tight_layout()
plt.show()


# %% [2] code


# %% [3] code
depth = np.load("/kaggle/input/newn-dm-absolute/depth_maps/134396.npy")
print(np.min(depth), np.max(depth))


# %% [4] code
import os
import json
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt

json_path = "/kaggle/input/egoexo/EgoExo/EgoExo/egoexo_annotations.json"
images_path = "/kaggle/input/egoexo/EgoExo/EgoExo/images"
depth_path = "/kaggle/input/newn-dm-absolute/depth_maps"
masks_path = "/kaggle/input/egoexo/EgoExo/EgoExo/masks"

with open(json_path, "r") as f:
    annotations = json.load(f)

def get_bounding_box(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    max_val = np.max(mask)
    binary_mask = (mask == max_val).astype(np.uint8)
    coords = np.column_stack(np.where(binary_mask > 0))
    if coords.size > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        return (x_min, y_min, x_max, y_max)
    return None

def get_depth_features(depth_map, mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None or depth_map is None:
        return None
    if mask.shape != depth_map.shape:
        mask = cv2.resize(mask, (depth_map.shape[1], depth_map.shape[0]), interpolation=cv2.INTER_NEAREST)
    object_value = np.max(mask)
    mask = (mask == object_value).astype(np.uint8)
    masked_depth = np.where(mask > 0, depth_map, np.nan)
    valid_pixels = masked_depth[~np.isnan(masked_depth)]
    if valid_pixels.size == 0:
        return {
            "avg_depth": None,
            "median_depth": None,
            "min_depth": None,
            "max_depth": None,
            "std_depth": None,
            "depth_range": None,
            "depth_variance": None,
            "surface_area": 0,
        }
    features = {
        "avg_depth": np.nanmean(valid_pixels),
        "median_depth": np.nanmedian(valid_pixels),
        "min_depth": np.nanmin(valid_pixels),
        "max_depth": np.nanmax(valid_pixels),
        "std_depth": np.nanstd(valid_pixels),
        "depth_range": np.nanmax(valid_pixels) - np.nanmin(valid_pixels),
        "depth_variance": np.nanvar(valid_pixels),
        "surface_area": np.sum(mask),
    }
    return features

def extract_3d_metrics(depth_map, bbox_center_A, bbox_center_B, depth_A, depth_B):
    if depth_A is None or depth_B is None:
        return {
            "depth_diff_AB": None,
            "depth_ratio_AB": None,
            "dist_3d": None,
            "normalized_x_diff": None,
            "normalized_y_diff": None,
            "normalized_z_diff": None,
        }
    x_A, y_A = bbox_center_A
    x_B, y_B = bbox_center_B
    z_A = depth_A
    z_B = depth_B
    h, w = depth_map.shape
    x_A_norm = (x_A - w/2) / (w/2) * z_A
    y_A_norm = (y_A - h/2) / (h/2) * z_A
    x_B_norm = (x_B - w/2) / (w/2) * z_B
    y_B_norm = (y_B - h/2) / (h/2) * z_B
    metrics = {
        "depth_diff_AB": z_A - z_B,
        "depth_ratio_AB": z_A / z_B if z_B != 0 else None,
        "dist_3d": np.sqrt((x_A_norm - x_B_norm)**2 + (y_A_norm - y_B_norm)**2 + (z_A - z_B)**2),
        "normalized_x_diff": x_A_norm - x_B_norm,
        "normalized_y_diff": y_A_norm - y_B_norm,
        "normalized_z_diff": z_A - z_B,
    }
    return metrics

features_list = []

for image_id, info in annotations.items():
    try:
        depth_file = os.path.join(depth_path, f"{image_id}.npy")
        if not os.path.exists(depth_file):
            continue
        depth_map = np.load(depth_file).squeeze()
        objects = info.get("objects", [])
        if len(objects) < 2:
            continue
        objA, objB = objects[0], objects[1]
        maskA_path = os.path.join(masks_path, f"{image_id}_{objA['mask_id']}.png")
        maskB_path = os.path.join(masks_path, f"{image_id}_{objB['mask_id']}.png")
        bboxA = get_bounding_box(maskA_path)
        bboxB = get_bounding_box(maskB_path)
        if not bboxA or not bboxB:
            continue
        x_minA, y_minA, x_maxA, y_maxA = bboxA
        x_minB, y_minB, x_maxB, y_maxB = bboxB
        bbox_center_A = ((x_minA + x_maxA) / 2, (y_minA + y_maxA) / 2)
        bbox_center_B = ((x_minB + x_maxB) / 2, (y_minB + y_maxB) / 2)
        depth_features_A = get_depth_features(depth_map, maskA_path)
        depth_features_B = get_depth_features(depth_map, maskB_path)
        if not depth_features_A or not depth_features_B:
            continue
        metrics_3d = extract_3d_metrics(
            depth_map,
            bbox_center_A,
            bbox_center_B,
            depth_features_A["avg_depth"],
            depth_features_B["avg_depth"]
        )
        dist_2d_pixels = np.sqrt(
            (bbox_center_A[0] - bbox_center_B[0])**2 +
            (bbox_center_A[1] - bbox_center_B[1])**2
        )
        angle_2d = np.degrees(np.arctan2(
            bbox_center_B[1] - bbox_center_A[1],
            bbox_center_B[0] - bbox_center_A[0]
        ))
        features = {
            "image_id": image_id,
            "bbox_center_A_x": bbox_center_A[0],
            "bbox_center_A_y": bbox_center_A[1],
            "bbox_center_B_x": bbox_center_B[0],
            "bbox_center_B_y": bbox_center_B[1],
            "dist_2d_pixels": dist_2d_pixels,
            "angle_2d": angle_2d,
            "orientation_A": objA.get("orientation", 0),
            "orientation_B": objB.get("orientation", 0),
            "bbox_width_A": x_maxA - x_minA,
            "bbox_height_A": y_maxA - y_minA,
            "bbox_width_B": x_maxB - x_minB,
            "bbox_height_B": y_maxB - y_minB,
            "bbox_area_A": (x_maxA - x_minA) * (y_maxA - y_minA),
            "bbox_area_B": (x_maxB - x_minB) * (y_maxB - y_minB),
        }
        for key, value in depth_features_A.items():
            features[f"{key}_A"] = value
        for key, value in depth_features_B.items():
            features[f"{key}_B"] = value
        features.update(metrics_3d)
        features.update({
            "area_ratio": features["bbox_area_A"] / features["bbox_area_B"] if features["bbox_area_B"] != 0 else None,
            "depth_std_ratio": depth_features_A["std_depth"] / depth_features_B["std_depth"] if depth_features_B["std_depth"] != 0 else None,
            "depth_range_ratio": depth_features_A["depth_range"] / depth_features_B["depth_range"] if depth_features_B["depth_range"] != 0 else None,
        })
        features_list.append(features)
        print(f"{image_id} A:{depth_features_A['avg_depth']:.2f} B:{depth_features_B['avg_depth']:.2f} Diff:{metrics_3d['depth_diff_AB']:.2f}")
    except Exception as e:
        print(f"Erreur pour {image_id} : {e}")
        continue

df_features = pd.DataFrame(features_list)
df_features.to_csv("/kaggle/working/extracted_features_depth.csv", index=False)
print("Terminé :", df_features.shape)


