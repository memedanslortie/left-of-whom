# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 243249394)
# Exporté tel quel, sans modification.

# %% [0] code
"""
# 1. Cloner le repo ZoeDepth (si pas encore fait)
!git clone https://github.com/isl-org/ZoeDepth.git
%cd ZoeDepth

# 2. Installer les dépendances nécessaires
!pip install timm==0.6.7 omegaconf
!pip install -r requirements.txt

# 3. Télécharger les poids ZoeD_M12_NK.pt (métrique, généraliste)
!mkdir -p pretrained
!wget https://github.com/isl-org/ZoeDepth/releases/download/v1.0/ZoeD_M12_NK.pt -P pretrained/
"""

# %% [1] code
!pip install -q diffusers transformers accelerate huggingface_hub --upgrade

import diffusers
import torch

pipe = diffusers.MarigoldDepthPipeline.from_pretrained(
    "prs-eth/marigold-depth-v1-1", variant="fp16", torch_dtype=torch.float16
).to("cuda")

pipe.set_progress_bar_config(disable=True)


# %% [2] code
import torch, os, numpy as np
from PIL import Image
from tqdm import tqdm
import zipfile

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Dossiers d’entrée et sortie
input_dir = "/kaggle/input/egoexo/EgoExo/EgoExo/images"
output_dir = "/kaggle/working/depth_maps_marigold"
os.makedirs(output_dir, exist_ok=True)

# Fonction de prédiction et sauvegarde
def predict_and_save(image_path, output_path_npy, output_path_png=None):
    img = Image.open(image_path).convert("RGB")

    with torch.no_grad():
        
        depth_out = pipe(img, num_inference_steps=4)        
        depth     = depth_out.prediction[0] 

        depth = depth.squeeze()

    np.save(out_npy, depth)

    if out_png:
        norm = (depth - depth.min()) / (depth.ptp() + 1e-8)
        Image.fromarray((norm * 255).astype(np.uint8)).save(out_png)

# Lister les images
image_files = sorted([f for f in os.listdir(input_dir) if f.endswith(".jpg")])
print(f"Nombre d'images à traiter : {len(image_files)}")

# Traitement
for fname in tqdm(image_files, desc="Génération des cartes de profondeur"):
    img_path = os.path.join(input_dir, fname)
    base = os.path.splitext(fname)[0]
    out_npy = os.path.join(output_dir, base + ".npy")
    out_png = os.path.join(output_dir, base + ".png")
    predict_and_save(img_path, out_npy, out_png)

print(f"Traitement terminé! {len(image_files)} cartes de profondeur générées.")

# Créer l'archive ZIP
zip_path = "/kaggle/working/depth_maps_marigold.zip"
print(f"Création de l'archive ZIP pour téléchargement : {zip_path}")

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, _, files in os.walk(output_dir):
        for file in files:
            file_path = os.path.join(root, file)
            arcname = os.path.relpath(file_path, os.path.dirname(output_dir))
            zipf.write(file_path, arcname)

print("ZIP créée")


