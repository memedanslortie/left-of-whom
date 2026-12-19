# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 252411118)
# Exporté tel quel, sans modification.

# %% [0] code
# === PATHS ===
CSV_PATH = "/kaggle/input/new-features-zd/extracted_features.csv"
ANNOT_PATH = "/kaggle/input/egoexo/ESCRIME_human_captions.json"
IMAGE_FOLDER = "/kaggle/input/egoexo/EgoExo/EgoExo/images"


# %% [1] code
import os
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import timm
import torchvision.transforms as T
from PIL import Image
from transformers import AutoTokenizer, AutoImageProcessor
from torchvision.transforms.functional import to_pil_image
import random
import warnings


# --- Environment and Warnings ---
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings('ignore', category=UserWarning, message='X does not have valid feature names')


# === CONSTANTS ===
RELATIONSHIP_MAP = {
    "front": "in front of",
    "behind": "behind",
    "left": "to the left of",
    "right": "to the right of"
}
POV_CLASSES = ["both","egocentric", "exocentric", "neither"]
VALID_DIRECTIONS = ["left", "right", "front", "behind"]

POV_FEATURE_COLUMNS = [
    "bbox_center_A_x", "bbox_center_A_y", "bbox_center_B_x", "bbox_center_B_y",
    "dist_2d_pixels", "angle_2d", "orientation_A", "orientation_B",
    "bbox_width_A", "bbox_height_A", "bbox_width_B", "bbox_height_B",
    "bbox_area_A", "bbox_area_B", "avg_depth_A", "median_depth_A", "min_depth_A", "max_depth_A", "std_depth_A", "depth_range_A", "depth_variance_A", "surface_area_A",
    "avg_depth_B", "median_depth_B", "min_depth_B", "max_depth_B", "std_depth_B", "depth_range_B", "depth_variance_B", "surface_area_B",
    "depth_diff_AB", "depth_ratio_AB", "dist_3d",
    "normalized_x_diff", "normalized_y_diff", "normalized_z_diff",
    "area_ratio", "depth_std_ratio", "depth_range_ratio"
]
BBOX_FEATURES = [
    'bbox_center_A_x', 'bbox_center_A_y', 'bbox_width_A', 'bbox_height_A',
    'bbox_center_B_x', 'bbox_center_B_y', 'bbox_width_B', 'bbox_height_B'
]

print("\n--- CONSTANTS DEFINED ---")
print(f"DEBUG: POV_CLASSES: {POV_CLASSES}")
print(f"DEBUG: VALID_DIRECTIONS: {VALID_DIRECTIONS}")

# --- Image Processor for DINOv2 ---
image_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
def load_pixel_values(image_id):
    """Loads and processes an image for DINOv2."""
    image_path = os.path.join(IMAGE_FOLDER, f"{image_id}.jpg")
    try:
        image = Image.open(image_path).convert("RGB")
        return image_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
    except FileNotFoundError:
        # This warning will now be more specific.
        print(f"DEBUG (load_pixel_values): DINO image not found for ID '{image_id}' at path '{image_path}'. Returning None.")
        return None


# === DATA LOADING & PREPARATION ===
print("\n--- DATA LOADING & PREPARATION ---")
print("Loading data...")
# Error handling for file paths
try:
    df = pd.read_csv(CSV_PATH)
    print(f"DEBUG: Successfully loaded CSV. Shape: {df.shape}")
    with open(ANNOT_PATH, "r") as f:
        annotations = json.load(f)
    print(f"DEBUG: Successfully loaded JSON. Number of annotations: {len(annotations)}")
except FileNotFoundError as e:
    print(f"Error: {e}. Please ensure your CSV_PATH and ANNOT_PATH are correct.")
    exit()

# --- Create a unified DataFrame from the new JSON structure ---
print("\nProcessing annotations from new JSON file...")
# Ensure image_id in df is string for comparison
df['image_id'] = df['image_id'].astype(str)
valid_image_ids = [img_id for img_id in df['image_id'].unique() if img_id in annotations]
print(f"DEBUG: Found {len(valid_image_ids)} matching image IDs between CSV and JSON annotations.")

if not valid_image_ids:
    print("CRITICAL_ERROR: No matching image IDs found between CSV and JSON. Cannot proceed. Exiting.")
    exit()

# --- Automatic Train/Validation Split ---
train_ids, val_ids = train_test_split(valid_image_ids, test_size=0.2, random_state=42)
print(f"Splitting data into {len(train_ids)} train and {len(val_ids)} validation samples.")
df_train_base = df[df['image_id'].isin(train_ids)]
df_val_base = df[df['image_id'].isin(val_ids)]
print(f"DEBUG: df_train_base shape: {df_train_base.shape}")
print(f"DEBUG: df_val_base shape: {df_val_base.shape}")


# === DATASET CREATION ===
def create_dataset(base_df, annotations):
    print("DEBUG (create_dataset): Starting dataset creation...")
    rows = []
    for i, row in base_df.iterrows():
        img_id = str(row["image_id"])
        ann = annotations.get(img_id, {})
        
        if not ann or "ego" not in ann or "exo" not in ann:
            # print(f"DEBUG (create_dataset): Skipping image {img_id} due to missing annotations.")
            continue
            
        ego_rel01 = ann["ego"].get("rel01")
        exo_rel01 = ann["exo"].get("rel01")

        if ego_rel01 not in VALID_DIRECTIONS or exo_rel01 not in VALID_DIRECTIONS:
            # print(f"DEBUG (create_dataset): Skipping image {img_id} due to invalid directions: ego='{ego_rel01}', exo='{exo_rel01}'.")
            continue

        caption_text = "No captions available."
        if 'objects' in ann and len(ann['objects']) >= 2:
            caption_A = ann['objects'][0].get('caption', 'N/A')
            caption_B = ann['objects'][1].get('caption', 'N/A')
            relationship_phrase = RELATIONSHIP_MAP.get(ego_rel01, ego_rel01)
            caption_text = f"{caption_A} {relationship_phrase} {caption_B}"
            
        def create_row_with_features(image_id, text_query, ego_rel, exo_rel, pov_label, combined_captions, csv_row):
            new_row = {
                "image_id": image_id, "text": text_query, "caption_text": combined_captions,
                "ego_rel01": ego_rel, "exo_rel01": exo_rel, "pov_label": pov_label,
            }
            # DEBUG: Check for NaN in features as they are added
            for col in POV_FEATURE_COLUMNS:
                if col in csv_row:
                    value = csv_row[col]
                    if pd.isna(value):
                        print(f"DEBUG (create_row): NaN found! Image ID: {image_id}, Feature: {col}")
                    new_row[col] = value
            for col in BBOX_FEATURES:
                if col in csv_row:
                    new_row[col] = csv_row[col]
            return new_row

        if ego_rel01 == exo_rel01:
            # print(f"DEBUG (create_dataset): Handling 'both' case for image {img_id}")
            rows.append(create_row_with_features(img_id, ego_rel01, ego_rel01, exo_rel01, "both", caption_text, row))
            other_directions = [d for d in VALID_DIRECTIONS if d != ego_rel01]
            num_samples = min(2, len(other_directions))
            for direction in random.sample(other_directions, num_samples):
                rows.append(create_row_with_features(img_id, direction, ego_rel01, exo_rel01, "neither", caption_text, row))
        else:
            # print(f"DEBUG (create_dataset): Handling 'ego/exo' case for image {img_id}")
            rows.append(create_row_with_features(img_id, ego_rel01, ego_rel01, exo_rel01, "egocentric", caption_text, row))
            rows.append(create_row_with_features(img_id, exo_rel01, ego_rel01, exo_rel01, "exocentric", caption_text, row))
            other_directions = [d for d in VALID_DIRECTIONS if d != ego_rel01 and d != exo_rel01]
            if other_directions:
                direction = random.choice(other_directions)
                rows.append(create_row_with_features(img_id, direction, ego_rel01, exo_rel01, "neither", caption_text, row))
    
    print(f"DEBUG (create_dataset): Finished. Generated {len(rows)} rows.")
    return pd.DataFrame(rows)

print("\nCreating final train and validation dataframes...")
train_df = create_dataset(df_train_base, annotations)
val_df = create_dataset(df_val_base, annotations)

# Check if DataFrames are still empty
if train_df.empty or val_df.empty:
    print("\nCRITICAL_ERROR: DataFrames are empty after processing. Please check:")
    print("1. If `VALID_DIRECTIONS` contains all relationship labels from your JSON file.")
    print("2. The structure of your annotations JSON file.")
    print("3. Whether there are any matching image IDs between your CSV and JSON.")
    exit()

print(f"Original train image count: {len(df_train_base)}")
print(f"Generated train dataset size: {len(train_df)}")
print(f"Original validation image count: {len(df_val_base)}")
print(f"Generated validation dataset size: {len(val_df)}")

# --- DEBUG: In-depth check for NaN values in features ---
print("\n--- DEBUG: CHECKING FOR NaN VALUES IN FEATURE COLUMNS ---")
pov_cols_in_df = [col for col in POV_FEATURE_COLUMNS if col in train_df.columns]
nan_counts = train_df[pov_cols_in_df].isnull().sum()
nan_cols = nan_counts[nan_counts > 0]
if not nan_cols.empty:
    print("WARNING: NaN values detected in the following feature columns of the training DataFrame:")
    print(nan_cols)
else:
    print("SUCCESS: No NaN values found in the POV feature columns of the training DataFrame.")
print("----------------------------------------------------------\n")


# === LABEL ENCODING, TOKENIZATION, and DATASET CLASS ===
print("--- LABEL ENCODING & TOKENIZATION ---")
# --- Label Encoding ---
label_encoder = LabelEncoder()
label_encoder.fit(POV_CLASSES)
train_df["pov_label"] = label_encoder.transform(train_df["pov_label"])
val_df["pov_label"] = label_encoder.transform(val_df["pov_label"])
print(f"DEBUG: LabelEncoder classes: {label_encoder.classes_}")
print(f"DEBUG: Sample encoded labels (first 5): {train_df['pov_label'].head().tolist()}")

# --- Text Tokenization ---
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
print("DEBUG: Tokenizer loaded: bert-base-uncased")

# --- Image Transformations ---
def get_image_transforms():
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def load_image(image_id):
    image_path = os.path.join(IMAGE_FOLDER, f"{image_id}.jpg")
    try:
        image = Image.open(image_path).convert("RGB")
        return get_image_transforms()(image)
    except FileNotFoundError:
        print(f"DEBUG (load_image): Image file not found at {image_path}. Returning None.")
        return None

class VisualBERDataset(Dataset):
    def __init__(self, df, tokenizer, image_folder, use_pov_features=True, use_roi=False, use_dino=False):
        print(f"\n--- DEBUG (Dataset __init__) ---")
        self.df = df
        self.tokenizer = tokenizer
        self.image_folder = image_folder
        self.use_pov_features = use_pov_features
        self.use_roi = use_roi
        self.use_dino = use_dino
        print(f"Flags: use_pov_features={self.use_pov_features}, use_roi={self.use_roi}, use_dino={self.use_dino}")
        
        if self.use_pov_features:
            self.pov_columns = [col for col in POV_FEATURE_COLUMNS if col in df.columns]
            print(f"Found {len(self.pov_columns)} POV feature columns to use.")
            if self.pov_columns:
                self.pov_scaler = StandardScaler()
                # IMPORTANT: Fill NaNs before fitting the scaler to avoid errors
                self.pov_scaler.fit(df[self.pov_columns].fillna(0))
                print("StandardScaler fitted for POV features.")
    
    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        # print(f"DEBUG (__getitem__): Getting item at index {index}") # This can be very verbose, enable if needed
        row = self.df.iloc[index]
        image_id = row["image_id"]
        
        tokenized = self.tokenizer(
            row["text"], padding="max_length", truncation=True, max_length=32, return_tensors="pt"
        )
        
        result = {
            "image": load_image(image_id),
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "pov_label": torch.tensor(row["pov_label"], dtype=torch.long),
            "text": row["text"],
            "caption_text": row["caption_text"],
            "image_id": image_id
        }
        
        if self.use_dino:
            result["pixel_values"] = load_pixel_values(row["image_id"])

        if self.use_pov_features and hasattr(self, 'pov_columns') and self.pov_columns:
            pov_values = row[self.pov_columns].to_numpy(dtype=np.float32, na_value=0.0)
            if np.isnan(pov_values).any():
                print(f"DEBUG (__getitem__): NaN detected in pov_values for image_id {image_id} BEFORE scaling.")
            pov_normalized = self.pov_scaler.transform(pov_values.reshape(1, -1))[0]
            if np.isnan(pov_normalized).any():
                print(f"DEBUG (__getitem__): NaN detected in pov_normalized for image_id {image_id} AFTER scaling.")
            result["pov_features"] = torch.tensor(pov_normalized, dtype=torch.float32)
    
        if self.use_roi:
            bboxes = []
            # Simplified check using a list of required columns for clarity
            cols_A = ['bbox_center_A_x', 'bbox_center_A_y', 'bbox_width_A', 'bbox_height_A']
            cols_B = ['bbox_center_B_x', 'bbox_center_B_y', 'bbox_width_B', 'bbox_height_B']
            
            if all(col in row and pd.notna(row[col]) for col in cols_A):
                cx, cy, w, h = row[cols_A[0]], row[cols_A[1]], row[cols_A[2]], row[cols_A[3]]
                bboxes.append(torch.tensor([cx-w/2, cy-h/2, cx+w/2, cy+h/2], dtype=torch.float32))
            
            if all(col in row and pd.notna(row[col]) for col in cols_B):
                cx, cy, w, h = row[cols_B[0]], row[cols_B[1]], row[cols_B[2]], row[cols_B[3]]
                bboxes.append(torch.tensor([cx-w/2, cy-h/2, cx+w/2, cy+h/2], dtype=torch.float32))
            result["bboxes"] = bboxes
            
        return result

    @staticmethod
    def collate_fn(batch):
        # print(f"DEBUG (collate_fn): Collating a batch of size {len(batch)}") # Verbose, enable if needed
        # Filter out samples where image loading failed
        batch = [item for item in batch if item["image"] is not None and (item.get("pixel_values") is not None if "pixel_values" in item else True)]
        if not batch:
            print("DEBUG (collate_fn): WARNING - Batch is empty after filtering failed image loads.")
            return None

        pad_token_id = tokenizer.pad_token_id
        images = torch.stack([item["image"] for item in batch])
        input_ids = torch.nn.utils.rnn.pad_sequence([item["input_ids"] for item in batch], batch_first=True, padding_value=pad_token_id)
        attention_mask = torch.nn.utils.rnn.pad_sequence([item["attention_mask"] for item in batch], batch_first=True, padding_value=0)
        pov_labels = torch.tensor([item["pov_label"] for item in batch], dtype=torch.long)
    
        result = {
            "images": images, "input_ids": input_ids, "attention_mask": attention_mask,
            "pov_labels": pov_labels, "texts": [item["text"] for item in batch],
            "caption_texts": [item["caption_text"] for item in batch],
            "image_ids": [item["image_id"] for item in batch]
        }
    
        if "pixel_values" in batch[0]: result["pixel_values"] = torch.stack([item["pixel_values"] for item in batch])
        if "pov_features" in batch[0]: result["pov_features"] = torch.stack([item["pov_features"] for item in batch])
        if "bboxes" in batch[0]: result["bboxes"] = [item["bboxes"] for item in batch]
    
        return result

# --- Create Datasets and DataLoaders ---
print("\n--- CREATING PYTORCH DATASETS & DATALOADERS ---")
train_dataset = VisualBERDataset(train_df, tokenizer, IMAGE_FOLDER, use_pov_features=True, use_roi=True, use_dino=True)
val_dataset = VisualBERDataset(val_df, tokenizer, IMAGE_FOLDER, use_pov_features=True, use_roi=True, use_dino=True)

# Set num_workers=0 for easier debugging to avoid multi-processing issues
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=VisualBERDataset.collate_fn, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=VisualBERDataset.collate_fn, num_workers=0)
print("\nDataLoaders created. Set num_workers=0 for debugging.")

print("\n=== DATASET INFORMATION ===")
print(f"Training dataset size: {len(train_dataset)}")
print(f"Validation dataset size: {len(val_dataset)}")

# --- Check a sample from the dataloader ---
print("\n=== BATCH INFORMATION (Checking first training batch) ===")
try:
    batch = next(iter(train_loader))
    if batch:
        print(f"Batch size: {len(batch['images'])}")
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"- {key} shape: {value.shape}")
                # Check for NaNs in tensors
                if torch.isnan(value).any():
                    print(f"  WARNING: NaN values found in '{key}' tensor!")
            elif isinstance(value, list):
                print(f"- {key}: list of length {len(value)}")
                if value and isinstance(value[0], torch.Tensor):
                     print(f"  (Example element shape: {value[0].shape})")
        
        print(f"\nSample directional text query: '{batch['texts'][0]}'")
        print(f"Sample combined caption: '{batch['caption_texts'][0]}'")
        print("\n=== DATASET AND DATALOADER CREATED SUCCESSFULLY ===")
    else:
        print("CRITICAL_ERROR: Dataloader returned an empty batch. This likely means all images in the first batch failed to load. Check IMAGE_FOLDER path and file integrity.")
except StopIteration:
    print("CRITICAL_ERROR: Dataloader is empty. This likely means no valid data was loaded into the train_dataset. Check the create_dataset function and file paths.")
except Exception as e:
    print(f"\nAn unexpected error occurred while creating or iterating the dataloader: {e}")
    print("Please check file paths, data integrity, and the traceback for more details.")


# %% [2] code
import torch
import torch.nn as nn
from transformers import AutoModel, get_linear_schedule_with_warmup
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


# ============================================================================
# 1. DÉFINITION DU NOUVEAU MODÈLE
# ============================================================================

class CustomTriModalTransformer(nn.Module):
    """
    Modèle tri-modal qui utilise une embedding simple pour le texte, DINOv2 pour l'image,
    et un transformeur pour fusionner les trois modalités.
    """
    def __init__(self, vocab_size=30522, text_feature_dim=768, pov_feature_dim=39, nhead=8, num_fusion_layers=2, max_len=32, dropout=0.2, freeze_backbones=True):
        super().__init__()
        
        # --- Encodeurs de Modalités Individuelles ---
        # 1. Texte (Embedding simple + Positional Encoding)
        self.text_embedding = nn.Embedding(vocab_size, text_feature_dim, padding_idx=0)
        self.positional_encoding = nn.Embedding(max_len, text_feature_dim)
        
        # 2. Features POV (Projection linéaire)
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        
        # 3. Image (DINOv2 pré-entraîné)
        self.image_encoder = AutoModel.from_pretrained('facebook/dinov2-base')

        # Geler les poids des modèles pré-entraînés pour économiser des ressources
        if freeze_backbones:
            for param in self.image_encoder.parameters():
                param.requires_grad = False
        
        # Embedding pour chaque type de modalité (0=texte, 1=features POV, 2=image)
        self.modality_embeddings = nn.Embedding(3, text_feature_dim)
        
        # --- Fusion Multimodale ---
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=text_feature_dim, nhead=nhead,
            dim_feedforward=text_feature_dim * 4, dropout=dropout,
            activation='gelu', batch_first=True
        )
        self.multimodal_transformer = nn.TransformerEncoder(
            encoder_layer=fusion_layer, num_layers=num_fusion_layers
        )

        # --- Têtes de classification ---
        self.ego_head = nn.Linear(text_feature_dim, 1)
        self.exo_head = nn.Linear(text_feature_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features, pixel_values, **kwargs):
        device = input_ids.device
        batch_size, seq_len_text = input_ids.shape
        
        # --- 1. Encodage de chaque modalité ---
        
        # Texte: embedding + positional encoding
        positions = torch.arange(0, seq_len_text, device=device).unsqueeze(0)
        text_embeds = self.text_embedding(input_ids) + self.positional_encoding(positions)
        
        # Features POV: projection en un seul "token"
        pov_embeds = self.pov_projection(pov_features).unsqueeze(1) # Shape: [B, 1, 768]
        
        # Image (DINOv2): on garde la séquence complète des patchs
        image_outputs = self.image_encoder(pixel_values=pixel_values).last_hidden_state
        # On ignore le token [CLS] de l'image (indice 0) pour ne garder que les patchs
        image_embeds = image_outputs[:, 1:, :] # Shape: [B, 256, 768]

        # --- 2. Ajout des Embeddings de Modalité pour les distinguer ---
        
        # Type 0 pour le texte
        text_embeds += self.modality_embeddings(torch.zeros_like(input_ids))
        
        # Type 1 pour les features POV
        pov_embeds += self.modality_embeddings(torch.ones(batch_size, 1, dtype=torch.long, device=device))
        
        # Type 2 pour la SÉQUENCE d'image DINO
        seq_len_image = image_embeds.size(1)
        image_embeds += self.modality_embeddings(torch.full((batch_size, seq_len_image), 2, dtype=torch.long, device=device))

        # --- 3. Concaténation et Fusion ---
        
        # On concatène les séquences: [Texte, POV, Image]
        combined_sequence = torch.cat([text_embeds, pov_embeds, image_embeds], dim=1)

        # On crée le masque d'attention pour la séquence complète
        pov_attention_mask = torch.ones(batch_size, 1, device=device)
        image_attention_mask = torch.ones(batch_size, seq_len_image, device=device)
        combined_attention_mask = torch.cat([attention_mask, pov_attention_mask, image_attention_mask], dim=1)
        
        # Le transformeur Pytorch a besoin d'un "padding mask" (True = masqué)
        src_key_padding_mask = (combined_attention_mask == 0)

        # Passage dans le transformeur de fusion
        fusion_output = self.multimodal_transformer(combined_sequence, src_key_padding_mask=src_key_padding_mask)
        
        # --- 4. Classification ---
        
        # On utilise la représentation du token [CLS] du texte (toujours à la position 0) après fusion
        final_features = fusion_output[:, 0, :]
        
        ego_logits = self.ego_head(final_features).squeeze(-1)
        exo_logits = self.exo_head(final_features).squeeze(-1)
        
        return torch.sigmoid(ego_logits), torch.sigmoid(exo_logits)

# ============================================================================
# 2. FONCTIONS UTILITAIRES (Loss, etc. - INCHANGÉES)
# ============================================================================

def focal_loss(pred, target, gamma=2.0, alpha=0.25):
    bce_loss = nn.functional.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.exp(-bce_loss)
    focal_weight = alpha * (1 - pt)**gamma
    return (focal_weight * bce_loss).mean()

def dual_head_loss_components(ego_pred, exo_pred, pov_labels):
    ego_target = ((pov_labels == 1) | (pov_labels == 0)).float()
    exo_target = ((pov_labels == 2) | (pov_labels == 0)).float()
    both_target = (pov_labels == 0).float()
    ego_loss = focal_loss(ego_pred, ego_target)
    exo_loss = focal_loss(exo_pred, exo_target)
    both_pred_stable = torch.max(ego_pred * exo_pred, torch.tensor(1e-8).to(ego_pred.device))
    both_loss = focal_loss(both_pred_stable, both_target, alpha=0.5)
    return ego_loss, exo_loss, 1.5 * both_loss

def dual_head_to_4class(ego_prob, exo_prob, threshold=0.5):
    # This helper function needs to be defined for the training loop to work.
    # It converts binary predictions back to the 4-class format for accuracy calculation.
    # For tensors, we use torch operations.
    if isinstance(ego_prob, torch.Tensor):
        ego_bin = (ego_prob > threshold).long()
        exo_bin = (exo_prob > threshold).long()
    # For lists/numpy arrays during evaluation
    else:
        ego_bin = (np.array(ego_prob) > threshold).astype(int)
        exo_bin = (np.array(exo_prob) > threshold).astype(int)

    lookup = {(1, 1): "both", (1, 0): "egocentric", (0, 1): "exocentric", (0, 0): "neither"}
    return [lookup.get((int(e), int(x)), "neither") for e, x in zip(ego_bin, exo_bin)]

def process_results(pov_labels, ego_preds, exo_preds, threshold=0.5):
    """Helper function for evaluation."""
    label_map = {0: "both", 1: "egocentric", 2: "exocentric", 3: "neither"}
    y_true_4class_idx = [label for label in pov_labels]
    
    y_true_ego = ((np.array(y_true_4class_idx) == 0) | (np.array(y_true_4class_idx) == 1)).astype(int)
    y_true_exo = ((np.array(y_true_4class_idx) == 0) | (np.array(y_true_4class_idx) == 2)).astype(int)

    y_pred_ego = (np.array(ego_preds) > threshold).astype(int)
    y_pred_exo = (np.array(exo_preds) > threshold).astype(int)

    # Convert numeric labels back to string labels for the report
    y_true_4class_str = [label_map[l] for l in y_true_4class_idx]
    y_pred_4class_str = dual_head_to_4class(y_pred_ego, y_pred_exo)

    return {
        'y_true_4class': y_true_4class_str, 'y_pred_4class': y_pred_4class_str,
        'y_true_ego': y_true_ego, 'y_pred_ego': y_pred_ego,
        'y_true_exo': y_true_exo, 'y_pred_exo': y_pred_exo,
    }

# ============================================================================
# 3. FONCTION D'ENTRAÎNEMENT (INCHANGÉE)
# ============================================================================
# La fonction `train_model` que vous avez fournie est générique et fonctionnera
# sans modification avec le nouveau modèle.

def train_model(model, model_name, train_loader, val_loader, optimizer, scheduler, num_epochs=20):
    """Entraîne un modèle, évalue sa performance à chaque époque, et sauvegarde le meilleur."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    best_val_acc = 0.0
    patience_counter = 0
    model_save_path = f'best_{model_name.replace(" ", "_").lower()}.pt'

    print(f"\n{'='*60}\n🚀 Démarrage de l'entraînement pour : {model_name}\n{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        train_correct, train_total, total_train_loss = 0, 0, 0

        for batch in train_loader:
            if batch is None: continue # Skip empty batches
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pov_features = batch['pov_features'].to(device)
            pov_labels = batch['pov_labels'].to(device)
            pixel_values = batch.get('pixel_values').to(device)

            optimizer.zero_grad()
            
            ego_pred, exo_pred = model(input_ids=input_ids, attention_mask=attention_mask, pov_features=pov_features, pixel_values=pixel_values)
            
            ego_loss, exo_loss, both_loss = dual_head_loss_components(ego_pred, exo_pred, pov_labels)
            loss = ego_loss + exo_loss + both_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
            pred_4class = dual_head_to_4class(ego_pred.detach(), exo_pred.detach())
            true_4class_labels = dual_head_to_4class(
                ((pov_labels == 0) | (pov_labels == 1)),
                ((pov_labels == 0) | (pov_labels == 2))
            )
            train_total += len(true_4class_labels)
            train_correct += sum(p == t for p, t in zip(pred_4class, true_4class_labels))

        avg_train_loss = total_train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                if batch is None: continue
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                pov_features = batch['pov_features'].to(device)
                pov_labels = batch['pov_labels'].to(device)
                pixel_values = batch.get('pixel_values').to(device)

                ego_pred, exo_pred = model(input_ids=input_ids, attention_mask=attention_mask, pov_features=pov_features, pixel_values=pixel_values)
                pred_4class = dual_head_to_4class(ego_pred, exo_pred)
                true_4class_labels = dual_head_to_4class(
                    ((pov_labels == 0) | (pov_labels == 1)),
                    ((pov_labels == 0) | (pov_labels == 2))
                )
                val_total += len(true_4class_labels)
                val_correct += sum(p == t for p, t in zip(pred_4class, true_4class_labels))
        
        val_acc = 100. * val_correct / val_total
        print(f'Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            print(f"  ✨ Nouvelle meilleure performance ! Sauvegarde du modèle à {model_save_path}")
            torch.save(model.state_dict(), model_save_path)
        else:
            patience_counter += 1
            if patience_counter >= 5:
                print("  ⌛ Arrêt anticipé (Early stopping) car la performance ne s'améliore plus.")
                break
    
    print(f"🏁 Entraînement terminé pour {model_name}. Meilleure précision de validation : {best_val_acc:.2f}%")

# ============================================================================
# 4. FONCTION D'ÉVALUATION (INCHANGÉE)
# ============================================================================
# La fonction `evaluate_and_report` que vous avez fournie est générique et fonctionnera
# sans modification avec le nouveau modèle.

def evaluate_and_report(model, model_name, val_loader):
    """Charge le meilleur modèle, évalue et affiche les matrices et rapports de performance."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = f'best_{model_name.replace(" ", "_").lower()}.pt'
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"\n{'='*60}\n📊 Évaluation du meilleur modèle : {model_name}\n{'='*60}")
    except FileNotFoundError:
        print(f"Erreur : Fichier de poids '{model_path}' non trouvé. L'évaluation est annulée.")
        return

    model.to(device)
    model.eval()

    all_pov_labels, all_ego_preds, all_exo_preds = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            if batch is None: continue
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pov_features = batch['pov_features'].to(device)
            pixel_values = batch.get('pixel_values').to(device)
            
            all_pov_labels.extend(batch['pov_labels'].tolist())
            ego_pred, exo_pred = model(input_ids=input_ids, attention_mask=attention_mask, pov_features=pov_features, pixel_values=pixel_values)
            all_ego_preds.extend(ego_pred.cpu().tolist())
            all_exo_preds.extend(exo_pred.cpu().tolist())

    results = process_results(all_pov_labels, all_ego_preds, all_exo_preds)

    fig, axes = plt.subplots(1, 3, figsize=(26, 7))
    fig.suptitle(f"Matrices de Confusion pour '{model_name}'", fontsize=28, fontweight='bold')
    
    class_names_4 = ["both", "egocentric", "exocentric", "neither"]
    class_names_binary = ["Non", "Oui"]
    
    cm_4class = confusion_matrix(results['y_true_4class'], results['y_pred_4class'], labels=class_names_4, normalize='true')
    sns.heatmap(cm_4class, annot=True, fmt='.2%', cmap='Blues', ax=axes[0], annot_kws={"size": 18}, xticklabels=class_names_4, yticklabels=class_names_4)
    axes[0].set_title('Combinée (4 Classes)', fontsize=22)
    axes[0].set_ylabel('Vraie Étiquette', fontsize=18)
    axes[0].set_xlabel('Prédiction', fontsize=18)

    cm_ego = confusion_matrix(results['y_true_ego'], results['y_pred_ego'], normalize='true')
    sns.heatmap(cm_ego, annot=True, fmt='.2%', cmap='Greens', ax=axes[1], annot_kws={"size": 18}, xticklabels=class_names_binary, yticklabels=class_names_binary)
    axes[1].set_title('Classification Ego', fontsize=22)
    axes[1].set_xlabel('Prédiction', fontsize=18)
    
    cm_exo = confusion_matrix(results['y_true_exo'], results['y_pred_exo'], normalize='true')
    sns.heatmap(cm_exo, annot=True, fmt='.2%', cmap='Reds', ax=axes[2], annot_kws={"size": 18}, xticklabels=class_names_binary, yticklabels=class_names_binary)
    axes[2].set_title('Classification Exo', fontsize=22)
    axes[2].set_xlabel('Prédiction', fontsize=18)
    
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()
    
    print("\n" + "-"*60)
    print("Rapport de Classification (Combinée - 4 Classes)")
    print(classification_report(results['y_true_4class'], results['y_pred_4class'], labels=class_names_4, digits=3))
    
    print("\n" + "-"*60)
    print("Rapport de Classification (Tâche Ego)")
    print(classification_report(results['y_true_ego'], results['y_pred_ego'], target_names=class_names_binary, digits=3))

    print("\n" + "-"*60)
    print("Rapport de Classification (Tâche Exo)")
    print(classification_report(results['y_true_exo'], results['y_pred_exo'], target_names=class_names_binary, digits=3))
    print("="*60)

# ============================================================================
# 5. SCRIPT PRINCIPAL D'EXÉCUTION
# ============================================================================

# Assurez-vous que train_loader et val_loader sont définis à partir de votre script de données
# (Ex: from your_data_script import train_loader, val_loader)

NUM_EPOCHS = 40
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Phase 1: Instanciation du NOUVEAU modèle ---
model_name = "Custom_TriModal_Transformer"
model = CustomTriModalTransformer(freeze_backbones=False) # Mettez True pour geler les poids DINO

# --- Phase 2: Configuration de l'optimiseur ---
# Différenciation des taux d'apprentissage
backbone_params = [p for n, p in model.named_parameters() if 'image_encoder' in n]
other_params = [p for n, p in model.named_parameters() if 'image_encoder' not in n]

optimizer = torch.optim.AdamW([
    {'params': backbone_params, 'lr': 1e-6}, # LR faible pour DINO
    {'params': other_params, 'lr': 1e-5}     # LR plus élevé pour le reste du modèle
], weight_decay=0.05)

num_training_steps = NUM_EPOCHS * len(train_loader)
num_warmup_steps = int(0.2 * num_training_steps)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=num_warmup_steps,
    num_training_steps=num_training_steps
)

# --- Phase 3: Entraînement ---
train_model(
    model=model, model_name=model_name, train_loader=train_loader,
    val_loader=val_loader, optimizer=optimizer,
    scheduler=scheduler, num_epochs=NUM_EPOCHS
)

# --- Phase 4: Évaluation ---
evaluate_and_report(
    model=model,
    model_name=model_name,
    val_loader=val_loader
)
