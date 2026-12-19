# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 256427046)
# Exporté tel quel, sans modification.

# %% [0] code
# === PATHS ===
CSV_PATH = "/kaggle/input/new-features-zd/extracted_features.csv"
ANNOT_PATH = "/kaggle/input/egoexo/UTF-8split_combined_updatedbis.json"
IMAGE_FOLDER = "/kaggle/input/egoexo/EgoExo/EgoExo/images"


# === ESCRIME DATA PATHS ===
ESCRIME_CSV_PATH = "/kaggle/input/new-features-zd/escrime_dataset.csv" 
ESCRIME_JSON_PATH = "/kaggle/input/egoexo/ESCRIME_human_captions.json" 

# %% [1] code
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
import timm
import torchvision.transforms as T
from PIL import Image
from transformers import AutoTokenizer
from torchvision.transforms.functional import to_pil_image
import random
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='X does not have valid feature names')
from transformers import AutoImageProcessor

image_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
from PIL import Image
import os


def get_image_size(image_id):
    """Gets the (width, height) of an image, using a cache to improve performance."""
    if image_id in image_size_cache:
        return image_size_cache[image_id]
    
    try:
        # Make sure IMAGE_FOLDER is defined with the path to your images
        image_path = os.path.join(IMAGE_FOLDER, f"{image_id}.jpg")
        with Image.open(image_path) as img:
            size = img.size
            image_size_cache[image_id] = size
            return size
    except FileNotFoundError:
        print(f"⚠️ Warning: Image file not found for ID {image_id}. It will be skipped.")
        return None
        
def load_pixel_values(image_id):
    image_path = os.path.join(IMAGE_FOLDER, f"{image_id}.jpg")
    image = Image.open(image_path).convert("RGB")
    return image_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
    
def encode_labels(df):
    df["pov_label"] = label_encoder.transform(df["pov_label"])
    return df
# === CONSTANTS ===

POV_CLASSES = ["both","egocentric", "exocentric", "neither"]
VALID_DIRECTIONS = ["left", "right", "front", "behind"]

POV_FEATURE_COLUMNS = [
    "bbox_center_A_x", "bbox_center_A_y", 
    "bbox_center_B_x", "bbox_center_B_y",
    "dist_2d_pixels", "angle_2d",
    "orientation_A", "orientation_B",
    "bbox_width_A", "bbox_height_A",
    "bbox_width_B", "bbox_height_B",
    "bbox_area_A", "bbox_area_B",
    "avg_depth_A", "median_depth_A", "min_depth_A", "max_depth_A", "std_depth_A", "depth_range_A", "depth_variance_A", "surface_area_A",
    "avg_depth_B", "median_depth_B", "min_depth_B", "max_depth_B", "std_depth_B", "depth_range_B", "depth_variance_B", "surface_area_B",
    "depth_diff_AB", "depth_ratio_AB",
    "dist_3d",
    "normalized_x_diff", "normalized_y_diff", "normalized_z_diff",
    "area_ratio", "depth_std_ratio", "depth_range_ratio"
]
BBOX_FEATURES = [
    'bbox_center_A_x', 'bbox_center_A_y', 'bbox_width_A', 'bbox_height_A',
    'bbox_center_B_x', 'bbox_center_B_y', 'bbox_width_B', 'bbox_height_B'
]
def swap_features(row):
    """Performs a complete swap of entities A and B."""
    new_row = row.copy()
    features_A = [col for col in row.index if col.endswith('_A')]
    for feature_a in features_A:
        feature_b = feature_a.replace('_A', '_B')
        if feature_b in row.index:
            new_row[feature_a] = row[feature_b]
            new_row[feature_b] = row[feature_a]
            
    diff_features = ['depth_diff_AB', 'normalized_x_diff', 'normalized_y_diff', 'normalized_z_diff']
    for col in diff_features:
        if col in new_row:
            new_row[col] = -row[col]
            
    ratio_features = ['depth_ratio_AB', 'area_ratio', 'depth_std_ratio', 'depth_range_ratio']
    for col in ratio_features:
        if col in new_row and row[col] != 0:
            new_row[col] = 1.0 / row[col]

    if 'angle_2d' in new_row:
        new_row['angle_2d'] = (row['angle_2d'] + 180.0) % 360.0
    if 'bbox_center_A_x' in new_row and 'bbox_center_B_x' in new_row:
        new_row['bbox_center_A_x'] = row['bbox_center_B_x']
        new_row['bbox_center_B_x'] = row['bbox_center_A_x']

    if 'bbox_center_A_y' in new_row and 'bbox_center_B_y' in new_row:
        new_row['bbox_center_A_y'] = row['bbox_center_B_y']
        new_row['bbox_center_B_y'] = row['bbox_center_A_y']
    
    return new_row

def flip_features_horizontally(row, image_width):
    """Performs a horizontal flip, respecting the different angle systems."""
    new_row = row.copy()
    
    # Flip x-coordinates
    if 'bbox_center_A_x' in new_row:
        new_row['bbox_center_A_x'] = image_width - row['bbox_center_A_x']
    if 'bbox_center_B_x' in new_row:
        new_row['bbox_center_B_x'] = image_width - row['bbox_center_B_x']


    if 'angle_2d' in new_row:
        new_row['angle_2d'] = (180.0 - row['angle_2d']) % 360.0
        
 
    if 'orientation_A' in new_row:
        new_row['orientation_A'] = (360.0 - row['orientation_A']) % 360.0
    if 'orientation_B' in new_row:
        new_row['orientation_B'] = (360.0 - row['orientation_B']) % 360.0
        
    # Negate the normalized x-difference
    if 'normalized_x_diff' in new_row:
        new_row['normalized_x_diff'] = -row['normalized_x_diff']

    return new_row
def flip_text_horizontally(text):
    """Change 'left' en 'right' et vice-versa."""
    if text == "left":
        return "right"
    if text == "right":
        return "left"
    return text


# ============================================================================
# FONCTION create_dataset MISE À JOUR AVEC AUGMENTATION
# ============================================================================
image_size_cache = {}
def create_dataset(df, annotations):
    rows = []

    def _generate_pov_samples(image_id, text, ego_rel, exo_rel, pov_label, split, data_row):
        return {
            "image_id": image_id,
            "text": text,
            "ego_rel01": ego_rel,
            "exo_rel01": exo_rel,
            "pov_label": pov_label,
            "split": split,  # This line adds the 'split' column
            **{col: data_row[col] for col in POV_FEATURE_COLUMNS if col in data_row}
        }

    for _, row in df.iterrows():
        img_id = str(row["image_id"])
        
        split = row["split"] 
        
        # Correctly lookup annotations using the split
        ann = annotations[split].get(img_id, {})
        
        ego_rel01 = ann.get("ego", {}).get("rel01")
        exo_rel01 = ann.get("exo", {}).get("rel01")
        ego_rel10 = ann.get("ego", {}).get("rel10")
        exo_rel10 = ann.get("exo", {}).get("rel10")

        if not all([ego_rel01, exo_rel01, ego_rel10, exo_rel10]):
            continue
            
        # This can be simplified to avoid repeating logic
        configs = [
            # Original
            {'data': row, 'ego': ego_rel01, 'exo': exo_rel01},
            # Swapped
            {'data': swap_features(row), 'ego': ego_rel10, 'exo': exo_rel10}
        ]

        for config in configs:
            current_data, ego_rel, exo_rel = config['data'], config['ego'], config['exo']
            
            if ego_rel == exo_rel:
                # Both
                rows.append(_generate_pov_samples(img_id, ego_rel, ego_rel, exo_rel, "both", split, current_data))
                # Neither
                other_dirs = [d for d in VALID_DIRECTIONS if d != ego_rel]
                if other_dirs:
                    rows.append(_generate_pov_samples(img_id, random.choice(other_dirs), ego_rel, exo_rel, "neither", split, current_data))
            else:
                # Egocentric
                rows.append(_generate_pov_samples(img_id, ego_rel, ego_rel, exo_rel, "egocentric", split, current_data))
                # Exocentric
                rows.append(_generate_pov_samples(img_id, exo_rel, ego_rel, exo_rel, "exocentric", split, current_data))
                # Neither
                other_dirs = [d for d in VALID_DIRECTIONS if d not in [ego_rel, exo_rel]]
                if other_dirs:
                    rows.append(_generate_pov_samples(img_id, random.choice(other_dirs), ego_rel, exo_rel, "neither", split, current_data))

    return pd.DataFrame(rows)


# ============================================================================
# EXÉCUTION DU SCRIPT
# ============================================================================

# === DATA LOADING ===
print("Loading data...")
df = pd.read_csv(CSV_PATH)
with open(ANNOT_PATH, "r") as f:
    annotations = json.load(f)
if 'test' in annotations and annotations['test']:
    print(f"✅ Test set found in JSON file with {len(annotations['test'])} images.")
else:
    print("❌ Test set not found or is empty in the JSON file.")
    
def get_split(img_id):
    img_id = str(img_id)
    return "train" if img_id in annotations["train"] else "val" if img_id in annotations["val"] else None

df["split"] = df["image_id"].map(get_split)
df = df[df["split"].notna()]
print(f"Loaded {len(df)} images with valid splits")

# === DATASET CREATION WITH AUGMENTATION ===
print("Creating augmented dataset...")
dataset_df = create_dataset(df, annotations)
print(f"Original dataset size (before augmentation logic): {len(df)}")
print(f"CREATED AUGMENTED DATASET SIZE: {len(dataset_df)}")

# === TRAIN/VAL SPLIT ===
train_df = dataset_df[dataset_df["split"] == "train"].reset_index(drop=True)
val_df = dataset_df[dataset_df["split"] == "val"].reset_index(drop=True)
print(f"Train dataset size: {len(train_df)}")
print(f"Validation dataset size: {len(val_df)}")
        
# === LABEL ENCODING ===
label_encoder = LabelEncoder()
label_encoder.fit(POV_CLASSES)
train_df = encode_labels(train_df)
val_df = encode_labels(val_df)

# === TEXT TOKENIZATION ===
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
def tokenize_texts(df):
    return tokenizer(
        df["text"].tolist(),
        padding=True,
        truncation=True,
        max_length=32,
        return_tensors="pt"
    )
# === IMAGE TRANSFORMATIONS ===
def get_image_transforms():
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
def load_image(image_id):
    image_path = os.path.join(IMAGE_FOLDER, f"{image_id}.jpg")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image {image_path} not found")
    image = Image.open(image_path).convert("RGB")
    return get_image_transforms()(image)
class VisualBERDataset(Dataset):
    def __init__(self, df, tokenizer, image_folder, pov_scaler=None, use_pov_features=True, use_roi=False, use_dino=False):
        self.df = df
        self.tokenizer = tokenizer
        self.image_folder = image_folder
        self.image_transform = get_image_transforms()
        self.use_pov_features = use_pov_features
        self.use_roi = use_roi
        self.use_dino = use_dino
        
        if self.use_pov_features:
            # It now correctly receives the pre-fitted scaler.
            self.pov_scaler = pov_scaler 
            self.pov_columns = [col for col in POV_FEATURE_COLUMNS if col in df.columns]
            
            if self.pov_scaler is None:
                print("⚠️ Warning: use_pov_features is True but no scaler was provided.")
            else:
                print(f"✓ Using pre-fitted scaler for POV features.")
        
        # ROI configuration
        if self.use_roi:
            print("ROI features enabled")
            available_roi_cols = [col for col in BBOX_FEATURES if col in df.columns]
            print(f"Available ROI columns: {available_roi_cols}")
            if len(available_roi_cols) == len(BBOX_FEATURES):
                print("✓ All required BBOX features found!")
            else:
                missing_cols = [col for col in BBOX_FEATURES if col not in df.columns]
                print(f"⚠️ Missing BBOX columns: {missing_cols}")
            
    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        tokenized = self.tokenizer(
            row["text"],    
            padding="max_length",
            truncation=True,
            max_length=32,
            return_tensors="pt"
        )
        image_id = row["image_id"]
        image = load_image(image_id)
        pov_label = row["pov_label"]
            
        result = {
            "image": image,
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "pov_label": torch.tensor(pov_label, dtype=torch.long),
            "text": row["text"],
            "image_id": image_id,
            "ego_rel01": row["ego_rel01"],
            "exo_rel01": row["exo_rel01"]
        }

        if self.use_dino:
            result["pixel_values"] = load_pixel_values(row["image_id"])

        if self.use_pov_features and self.pov_scaler is not None:
            pov_values = []
            for col in self.pov_columns:
                if col in row and pd.notna(row[col]):
                    pov_values.append(float(row[col]))
                else:
                    pov_values.append(0.0) 
            
            pov_array = np.array(pov_values).reshape(1, -1)
            pov_normalized = self.pov_scaler.transform(pov_array)[0]
            result["pov_features"] = torch.tensor(pov_normalized, dtype=torch.float32)
    
        if self.use_roi:
            bboxes = []
            # Extraire les bounding boxes A et B depuis le CSV
            try:
                # Bbox A (personne A)
                if all(col in row and pd.notna(row[col]) for col in ['bbox_center_A_x', 'bbox_center_A_y', 'bbox_width_A', 'bbox_height_A']):
                    center_x_A = float(row['bbox_center_A_x'])
                    center_y_A = float(row['bbox_center_A_y'])
                    width_A = float(row['bbox_width_A'])
                    height_A = float(row['bbox_height_A'])
                    
                    # Convertir center+size en x1,y1,x2,y2
                    x1_A = center_x_A - width_A / 2
                    y1_A = center_y_A - height_A / 2
                    x2_A = center_x_A + width_A / 2
                    y2_A = center_y_A + height_A / 2
                    
                    bbox_A = torch.tensor([x1_A, y1_A, x2_A, y2_A], dtype=torch.float32)
                    bboxes.append(bbox_A)
                
                # Bbox B (personne B)
                if all(col in row and pd.notna(row[col]) for col in ['bbox_center_B_x', 'bbox_center_B_y', 'bbox_width_B', 'bbox_height_B']):
                    center_x_B = float(row['bbox_center_B_x'])
                    center_y_B = float(row['bbox_center_B_y'])
                    width_B = float(row['bbox_width_B'])
                    height_B = float(row['bbox_height_B'])
                    
                    # Convertir center+size en x1,y1,x2,y2
                    x1_B = center_x_B - width_B / 2
                    y1_B = center_y_B - height_B / 2
                    x2_B = center_x_B + width_B / 2
                    y2_B = center_y_B + height_B / 2
                    
                    bbox_B = torch.tensor([x1_B, y1_B, x2_B, y2_B], dtype=torch.float32)
                    bboxes.append(bbox_B)
                    
            except (ValueError, KeyError) as e:
                print(f"Warning: Could not extract bboxes for image {image_id}: {e}")
            
            result["bboxes"] = bboxes
            
        return result
      

   
    @staticmethod
    def collate_fn(batch):
        pad_token_id = batch[0]["input_ids"].new_full((1,), tokenizer.pad_token_id).item()
        images = torch.stack([item["image"] for item in batch])
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [item["input_ids"] for item in batch],
            batch_first=True,
            padding_value=pad_token_id
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [item["attention_mask"] for item in batch],
            batch_first=True,
            padding_value=0
        )
        pov_labels = torch.tensor([item["pov_label"] for item in batch], dtype=torch.long)
    
        result = {
            "images": images,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pov_labels": pov_labels,
            "texts": [item["text"] for item in batch],
            "image_ids": [item["image_id"] for item in batch],
            "ego_rel01s": [item["ego_rel01"] for item in batch],
            "exo_rel01s": [item["exo_rel01"] for item in batch]
        }
    
        if "pixel_values" in batch[0]:
            pixel_values = torch.stack([item["pixel_values"] for item in batch])
            result["pixel_values"] = pixel_values
    
        if "pov_features" in batch[0]:
            pov_features = torch.stack([item["pov_features"] for item in batch])
            result["pov_features"] = pov_features
    
        if "bboxes" in batch[0]:
            all_bboxes = [item["bboxes"] for item in batch]
            result["bboxes"] = all_bboxes
    
        return result
# === DATA LOADERS ===

# 1. Define the feature columns to be used
pov_columns = [col for col in POV_FEATURE_COLUMNS if col in train_df.columns]
print(f"Fitting scaler using POV features: {pov_columns}")

# 2. Create and FIT the scaler ONLY on the training data
pov_scaler = StandardScaler()
# Use .fillna(0) in case any features are missing for a given row
pov_scaler.fit(train_df[pov_columns].fillna(0))

# 3. Create the datasets and PASS the FITTED scaler to them
print("\nCreating train_dataset...")
train_dataset = VisualBERDataset(
    train_df, 
    tokenizer, 
    IMAGE_FOLDER, 
    pov_scaler=pov_scaler,  
    use_pov_features=True, 
    use_roi=True, 
    use_dino=True
)

print("\nCreating val_dataset...")
val_dataset = VisualBERDataset(
    val_df, 
    tokenizer, 
    IMAGE_FOLDER, 
    pov_scaler=pov_scaler,  
    use_pov_features=True, 
    use_roi=True, 
    use_dino=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    collate_fn=train_dataset.collate_fn,
    num_workers=4
)
val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    collate_fn=val_dataset.collate_fn,
    num_workers=4)
print("\n=== DATASET INFORMATION ===")
print(f"Training dataset size: {len(train_dataset)}")
print(f"Validation dataset size: {len(val_dataset)}")
print(f"Number of POV classes: {len(POV_CLASSES)}")

# Check a sample from the dataset
sample = train_dataset[0]
print("\n=== SAMPLE ITEM ===")
print(f"Image shape: {sample['image'].shape}")
print(f"Input IDs shape: {sample['input_ids'].shape}")
print(f"Attention mask shape: {sample['attention_mask'].shape}")
print(f"POV label: {sample['pov_label']} ({POV_CLASSES[sample['pov_label']]})")
print(f"Text: '{sample['text']}'")
print(f"Image ID: {sample['image_id']}")
print(f"Ego rel01: {sample['ego_rel01']}")
print(f"Exo rel01: {sample['exo_rel01']}")
# Check POV features
if "pov_features" in sample:
    print(f"POV features shape: {sample['pov_features'].shape}")
    print(f"POV features: {sample['pov_features']}")
else:
    print("No POV features in sample")


# Check a batch from the dataloader
print("\n=== BATCH INFORMATION ===")
batch = next(iter(train_loader))
print(f"Batch size: {len(batch['images'])}")
print(f"Images shape: {batch['images'].shape}")
print(f"Input IDs shape: {batch['input_ids'].shape}")
print(f"Attention mask shape: {batch['attention_mask'].shape}")
print(f"POV labels shape: {batch['pov_labels'].shape}")
print(f"First few texts: {batch['texts'][:3]}")
print(f"First few image IDs: {batch['image_ids'][:3]}")

print("\n=== CLASS DISTRIBUTION ===")
train_labels = [item['pov_label'].item() for item in [train_dataset[i] for i in range(min(100, len(train_dataset)))]]
label_counts = {POV_CLASSES[i]: train_labels.count(i) for i in range(len(POV_CLASSES))}
print(f"Sample distribution: {label_counts}")

print("\n=== DATASET CREATED SUCCESSFULLY ===")

        
        
        # === VISUALIZE SOME EXAMPLES ===
import matplotlib.pyplot as plt
def denormalize(tensor):
    """Denormalize image tensor to display"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean

def display_examples(dataset, num_examples=4, random_seed=42):
    """Display random examples from the dataset"""
    random.seed(random_seed)
    indices = random.sample(range(len(dataset)), num_examples)
    fig, axes = plt.subplots(num_examples, 1, figsize=(10, 5*num_examples))
    
    if num_examples == 1:
        axes = [axes]
    
    for i, idx in enumerate(indices):
        sample = dataset[idx]
        img = denormalize(sample['image'])
        img_pil = to_pil_image(img.clip(0, 1))
        
        ax = axes[i]
        ax.imshow(img_pil)
        ax.set_title(f"Image ID: {sample['image_id']}, Text: '{sample['text']}'")
        
        # Add label information
        label_name = POV_CLASSES[sample['pov_label']]
        ax.text(10, 30, f"POV Label: {label_name}", 
                bbox=dict(facecolor='white', alpha=0.7), fontsize=12)
        
        # Add relationship directions
        ax.text(10, 70, f"Ego direction: {sample['ego_rel01']}", 
                bbox=dict(facecolor='white', alpha=0.7), fontsize=12)
        ax.text(10, 110, f"Exo direction: {sample['exo_rel01']}", 
                bbox=dict(facecolor='white', alpha=0.7), fontsize=12)
        
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()

# Display train examples
print("\n=== TRAIN EXAMPLES ===")
display_examples(train_dataset)

# Display validation examples
print("\n=== VALIDATION EXAMPLES ===")
display_examples(val_dataset)

# Analyze label distribution

def plot_label_distribution(train_df, val_df):
    """Plot the distribution of labels in the train and validation sets"""
    # Decode the labels back to strings for plotting
    train_labels_decoded = label_encoder.inverse_transform(train_df['pov_label'])
    val_labels_decoded = label_encoder.inverse_transform(val_df['pov_label'])
    
    train_counts = pd.Series(train_labels_decoded).value_counts()
    val_counts = pd.Series(val_labels_decoded).value_counts()
    
    plt.figure(figsize=(12, 6))
    x = np.arange(len(POV_CLASSES))
    width = 0.35
    
    plt.bar(x - width/2, [train_counts.get(label, 0) for label in POV_CLASSES], 
            width, label='Train')
    plt.bar(x + width/2, [val_counts.get(label, 0) for label in POV_CLASSES], 
            width, label='Validation')
    
    plt.xlabel('POV Classes')
    plt.ylabel('Count')
    plt.title('Label Distribution in Train and Validation Sets')
    plt.xticks(x, POV_CLASSES)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # Add percentage annotations
    train_total = train_df.shape[0]
    val_total = val_df.shape[0]
    
    for i, label in enumerate(POV_CLASSES):
        train_count = train_counts.get(label, 0)
        val_count = val_counts.get(label, 0)
        if train_count > 0:
            plt.text(i - width/2, train_count + 50, f"{train_count/train_total:.1%}", 
                        ha='center', fontsize=9)
        if val_count > 0:
            plt.text(i + width/2, val_count + 50, f"{val_count/val_total:.1%}", 
                        ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.show()


print(train_df['pov_label'].value_counts(normalize=True))


# %% [2] code
# ============================================================================
# DEBUG : VÉRIFICATION DE LA FONCTION SWAP_FEATURES
# ============================================================================

# On choisit une ligne pour le test (par exemple, la 10ème)
sample_row_for_swap = df.iloc[2555]
image_id_to_check = sample_row_for_swap['image_id']

# On appelle la fonction de swap
swapped_row = swap_features(sample_row_for_swap)

# Liste des features à vérifier. Elle est identique car toutes sont concernées par le swap.
features_to_check_swap = [
    "bbox_center_A_x", "bbox_center_A_y", 
    "bbox_center_B_x", "bbox_center_B_y",
    "dist_2d_pixels", "angle_2d",
    "orientation_A", "orientation_B",
    "bbox_width_A", "bbox_height_A",
    "bbox_width_B", "bbox_height_B",
    "bbox_area_A", "bbox_area_B",
    "avg_depth_A", "median_depth_A", "min_depth_A", "max_depth_A", "std_depth_A", "depth_range_A", "depth_variance_A", "surface_area_A",
    "avg_depth_B", "median_depth_B", "min_depth_B", "max_depth_B", "std_depth_B", "depth_range_B", "depth_variance_B", "surface_area_B",
    "depth_diff_AB", "depth_ratio_AB",
    "dist_3d",
    "normalized_x_diff", "normalized_y_diff", "normalized_z_diff",
    "area_ratio", "depth_std_ratio", "depth_range_ratio"
]

print(f"\n--- Vérification du swap d'entités pour l'Image ID: {image_id_to_check} ---")
print(f"{'Feature':<22} | {'Valeur Originale (A/B)':<25} | {'Valeur Swappée (B/A)'}")
print("-" * 80)

# On compare chaque feature
for feature in features_to_check_swap:
    original_val = sample_row_for_swap.get(feature, 'N/A')
    swapped_val = swapped_row.get(feature, 'N/A')
    
    original_str = f"{original_val:.4f}" if isinstance(original_val, float) else str(original_val)
    swapped_str = f"{swapped_val:.4f}" if isinstance(swapped_val, float) else str(swapped_val)
    
    print(f"{feature:<22} | {original_str:<25} | {swapped_str}")

print("-" * 80)

# %% [3] code
import torch
import torch.nn as nn
from transformers import BertModel, get_linear_schedule_with_warmup, AutoTokenizer
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

# ============================================================================
# 1. DÉFINITIONS DES MODÈLES 
# ============================================================================

class DualHeadTextPOVBERTModel(nn.Module):
    def __init__(self, text_feature_dim=768, pov_feature_dim=39):
        super().__init__()
        self.text_encoder = BertModel.from_pretrained('bert-base-uncased')
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        combined_dim = text_feature_dim * 2
        self.combined_projection = nn.Sequential(nn.Linear(combined_dim, text_feature_dim), nn.Dropout(0.3))
        self.multimodal_layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=text_feature_dim, nhead=8, dim_feedforward=2048, dropout=0.2, batch_first=True),
            num_layers=2
        )
        self.ego_head = nn.Linear(text_feature_dim, 1)
        self.exo_head = nn.Linear(text_feature_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features, **kwargs):
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_outputs.last_hidden_state
        pooled_text = text_outputs.pooler_output
        pov_features_projected = self.pov_projection(pov_features)
        combined_features = torch.cat([pooled_text, pov_features_projected], dim=1)
        combined_projected = self.combined_projection(combined_features).unsqueeze(1)
        multimodal_features = torch.cat([combined_projected, text_features], dim=1)
        pov_attention = torch.ones(input_ids.size(0), 1, device=input_ids.device)
        extended_attention_mask = torch.cat([pov_attention, attention_mask], dim=1)
        padding_mask = (extended_attention_mask == 0)
        fused_features = self.multimodal_layers(multimodal_features, src_key_padding_mask=padding_mask)
        pooled_output = fused_features[:, 0, :]
        ego_logits, exo_logits = self.ego_head(pooled_output).squeeze(-1), self.exo_head(pooled_output).squeeze(-1)
        return torch.sigmoid(ego_logits), torch.sigmoid(exo_logits)

class SimpleConcatPosIDModel(nn.Module):
    def __init__(self, vocab_size=30522, text_feature_dim=768, pov_feature_dim=39, nhead=8, max_len=128):
        super().__init__()
        self.text_embedding = nn.Embedding(vocab_size, text_feature_dim, padding_idx=0)
        self.positional_encoding = nn.Embedding(max_len, text_feature_dim)
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        self.token_type_embeddings = nn.Embedding(2, text_feature_dim) # 0=texte, 1=pov
        encoder_layer = nn.TransformerEncoderLayer(d_model=text_feature_dim, nhead=nhead, dim_feedforward=text_feature_dim*4, dropout=0.1, activation='gelu', batch_first=True)
        self.fusion_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.ego_head = nn.Linear(text_feature_dim, 1)
        self.exo_head = nn.Linear(text_feature_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features, **kwargs):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0)
        text_embeds = self.text_embedding(input_ids) + self.positional_encoding(positions)
        text_embeds += self.token_type_embeddings(torch.zeros_like(input_ids))
        pov_projected = self.pov_projection(pov_features).unsqueeze(1) + self.token_type_embeddings(torch.ones(batch_size, 1, dtype=torch.long, device=device))
        combined_sequence = torch.cat([text_embeds, pov_projected], dim=1)
        pov_attention_mask = torch.ones(batch_size, 1, device=device)
        combined_attention_mask = torch.cat([attention_mask, pov_attention_mask], dim=1)
        src_key_padding_mask = (combined_attention_mask == 0)
        fusion_output = self.fusion_transformer(combined_sequence, src_key_padding_mask=src_key_padding_mask)
        final_features = fusion_output[:, 0, :]
        ego_logits, exo_logits = self.ego_head(final_features).squeeze(-1), self.exo_head(final_features).squeeze(-1)
        return torch.sigmoid(ego_logits), torch.sigmoid(exo_logits)

# ============================================================================
# 2. FONCTIONS UTILITAIRES 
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
    ego_loss = focal_loss(ego_pred, ego_target, gamma=2.0)
    exo_loss = focal_loss(exo_pred, exo_target, gamma=2.0)
    both_pred_stable = torch.max(ego_pred * exo_pred, torch.tensor(1e-8).to(ego_pred.device))
    both_loss = focal_loss(both_pred_stable, both_target, gamma=2.0, alpha=0.5)
    both_weight = 1.5
    return ego_loss, exo_loss, both_weight * both_loss

def dual_head_to_4class(ego_prob, exo_prob, threshold=0.5):
    ego_bin = (ego_prob > threshold).long()
    exo_bin = (exo_prob > threshold).long()
    lookup = {(1, 1): "both", (1, 0): "egocentric", (0, 1): "exocentric", (0, 0): "neither"}
    return [lookup.get((int(e), int(x)), "neither") for e, x in zip(ego_bin, exo_bin)]

# ============================================================================
# 3. FONCTION D'ENTRAÎNEMENT
# ============================================================================
def train_model(model, model_name, train_loader, val_loader, optimizer, scheduler, num_epochs=20):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    best_val_acc = 0
    patience_counter = 0
    model_save_path = f'best_{model_name.replace(" ", "_").lower()}.pt'

    print(f"\n{'='*60}\n Démarrage de l'entraînement pour : {model_name}\n{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        train_correct, train_total = 0, 0
        total_train_loss = 0

        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pov_features = batch['pov_features'].to(device)
            pov_labels = batch['pov_labels'].to(device)
            
            optimizer.zero_grad()
            
            # --- Standard forward pass (no autocast) ---
            ego_pred, exo_pred = model(input_ids=input_ids, attention_mask=attention_mask, pov_features=pov_features)
            ego_loss, exo_loss, both_loss = dual_head_loss_components(ego_pred, exo_pred, pov_labels)
            loss = ego_loss + exo_loss + both_loss
            
            # --- Standard backward pass (no scaler) ---
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            scheduler.step()
            
            total_train_loss += loss.item()
            pred_4class = dual_head_to_4class(ego_pred, exo_pred)
            true_4class = dual_head_to_4class(((pov_labels == 0) | (pov_labels == 1)), ((pov_labels == 0) | (pov_labels == 2)))
            train_total += len(true_4class)
            train_correct += sum(p == t for p, t in zip(pred_4class, true_4class))

        avg_train_loss = total_train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total

        # --- Validation (no autocast) ---
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                pov_features = batch['pov_features'].to(device)
                pov_labels = batch['pov_labels'].to(device)
                
                ego_pred, exo_pred = model(input_ids=input_ids, attention_mask=attention_mask, pov_features=pov_features)

                pred_4class = dual_head_to_4class(ego_pred, exo_pred)
                true_4class = dual_head_to_4class(((pov_labels == 0) | (pov_labels == 1)), ((pov_labels == 0) | (pov_labels == 2)))
                val_total += len(true_4class)
                val_correct += sum(p == t for p, t in zip(pred_4class, true_4class))
        
        val_acc = 100. * val_correct / val_total
        print(f'Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            print(f"  Nouvelle meilleure performance ! Sauvegarde du modèle à {model_save_path}")
            torch.save(model.state_dict(), model_save_path)
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print("  Early stopping")
                break
    
    print(f" Entraînement terminé pour {model_name}. Meilleure précision de validation : {best_val_acc:.2f}%")

# ============================================================================
# 4. SCRIPT PRINCIPAL D'EXÉCUTION 
# ============================================================================

if __name__ == '__main__':


    NUM_EPOCHS = 50
    
    models_to_train = {
        "DualHead_BERT_Model": DualHeadTextPOVBERTModel(),
        "Simple_Concat_Model": SimpleConcatPosIDModel(vocab_size=tokenizer.vocab_size) 
    }
    
    for name, model in models_to_train.items():
        if hasattr(model, 'text_encoder'): # This applies to DualHeadTextPOVBERTModel
            backbone_params = [p for n, p in model.named_parameters() if 'text_encoder' in n]
            head_params = [p for n, p in model.named_parameters() if 'text_encoder' not in n]
            optimizer = torch.optim.AdamW([
                {'params': backbone_params, 'lr': 3e-6},
                {'params': head_params, 'lr': 1e-4}
            ], weight_decay=0.01)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

        num_training_steps = NUM_EPOCHS * len(train_loader)
        num_warmup_steps = int(0.1 * num_training_steps)

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
        
        train_model(
            model=model,
            model_name=name,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            num_epochs=NUM_EPOCHS
        )

# %% [4] code
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
# ============================================================================
# 4. NOUVELLES FONCTIONS D'ÉVALUATION ET DE COMPARAISON
# ============================================================================

def get_predictions(model, loader, device):
    """Exécute un modèle sur un loader et retourne les prédictions et les vraies étiquettes."""
    model.to(device)
    model.eval()
    
    all_pov_labels = []
    all_ego_preds = []
    all_exo_preds = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pov_features = batch['pov_features'].to(device)
            
            all_pov_labels.extend(batch['pov_labels'].tolist())
            ego_pred, exo_pred = model(input_ids=input_ids, attention_mask=attention_mask, pov_features=pov_features)
            all_ego_preds.extend(ego_pred.cpu().tolist())
            all_exo_preds.extend(exo_pred.cpu().tolist())
            
    return all_pov_labels, all_ego_preds, all_exo_preds


def process_results(pov_labels, ego_preds, exo_preds):
    """Convertit les sorties brutes en étiquettes et prédictions prêtes pour scikit-learn."""
    pov_labels_tensor = torch.tensor(pov_labels)
    ego_preds_tensor = torch.tensor(ego_preds)
    exo_preds_tensor = torch.tensor(exo_preds)
    
    results = {}
    
    # 4 classes
    results['y_true_4class'] = dual_head_to_4class(((pov_labels_tensor == 0) | (pov_labels_tensor == 1)), ((pov_labels_tensor == 0) | (pov_labels_tensor == 2)))
    results['y_pred_4class'] = dual_head_to_4class(ego_preds_tensor, exo_preds_tensor)
    
    # Tâche Ego
    results['y_true_ego'] = ((pov_labels_tensor == 0) | (pov_labels_tensor == 1)).int()
    results['y_pred_ego'] = (ego_preds_tensor > 0.5).int()
    
    # Tâche Exo
    results['y_true_exo'] = ((pov_labels_tensor == 0) | (pov_labels_tensor == 2)).int()
    results['y_pred_exo'] = (exo_preds_tensor > 0.5).int()
    
    return results


def plot_comparison_matrices(results_dict):
    """Affiche une figure de comparaison des matrices de confusion pour plusieurs modèles."""
    num_models = len(results_dict)
    fig, axes = plt.subplots(num_models, 3, figsize=(28, 9 * num_models), squeeze=False)
    fig.suptitle("Comparaison des Performances des Modèles", fontsize=32, fontweight='bold')

    class_names_4 = ["both", "egocentric", "exocentric", "neither"]
    class_names_binary = ["False", "True"]
    
    model_names = list(results_dict.keys())
    
    for i, model_name in enumerate(model_names):
        res = results_dict[model_name]
        
        # Titre de la ligne pour le modèle
        axes[i, 1].set_title(f'\n--- {model_name} ---\n', fontsize=28, fontweight='bold')
        
        # Matrice combinée (4 classes)
        cm_4class = confusion_matrix(res['y_true_4class'], res['y_pred_4class'], labels=class_names_4, normalize='true')
        sns.heatmap(cm_4class, annot=True, fmt='.1%', cmap='Blues', ax=axes[i, 0], annot_kws={"size": 18})
        axes[i, 0].set_ylabel('Vraie Étiquette', fontsize=20)
        axes[i, 0].set_xlabel('Prédiction', fontsize=20)
        axes[i, 0].set_xticklabels(axes[i, 0].get_xticklabels(), size=14)
        axes[i, 0].set_yticklabels(axes[i, 0].get_yticklabels(), size=14)
        if i == 0: axes[i, 0].set_title('Combinée (4 Classes)', fontsize=24)

        # Matrice Ego
        cm_ego = confusion_matrix(res['y_true_ego'], res['y_pred_ego'], normalize='true')
        sns.heatmap(cm_ego, annot=True, fmt='.1%', cmap='Greens', ax=axes[i, 1], annot_kws={"size": 18})
        axes[i, 1].set_xlabel('Prédiction', fontsize=20)
        axes[i, 1].set_xticklabels(axes[i, 1].get_xticklabels(), size=14)
        axes[i, 1].set_yticklabels(axes[i, 1].get_yticklabels(), size=14)
        if i == 0: axes[i, 1].set_title('Classification Ego', fontsize=24)

        # Matrice Exo
        cm_exo = confusion_matrix(res['y_true_exo'], res['y_pred_exo'], normalize='true')
        sns.heatmap(cm_exo, annot=True, fmt='.1%', cmap='Reds', ax=axes[i, 2], annot_kws={"size": 18})
        axes[i, 2].set_xlabel('Prédiction', fontsize=20)
        axes[i, 2].set_xticklabels(axes[i, 2].get_xticklabels(), size=14)
        axes[i, 2].set_yticklabels(axes[i, 2].get_yticklabels(), size=14)
        if i == 0: axes[i, 2].set_title('Classification Exo', fontsize=24)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()


def print_comparison_reports(results_dict):
    """Affiche les rapports de classification pour plusieurs modèles."""
    class_names_4 = ["both", "egocentric", "exocentric", "neither"]
    class_names_binary = ["False", "True"]
    
    for model_name, res in results_dict.items():
        print(f"\n{'='*70}\n📊 Rapport de Classification pour : {model_name}\n{'='*70}")
        
        print("\n" + "-"*60)
        print("Rapport de Classification (Combinée - 4 Classes)")
        print(classification_report(res['y_true_4class'], res['y_pred_4class'], labels=class_names_4, digits=3))
        
        print("\n" + "-"*60)
        print("Rapport de Classification (Tâche Ego)")
        print(classification_report(res['y_true_ego'], res['y_pred_ego'], target_names=class_names_binary, digits=3))

        print("\n" + "-"*60)
        print("Rapport de Classification (Tâche Exo)")
        print(classification_report(res['y_true_exo'], res['y_pred_exo'], target_names=class_names_binary, digits=3))
        print("="*70)

# ============================================================================
# 5. SCRIPT PRINCIPAL D'EXÉCUTION (MIS À JOUR)
# ============================================================================

if __name__ == '__main__':

    # --- Phase 2: Évaluation et Comparaison ---
    evaluation_results = {}
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    
    
    for name, model_instance in models_to_train.items():
        model_path = f'best_{name.replace(" ", "_").lower()}.pt'
        try:
            # Charger les poids dans l'instance de modèle
            model_instance.load_state_dict(torch.load(model_path, map_location=DEVICE))
            
            # Obtenir les prédictions
            pov_labels, ego_preds, exo_preds = get_predictions(model_instance, val_loader, DEVICE)
            
            # Traiter les résultats pour l'évaluation
            evaluation_results[name] = process_results(pov_labels, ego_preds, exo_preds)
            
        except FileNotFoundError:
            print(f"Fichier {model_path} non trouvé. L'évaluation pour ce modèle est sautée.")

    # Si au moins un modèle a été évalué, afficher les comparaisons
    if evaluation_results:
        plot_comparison_matrices(evaluation_results)
        print_comparison_reports(evaluation_results)


# %% [5] code
def extract_pov_features(row):
    """Extract POV features from a row, handling missing values"""
    pov_features = []
    for col in POV_FEATURE_COLUMNS:
        if col in row and pd.notna(row[col]):
            pov_features.append(float(row[col]))
        else:
            pov_features.append(0.0)  # Default value for missing features
    return np.array(pov_features)

def create_escrime_dataset_corrected(escrime_df, escrime_annotations):
    """Create ESCRIME dataset from CSV and JSON annotations"""
    rows = []
    
    for _, row in escrime_df.iterrows():
        image_id = str(row["image_id"])
        
        # Get annotation for this image
        if image_id not in escrime_annotations:
            continue
            
        annotation = escrime_annotations[image_id]
        
        # Extract ego and exo relationships
        ego_rel01 = annotation.get("ego", {}).get("rel01")
        ego_rel10 = annotation.get("ego", {}).get("rel10") 
        exo_rel01 = annotation.get("exo", {}).get("rel01")
        exo_rel10 = annotation.get("exo", {}).get("rel10")
        
        # Skip if not using valid directions
        if ego_rel01 not in VALID_DIRECTIONS or exo_rel01 not in VALID_DIRECTIONS:
            continue
        if ego_rel10 not in VALID_DIRECTIONS or exo_rel10 not in VALID_DIRECTIONS:
            continue
        
        # Extract objects and captions
        objects = annotation.get("objects", [])
        if len(objects) < 2:
            continue  # Need at least 2 objects
            
        obj0 = objects[0]  # First object
        obj1 = objects[1]  # Second object
        
        caption0 = obj0.get("caption", "")
        caption1 = obj1.get("caption", "")
        
        # Create training samples with different configurations
        configs = [
            {
                'ego_rel': ego_rel01,
                'exo_rel': exo_rel01,
                'caption0': caption0,
                'caption1': caption1,
                'data': row
            },
            {
                'ego_rel': ego_rel10,
                'exo_rel': exo_rel10,
                'caption0': caption1,  # Swapped
                'caption1': caption0,  # Swapped
                'data': swap_features(row) if 'swap_features' in globals() else row
            }
        ]
        
        for config in configs:
            ego_rel = config['ego_rel']
            exo_rel = config['exo_rel']
            
            caption0 = config['caption0']
            caption1 = config['caption1']
            
            # Generate training samples based on the spatial relationships
            if ego_rel == exo_rel:
                # Both perspective - use the common direction
                text_prompt = f"{caption0} is {ego_rel} of {caption1}"
                rows.append({
                    "image_id": image_id,
                    "text": text_prompt,
                    "ego_rel01": ego_rel,
                    "exo_rel01": exo_rel,
                    "pov_label": "both",
                    **{col: config['data'][col] for col in POV_FEATURE_COLUMNS if col in config['data']}
                })
                
                # Neither perspective (with different direction)
                other_dirs = [d for d in VALID_DIRECTIONS if d != ego_rel]
                if other_dirs:
                    other_dir = random.choice(other_dirs)
                    text_prompt = f"{caption0} is {other_dir} of {caption1}"
                    rows.append({
                        "image_id": image_id,
                        "text": text_prompt,
                        "ego_rel01": ego_rel,
                        "exo_rel01": exo_rel,
                        "pov_label": "neither",
                        **{col: config['data'][col] for col in POV_FEATURE_COLUMNS if col in config['data']}
                    })
            else:
                # Egocentric perspective - use ego direction
                text_prompt = f"{caption0} is {ego_rel} of {caption1}"
                rows.append({
                    "image_id": image_id,
                    "text": text_prompt,
                    "ego_rel01": ego_rel,
                    "exo_rel01": exo_rel,
                    "pov_label": "egocentric",
                    **{col: config['data'][col] for col in POV_FEATURE_COLUMNS if col in config['data']}
                })
                
                # Exocentric perspective - use exo direction
                text_prompt = f"{caption0} is {exo_rel} of {caption1}"
                rows.append({
                    "image_id": image_id,
                    "text": text_prompt,
                    "ego_rel01": ego_rel,
                    "exo_rel01": exo_rel,
                    "pov_label": "exocentric",
                    **{col: config['data'][col] for col in POV_FEATURE_COLUMNS if col in config['data']}
                })
                
                # Neither perspective - use a different direction
                other_dirs = [d for d in VALID_DIRECTIONS if d not in [ego_rel, exo_rel]]
                if other_dirs:
                    other_dir = random.choice(other_dirs)
                    text_prompt = f"{caption0} is {other_dir} of {caption1}"
                    rows.append({
                        "image_id": image_id,
                        "text": text_prompt,
                        "ego_rel01": ego_rel,
                        "exo_rel01": exo_rel,
                        "pov_label": "neither",
                        **{col: config['data'][col] for col in POV_FEATURE_COLUMNS if col in config['data']}
                    })
    
    return pd.DataFrame(rows)

class ESCRIMEDataset(Dataset):
    def __init__(self, df, tokenizer, pov_scaler, max_length=128, multiplier=5):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.multiplier = multiplier
        self.pov_scaler = pov_scaler
        
        # Ensure POV labels are properly encoded
        if 'pov_label' in df.columns:
            unique_labels = sorted(df['pov_label'].unique())
            print(f"Unique POV labels in ESCRIME dataset: {unique_labels}")
            
            # Encode labels using the global label encoder
            self.df = df.copy()
            self.df['pov_label_encoded'] = label_encoder.transform(self.df['pov_label'])
        
    def __len__(self):
        return len(self.df) * self.multiplier
    
    def __getitem__(self, index):
        actual_index = index % len(self.df)
        row = self.df.iloc[actual_index]
        
        # Tokenize text
        encoding = self.tokenizer(
            row["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Extract and normalize POV features
        pov_features = extract_pov_features(row)
        
        # Add small amount of noise for augmentation
        noise = np.random.normal(0, 0.05, len(pov_features))
        pov_features = pov_features + noise
        
        # Normalize using the fitted scaler
        pov_features_normalized = self.pov_scaler.transform(pov_features.reshape(1, -1))[0]
        
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "pov_features": torch.FloatTensor(pov_features_normalized),
            "pov_label": torch.LongTensor([row['pov_label_encoded']])[0],
            "text": row["text"],
            "image_id": row["image_id"],
            "ego_rel01": row["ego_rel01"],
            "exo_rel01": row["exo_rel01"]
        }
    
    @staticmethod
    def collate_fn(batch):
        """Custom collate function for ESCRIME data"""
        input_ids = torch.stack([item["input_ids"] for item in batch])
        attention_mask = torch.stack([item["attention_mask"] for item in batch])
        pov_features = torch.stack([item["pov_features"] for item in batch])
        pov_labels = torch.stack([item["pov_label"] for item in batch])
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pov_features": pov_features,
            "pov_labels": pov_labels,
            "texts": [item["text"] for item in batch],
            "image_ids": [item["image_id"] for item in batch],
            "ego_rel01s": [item["ego_rel01"] for item in batch],
            "exo_rel01s": [item["exo_rel01"] for item in batch]
        }

def run_escrime_finetuning():
    """Main function to run ESCRIME fine-tuning with corrected data loading"""
    
    print("\n" + "="*80)
    print("STARTING ESCRIME DATA FINE-TUNING")
    print("="*80)
    
    # Load ESCRIME data
    try:
        print("Loading ESCRIME data...")
        escrime_df = pd.read_csv(ESCRIME_CSV_PATH)
        with open(ESCRIME_JSON_PATH, "r", encoding='utf-8') as f:
            escrime_annotations = json.load(f)
        
        print(f"Loaded {len(escrime_df)} ESCRIME samples")
        print(f"Loaded annotations for {len(escrime_annotations)} images")
        
        # Debug: Show structure
        print("\nFirst annotation structure:")
        first_key = list(escrime_annotations.keys())[0]
        print(f"Key: {first_key}")
        print(f"Value: {escrime_annotations[first_key]}")
        
    except FileNotFoundError as e:
        print(f"ESCRIME data files not found: {e}")
        print("Skipping ESCRIME fine-tuning...")
        return
    except Exception as e:
        print(f"Error loading ESCRIME data: {e}")
        return
    
    # Create ESCRIME dataset with corrected function
    print("Creating ESCRIME dataset with captions...")
    escrime_dataset_df = create_escrime_dataset_corrected(escrime_df, escrime_annotations)
    
    if len(escrime_dataset_df) == 0:
        print("No valid ESCRIME samples found. Skipping fine-tuning...")
        return
    
    print(f"Created {len(escrime_dataset_df)} ESCRIME training samples")
    print(f"Sample texts:")
    for i in range(min(3, len(escrime_dataset_df))):
        print(f"  {i+1}: {escrime_dataset_df.iloc[i]['text']}")
    
    # Create dataset and loader
    escrime_dataset = ESCRIMEDataset(
        escrime_dataset_df, 
        tokenizer, 
        pov_scaler,  # Use the same scaler as training
        max_length=256,  # Longer for captions
        multiplier=3
    )
    
    escrime_loader = DataLoader(
        escrime_dataset,
        batch_size=16,  # Smaller batch size for longer sequences
        shuffle=True,
        collate_fn=escrime_dataset.collate_fn,
        num_workers=2
    )
    
    print(f"ESCRIME DataLoader created with {len(escrime_loader)} batches")
    
    # Fine-tune each trained model
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for name, model_instance in models_to_train.items():
        original_model_path = f'best_{name.replace(" ", "_").lower()}.pt'
        
        try:
            # Load the originally trained model
            print(f"\nLoading trained model: {original_model_path}")
            model_instance.load_state_dict(torch.load(original_model_path, map_location=DEVICE))
            
            # Fine-tune on ESCRIME data
            finetuned_path = fine_tune_with_escrime(
                model_instance, 
                name, 
                escrime_loader, 
                val_loader,
                num_epochs=5,  # Fewer epochs for fine-tuning
                lr=1e-5  # Lower learning rate
            )
            
            print(f"Fine-tuned model saved to: {finetuned_path}")
            
        except FileNotFoundError:
            print(f"Original model file {original_model_path} not found. Skipping fine-tuning for {name}.")
            continue
        except Exception as e:
            print(f"Error fine-tuning {name}: {e}")
            import traceback
            traceback.print_exc()
            continue

# Run the corrected fine-tuning
run_escrime_finetuning()

