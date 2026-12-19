# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 250609628)
# Exporté tel quel, sans modification.

# %% [0] code
# === PATHS ===
CSV_PATH = "/kaggle/input/new-features-zd/extracted_features.csv"
ANNOT_PATH = "/kaggle/input/egoexo/UTF-8split_combined_updatedbis.json"
IMAGE_FOLDER = "/kaggle/input/egoexo/EgoExo/EgoExo/images"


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

# === DATA LOADING ===
print("Loading data...")
df = pd.read_csv(CSV_PATH)
with open(ANNOT_PATH, "r") as f:
    annotations = json.load(f)

def get_split(img_id):
    img_id = str(img_id)
    return "train" if img_id in annotations["train"] else "val" if img_id in annotations["val"] else None

df["split"] = df["image_id"].map(get_split)
df = df[df["split"].notna()]
print(f"Loaded {len(df)} images with valid splits")

# === DATASET CLASS ===
def create_dataset(df, annotations):
    rows = []
    for _, row in df.iterrows():
        img_id = str(row["image_id"])
        split = row["split"]
        ann = annotations[split].get(img_id, {})
        ego_rel01 = ann["ego"].get("rel01", {})
        exo_rel01 = ann["exo"].get("rel01", {})
        if ego_rel01 not in VALID_DIRECTIONS or exo_rel01 not in VALID_DIRECTIONS:
            continue
            
        def create_row_with_features(image_id, text, ego_rel01, exo_rel01, pov_label, split, row):
            return {
                "image_id": image_id,
                "text": text,
                "ego_rel01": ego_rel01,
                "exo_rel01": exo_rel01,
                "pov_label": pov_label,
                "split": split,
                # Ajouter les POV features
                **{col: row[col] for col in POV_FEATURE_COLUMNS if col in row},
                # Ajouter les BBOX features pour use_roi
                **{col: row[col] for col in BBOX_FEATURES if col in row}
            }

        if ego_rel01 == exo_rel01:
            # Case 1: ego and exo agree -> 1 "both" + 2 "neither"
            
            # 1. The agreed direction -> "both"
            rows.append(create_row_with_features(
                row["image_id"], ego_rel01, ego_rel01, exo_rel01, "both", split, row
            ))
            
            # 2-3. Pick 2 random other directions -> "neither"
            other_directions = [d for d in VALID_DIRECTIONS if d != ego_rel01]
            random.shuffle(other_directions)
            for direction in other_directions[:2]:  # Take first 2
                rows.append(create_row_with_features(
                    row["image_id"], direction, ego_rel01, exo_rel01, "neither", split, row
                ))
        else:
            # Case 2: ego and exo disagree -> 1 "egocentric" + 1 "exocentric" + 1 "neither"
            
            # 1. Ego direction -> "egocentric"
            rows.append(create_row_with_features(
                row["image_id"], ego_rel01, ego_rel01, exo_rel01, "egocentric", split, row
            ))
            
            # 2. Exo direction -> "exocentric"
            rows.append(create_row_with_features(
                row["image_id"], exo_rel01, ego_rel01, exo_rel01, "exocentric", split, row
            ))
            
            # 3. Pick 1 random other direction -> "neither"
            other_directions = [d for d in VALID_DIRECTIONS if d != ego_rel01 and d != exo_rel01]
            if other_directions:
                random.shuffle(other_directions)
                direction = other_directions[0] 
                rows.append(create_row_with_features(
                    row["image_id"], direction, ego_rel01, exo_rel01, "neither", split, row
                ))
    
    return pd.DataFrame(rows)

print("Creating dataset...")
dataset_df = create_dataset(df, annotations)
print(f"original dataset size: {len(df)}")
print(f"created dataset size: {len(dataset_df)}")

# === TRAIN/VAL SPLIT ===
train_df = dataset_df[dataset_df["split"] == "train"].reset_index(drop=True)
val_df = dataset_df[dataset_df["split"] == "val"].reset_index(drop=True)
print(f"Train dataset size: {len(train_df)}")
print(f"Validation dataset size: {len(val_df)}")
        
# === LABEL ENCODING ===
label_encoder = LabelEncoder()
label_encoder.fit(POV_CLASSES)
def encode_labels(df):
    df["pov_label"] = label_encoder.transform(df["pov_label"])
    return df
train_df = encode_labels(train_df)
val_df = encode_labels(val_df)

#=== TEXT TOKENIZATION ===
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
    def __init__(self, df, tokenizer, image_folder, use_pov_features=True, use_roi=False):
        self.df = df
        self.tokenizer = tokenizer
        self.image_folder = image_folder
        self.image_transform = get_image_transforms()
        self.use_pov_features = use_pov_features
        self.use_roi = use_roi
        
        if self.use_pov_features:
            self.pov_columns = [col for col in POV_FEATURE_COLUMNS if col in df.columns]
            print(f"Using POV features: {self.pov_columns}")
            if len(self.pov_columns) > 0:
                self.pov_scaler = StandardScaler()
                
                valid_pov_data = df[self.pov_columns].fillna(0)
                self.pov_scaler.fit(valid_pov_data)
        
        # ROI configuration
        if self.use_roi:
            print("ROI features enabled")
            # Vérifier si les colonnes BBOX existent dans le DataFrame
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
        if self.use_pov_features and hasattr(self, 'pov_columns') and len(self.pov_columns) > 0:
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
        # Utilise le pad_token_id du premier item pour éviter la dépendance globale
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
        if "pov_features" in batch[0]:
            pov_features = torch.stack([item["pov_features"] for item in batch])
            result["pov_features"] = pov_features
            
        if "bboxes" in batch[0]:
            all_bboxes = [item["bboxes"] for item in batch]
            result["bboxes"] = all_bboxes
            
            
        return result
# === DATA LOADERS ===

# Analyser les features POV disponibles
print("Available columns in DataFrame:")
available_pov = [col for col in POV_FEATURE_COLUMNS if col in train_df.columns]
print(f"POV features found: {available_pov}")

print("Available columns in DataFrame:")
available_pov = [col for col in POV_FEATURE_COLUMNS if col in train_df.columns]
print(f"POV features found: {available_pov}")

# Créer les datasets avec use_roi=True pour tester les ROI
train_dataset = VisualBERDataset(train_df, tokenizer, IMAGE_FOLDER, use_pov_features=True, use_roi=True)
val_dataset = VisualBERDataset(val_df, tokenizer, IMAGE_FOLDER, use_pov_features=True, use_roi=True)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=train_dataset.collate_fn,
    num_workers=4
)
val_loader = DataLoader(
    val_dataset,
    batch_size=32,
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

def check_dataset(df):
    for i, row in df.iterrows():
        # Get the expected label based on the row data
        if row['ego_rel01'] == row['exo_rel01']:
            if row['text'] == row['ego_rel01']:
                expected_label = 'both'
            else:
                expected_label = 'neither'
        else:
            if row['text'] == row['ego_rel01']:
                expected_label = 'egocentric'
            elif row['text'] == row['exo_rel01']:
                expected_label = 'exocentric'
            else:
                expected_label = 'neither'
        
        # Handle both string labels and encoded integer labels
        actual_label = row['pov_label']
        if isinstance(actual_label, (int, np.integer)):
            # Convert the expected label to integer using the label_encoder
            expected_label_idx = label_encoder.transform([expected_label])[0]
            assert actual_label == expected_label_idx, f"Row {i}: Expected {expected_label} ({expected_label_idx}), got {actual_label} ({POV_CLASSES[actual_label]})"
        else:
            # Direct string comparison
            assert actual_label == expected_label, f"Row {i}: Expected {expected_label}, got {actual_label}"
    
    print("Dataset logic OK!")

check_dataset(train_df)
check_dataset(val_df)
check_dataset(dataset_df)




# %% [2] code
import torch
import torch.nn as nn
from transformers import BertModel
import timm
from torch.optim.lr_scheduler import OneCycleLR
import matplotlib.pyplot as plt




class DualHeadTextPOVBERTModel(nn.Module):
    def __init__(self, num_classes=2, text_feature_dim=768, pov_feature_dim=39):
        super(DualHeadTextPOVBERTModel, self).__init__()
        
        # Text encoder using BERT
        self.text_encoder = BertModel.from_pretrained('bert-base-uncased')

        # POV features projection
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        
        # Combined features projection (text + pov)
        combined_dim = text_feature_dim * 2  # text pooled + pov projected
        self.combined_projection = nn.Sequential(
            nn.Linear(combined_dim, text_feature_dim),
            nn.Dropout(0.3)
        )
        # Multimodal fusion layers
        self.multimodal_layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=text_feature_dim,
                nhead=8,
                dim_feedforward=2048,
                dropout=0.2,
                batch_first=True
            ),
            num_layers=2
        )
        
       #2 têtes de classif 
        self.ego_head = nn.Linear(text_feature_dim,1)
        self.exo_head = nn.Linear(text_feature_dim,1)
        
    def forward(self, input_ids, attention_mask, pov_features=None):
        batch_size = input_ids.size(0)
        
        # Extract text features
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_outputs.last_hidden_state  # [batch_size, seq_len, 768]
        
        # Get pooled text representation (CLS token)
        pooled_text = text_outputs.pooler_output  # [batch_size, 768]
        
        # Extract POV features
        if pov_features is not None:
            pov_features_projected = self.pov_projection(pov_features)  # [batch_size, 768]
        else:
            pov_features_projected = torch.zeros_like(pooled_text)  # [batch_size, 768]
        
        # Combine text pooled output with POV features
        combined_features = torch.cat([
            pooled_text, 
            pov_features_projected
        ], dim=1)  # [batch_size, 1536]
        
        # Project to text dimension
        combined_projected = self.combined_projection(combined_features)  # [batch_size, 768]
        combined_projected = combined_projected.unsqueeze(1)  # [batch_size, 1, 768]
        
        # Combine with text sequence features
        multimodal_features = torch.cat([combined_projected, text_features], dim=1)  # [batch_size, 1+seq_len, 768]
        
        # Create attention mask for combined features
        pov_attention = torch.ones(batch_size, 1, device=input_ids.device)
        extended_attention_mask = torch.cat([pov_attention, attention_mask], dim=1)
        padding_mask = (extended_attention_mask == 0)
        
        # Apply multimodal fusion
        fused_features = self.multimodal_layers(multimodal_features, src_key_padding_mask=padding_mask)
        
        # Use the first token (POV+text combined) for classification
        pooled_output = fused_features[:, 0, :]
        
        # Classification
        ego_logits = self.ego_head(pooled_output).squeeze(-1)
        exo_logits = self.exo_head(pooled_output).squeeze(-1)
        ego_prob = torch.sigmoid(ego_logits)
        exo_prob = torch.sigmoid(exo_logits)

        return ego_prob,exo_prob
def dual_head_loss(ego_pred, exo_pred, ego_labels, exo_labels):
    bce = nn.BCELoss()
    return bce(ego_pred, ego_labels.float()) + bce(exo_pred, exo_labels.float())

def dual_head_to_4class(ego_prob, exo_prob, threshold=0.5):
    ego_bin = (ego_prob > threshold).long()
    exo_bin = (exo_prob > threshold).long()
    # Map (ego, exo) to class index in POV_CLASSES order
    lookup = {(1,1):0, (1,0):1, (0,1):2, (0,0):3}
    idx = [lookup[(int(e), int(x))] for e, x in zip(ego_bin, exo_bin)]
    mapping = ["both", "egocentric", "exocentric", "neither"]
    return [mapping[i] for i in idx]

def focal_loss(pred, target, gamma=2.0, alpha=0.25):
    """Focal loss for addressing class imbalance"""
    bce = nn.BCELoss(reduction='none')
    loss = bce(pred, target)
    pt = torch.exp(-loss)  # probability of correct class
    focal_weight = alpha * (1-pt)**gamma
    return (focal_weight * loss).mean()

def dual_head_loss_components(ego_pred, exo_pred, pov_labels):
    # pov_labels: 0=both, 1=egocentric, 2=exocentric, 3=neither
    ego_target = ((pov_labels == 1) | (pov_labels == 0)).float()
    exo_target = ((pov_labels == 2) | (pov_labels == 0)).float()
    both_target = (pov_labels == 0).float()

    # Using focal loss instead of BCE
    ego_loss = focal_loss(ego_pred, ego_target, gamma=2.0)
    exo_loss = focal_loss(exo_pred, exo_target, gamma=2.0)
    both_loss = focal_loss(ego_pred * exo_pred, both_target, gamma=2.0, alpha=0.5)
    
    
    both_weight = 1.5
    
    return ego_loss, exo_loss, both_weight * both_loss

def train_dualhead_textpov_bert(model, train_loader, val_loader, num_epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.05)
    scheduler = OneCycleLR(
        optimizer, 
        max_lr=5e-5,
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos'
    )

    best_val_acc = 0
    patience_counter = 0

    train_losses = []
    val_losses = []
    train_ego_losses = []
    train_exo_losses = []
    train_both_losses = []

    print(f"Training on {device}")
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_ego_loss = 0
        train_exo_loss = 0
        train_both_loss = 0
        train_total = 0
        train_correct = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pov_features = batch.get('pov_features', None)
            if pov_features is not None:
                pov_features = pov_features.to(device)
            pov_labels = batch['pov_labels'].to(device)
            ego_labels = ((pov_labels == 0) | (pov_labels == 1)).float()
            exo_labels = ((pov_labels == 0) | (pov_labels == 2)).float()
            optimizer.zero_grad()
            ego_pred, exo_pred = model(input_ids, attention_mask, pov_features=pov_features)
            ego_loss, exo_loss, both_loss = dual_head_loss_components(ego_pred, exo_pred, pov_labels)
            loss = ego_loss + exo_loss + both_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()  # Move scheduler step here for OneCycleLR
            
            train_loss += loss.item()
            train_ego_loss += ego_loss.item()
            train_exo_loss += exo_loss.item()
            train_both_loss += both_loss.item()
            pred_4class = dual_head_to_4class(ego_pred, exo_pred)
            true_4class = []
            for e, x in zip(ego_labels, exo_labels):
                if e == 1 and x == 1:
                    true_4class.append("both")
                elif e == 1:
                    true_4class.append("egocentric")
                elif x == 1:
                    true_4class.append("exocentric")
                else:
                    true_4class.append("neither")
            train_total += len(true_4class)
            train_correct += sum([p == t for p, t in zip(pred_4class, true_4class)])
            
        # Calculate training metrics at epoch end
        train_acc = 100. * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        avg_ego_loss = train_ego_loss / len(train_loader)
        avg_exo_loss = train_exo_loss / len(train_loader)
        avg_both_loss = train_both_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        train_ego_losses.append(avg_ego_loss)
        train_exo_losses.append(avg_exo_loss)
        train_both_losses.append(avg_both_loss)

        # Validation with focal loss for consistency
        model.eval()
        val_loss = 0
        val_total = 0
        val_correct = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                pov_features = batch.get('pov_features', None)
                if pov_features is not None:
                    pov_features = pov_features.to(device)
                pov_labels = batch['pov_labels'].to(device)
                ego_labels = ((pov_labels == 0) | (pov_labels == 1)).float()
                exo_labels = ((pov_labels == 0) | (pov_labels == 2)).float()
                ego_pred, exo_pred = model(input_ids, attention_mask, pov_features=pov_features)
                
                # Use the same loss components as training
                ego_loss, exo_loss, both_loss = dual_head_loss_components(ego_pred, exo_pred, pov_labels)
                loss = ego_loss + exo_loss + both_loss
                val_loss += loss.item()
                
                pred_4class = dual_head_to_4class(ego_pred, exo_pred)
                true_4class = []
                for e, x in zip(ego_labels, exo_labels):
                    if e == 1 and x == 1:
                        true_4class.append("both")
                    elif e == 1:
                        true_4class.append("egocentric")
                    elif x == 1:
                        true_4class.append("exocentric")
                    else:
                        true_4class.append("neither")
                val_total += len(true_4class)
                val_correct += sum([p == t for p, t in zip(pred_4class, true_4class)])
                
        val_acc = 100. * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        print(f'Epoch {epoch+1}/{num_epochs}: Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), 'best_dualhead_textpov_model.pth')
            print("  ✓ New best model saved!")
        else:
            patience_counter += 1
            if patience_counter >= 4:
                print(" Early stopping triggered")
                break
    model.load_state_dict(torch.load('best_dualhead_textpov_model.pth'))
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    # Plot loss curves
    plt.figure(figsize=(10,6))
    plt.plot(train_ego_losses, label='Ego Loss')
    plt.plot(train_exo_losses, label='Exo Loss')
    plt.plot(train_both_losses, label='Both Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Losses (Ego, Exo, Both)')
    plt.legend()
    plt.show()

# === INSTANTIATE AND TRAIN ===
print("\n=== LABEL LOGIC TEST ===")
mapping = ["both", "egocentric", "exocentric", "neither"]
lookup = {(1,1):0, (1,0):1, (0,1):2, (0,0):3}
for i in range(8):
    sample = val_dataset[i]
    pov_label = sample['pov_label'].item() if hasattr(sample['pov_label'], 'item') else sample['pov_label']
    text = sample['text']
    ego_rel01 = sample['ego_rel01']
    exo_rel01 = sample['exo_rel01']
    label_str = mapping[pov_label]
    ego_label = int(pov_label in [0, 1])  # both or egocentric
    exo_label = int(pov_label in [0, 2])  # both or exocentric
    idx = lookup[(ego_label, exo_label)]
    mapped_label = mapping[idx]
    print(f"Sample {i+1}: text='{text}', ego_rel01={ego_rel01}, exo_rel01={exo_rel01}")
    print(f"  Dataset label: {label_str} ({pov_label})")
    print(f"  Dual-head logic: ego={ego_label}, exo={exo_label} -> mapped='{mapped_label}'")
    print(f"  {'✓' if mapped_label == label_str else '✗ MISMATCH!'}\n")
dualhead_model = DualHeadTextPOVBERTModel()
print("\n=== STARTING DUAL HEAD TRAINING ===")
train_dualhead_textpov_bert(dualhead_model, train_loader, val_loader, num_epochs=50)

# === TEST EXAMPLES ===
def test_dualhead_examples(model, val_dataset, num_examples=8):
    model.eval()
    device = next(model.parameters()).device
    print(f"\n=== TEST DUAL HEAD MODEL ON {num_examples} EXAMPLES ===")
    with torch.no_grad():
        for i in range(min(num_examples, len(val_dataset))):
            sample = val_dataset[i]
            tokenized = tokenizer([sample['text']], padding=True, truncation=True, return_tensors='pt')
            input_ids = tokenized['input_ids'].to(device)
            attention_mask = tokenized['attention_mask'].to(device)
            pov_features = None
            if 'pov_features' in sample:
                pov_features = sample['pov_features'].unsqueeze(0).to(device)
            ego_prob, exo_prob = model(input_ids, attention_mask, pov_features=pov_features)
            pred_4class = dual_head_to_4class(ego_prob, exo_prob)[0]
            print(f"\nExample {i+1}:")
            print(f"  Text: '{sample['text']}'")
            print(f"  Ego rel01: {sample['ego_rel01']}")
            print(f"  Exo rel01: {sample['exo_rel01']}")
            print(f"  Prediction: {pred_4class}")
            print(f"  Ego prob: {ego_prob.item():.3f}, Exo prob: {exo_prob.item():.3f}")

test_dualhead_examples(dualhead_model, val_dataset, num_examples=8)

# %% [3] code
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt



def evaluate_dualhead_model(model, val_loader, class_names, threshold=0.5):
    model.eval()
    device = next(model.parameters()).device
    all_preds = []
    all_labels = []
    print("=== EVALUATING DUAL HEAD MODEL ===")
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pov_features = batch.get('pov_features', None)
            if pov_features is not None:
                pov_features = pov_features.to(device)
            pov_labels = batch['pov_labels'].cpu().numpy()
            ego_prob, exo_prob = model(input_ids, attention_mask, pov_features=pov_features)
            preds = dual_head_to_4class(ego_prob, exo_prob, threshold)
            all_preds.extend(preds)
            all_labels.extend([class_names[i] for i in pov_labels])
    # Metrics
    cm = confusion_matrix(all_labels, all_preds, labels=class_names)
    acc = np.mean([p == t for p, t in zip(all_preds, all_labels)])
    print(f"\nOverall Validation Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Dual Head Model')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.show()
    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))
    return all_preds, all_labels

def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean

def show_dualhead_errors(model, val_dataset, all_preds, all_labels, class_names, num_errors=4):
    print("\n=== DUAL HEAD ERROR ANALYSIS ===")
    errors = [(i, p, t) for i, (p, t) in enumerate(zip(all_preds, all_labels)) if p != t]
    print(f"Total misclassified: {len(errors)} / {len(all_labels)}")
    shown = 0
    for idx, pred, true in errors[:num_errors]:
        sample = val_dataset[idx]
        img = denormalize(sample['image']).clip(0, 1)
        img_pil = to_pil_image(img)
        print(f"\nError {shown+1}:")
        print(f"  Image ID: {sample['image_id']}")
        print(f"  Text: '{sample['text']}'")
        print(f"  Ego rel01: {sample['ego_rel01']}")
        print(f"  Exo rel01: {sample['exo_rel01']}")
        print(f"  True label: {true}")
        print(f"  Predicted: {pred}")
        plt.figure(figsize=(4,4))
        plt.imshow(img_pil)
        plt.title(f"True: {true} | Pred: {pred}")
        plt.axis('off')
        plt.show()
        shown += 1
        if shown >= num_errors:
            break

# Usage example:
# Evaluate and visualize errors for your dual head model
all_preds, all_labels = evaluate_dualhead_model(dualhead_model, val_loader, POV_CLASSES, threshold=0.5)
show_dualhead_errors(dualhead_model, val_dataset, all_preds, all_labels, POV_CLASSES, num_errors=6)

