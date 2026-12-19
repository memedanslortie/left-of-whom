# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 246126140)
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
    "normalized_x_diff", "normalized_z_diff", "angle_2d",
    "orientation_A", "orientation_B", "depth_diff_AB",
    "dist_3d", "normalized_z_diff", "depth_diff_AB", "depth_ratio_AB",
    "avg_depth_A", "avg_depth_B", "bbox_area_A", "bbox_area_B", "area_ratio",
    "depth_range_A", "depth_range_B"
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
def generate_question(direction):
    """Generate a spatial question in English, always A then B."""
    direction_map = {
        "left": "to the left of",
        "right": "to the right of",
        "front": "in front of",
        "behind": "behind"
    }
    return f"Person A is {direction_map[direction]} person B."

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
                **{col: row[col] for col in POV_FEATURE_COLUMNS if col in row},
                **{col: row[col] for col in BBOX_FEATURES if col in row}
            }

        if ego_rel01 == exo_rel01:
            # Case 1: ego and exo agree -> 1 "both" + 2 "neither"
            # 1. The agreed direction -> "both"
            text_both = generate_question(ego_rel01)
            rows.append(create_row_with_features(
                row["image_id"], text_both, ego_rel01, exo_rel01, "both", split, row
            ))
            # 2-3. Pick 2 random other directions -> "neither"
            other_directions = [d for d in VALID_DIRECTIONS if d != ego_rel01]
            random.shuffle(other_directions)
            for direction in other_directions[:2]:
                text_neither = generate_question(direction)
                rows.append(create_row_with_features(
                    row["image_id"], text_neither, ego_rel01, exo_rel01, "neither", split, row
                ))
        else:
            # Case 2: ego and exo disagree -> 1 "egocentric" + 1 "exocentric" + 1 "neither"
            # 1. Ego direction -> "egocentric"
            text_ego = generate_question(ego_rel01)
            rows.append(create_row_with_features(
                row["image_id"], text_ego, ego_rel01, exo_rel01, "egocentric", split, row
            ))
            # 2. Exo direction -> "exocentric"
            text_exo = generate_question(exo_rel01)
            rows.append(create_row_with_features(
                row["image_id"], text_exo, ego_rel01, exo_rel01, "exocentric", split, row
            ))
            # 3. Pick 1 random other direction -> "neither"
            other_directions = [d for d in VALID_DIRECTIONS if d != ego_rel01 and d != exo_rel01]
            if other_directions:
                random.shuffle(other_directions)
                direction = other_directions[0]
                text_neither = generate_question(direction)
                rows.append(create_row_with_features(
                    row["image_id"], text_neither, ego_rel01, exo_rel01, "neither", split, row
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

special_tokens_dict = {'additional_special_tokens': ['[ROI_A]', '[ROI_B]', '[ROI_CONTEXT]']}
tokenizer.add_special_tokens(special_tokens_dict)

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





# %% [2] code
import torch
import torch.nn as nn
from transformers import BertModel
import timm

class DualHeadVisualBERTModel(nn.Module):
    def __init__(self, image_feature_dim=768, text_feature_dim=768, pov_feature_dim=17):
        super().__init__()
        
        # Image encoder using Vision Transformer
        self.image_encoder = timm.create_model('vit_base_patch16_224', pretrained=True)
        self.image_encoder.head = nn.Identity()
        
        # CNN pour le ROI feature extraction
        self.roi_backbone = timm.create_model('resnet18', pretrained=True)
        backbone_info = self.roi_backbone.feature_info
        self.roi_backbone.dim = backbone_info[-1]['num_chs']
        self.roi_pool_size = (7, 7)
        self.roi_projection = nn.Linear(
            self.roi_backbone.dim * self.roi_pool_size[0] * self.roi_pool_size[1], 
            text_feature_dim
        )
        
        # Text encoder using BERT
        self.text_encoder = BertModel.from_pretrained('bert-base-uncased')
        
        # Project image features to text feature dimension
        self.image_projection = nn.Linear(image_feature_dim, text_feature_dim)
        
        # POV features projection
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        
        # Combined features projection
        combined_dim = text_feature_dim * 3  # image + roi + pov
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
            num_layers=1
        )
        
        # Deux têtes binaires
        self.ego_head = nn.Sequential(
            nn.Linear(text_feature_dim, text_feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(text_feature_dim // 2, 1)
        )
        # Exo head MLP
        self.exo_head = nn.Sequential(
            nn.Linear(text_feature_dim, text_feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(text_feature_dim // 2, 1)
        )
        
    def extract_roi_features(self, images, bboxes):
        feature_maps = self.roi_backbone.forward_features(images)
        valid_rois = []
        for batch_idx, bbox_list in enumerate(bboxes):
            if len(bbox_list) > 0:
                h, w = feature_maps.shape[2], feature_maps.shape[3]
                for bbox in bbox_list:
                    x1, y1, x2, y2 = bbox
                    x1_norm = (x1 / 224.0) * w
                    y1_norm = (y1 / 224.0) * h
                    x2_norm = (x2 / 224.0) * w
                    y2_norm = (y2 / 224.0) * h
                    valid_rois.append(torch.tensor([batch_idx, x1_norm, y1_norm, x2_norm, y2_norm], 
                                                device=bbox.device, dtype=bbox.dtype))
        if valid_rois:
            all_rois = torch.stack(valid_rois)
            from torchvision.ops import roi_pool
            pooled_features = roi_pool(
                feature_maps, 
                all_rois, 
                output_size=self.roi_pool_size,
                spatial_scale=1.0
            )
            pooled_features = pooled_features.view(pooled_features.size(0), -1)
            batch_roi_features = []
            roi_counts = [len(bbox_list) for bbox_list in bboxes]
            roi_idx = 0
            for batch_idx, count in enumerate(roi_counts):
                if count > 0:
                    batch_rois = pooled_features[roi_idx:roi_idx + count]
                    avg_roi_feature = batch_rois.mean(dim=0)
                    roi_idx += count
                else:
                    avg_roi_feature = torch.zeros(pooled_features.size(1), device=images.device)
                batch_roi_features.append(avg_roi_feature)
            roi_features = torch.stack(batch_roi_features)
        else:
            feature_dim = self.roi_backbone.dim * self.roi_pool_size[0] * self.roi_pool_size[1]
            roi_features = torch.zeros(images.size(0), feature_dim, device=images.device)
        roi_features = self.roi_projection(roi_features)
        return roi_features
        
    def forward(self, images, input_ids, attention_mask, bboxes=None, pov_features=None):
        batch_size = images.size(0)
        image_features = self.image_encoder(images)
        image_features = self.image_projection(image_features)
        if bboxes is not None:
            roi_features = self.extract_roi_features(images, bboxes)
        else:
            roi_features = torch.zeros_like(image_features)
        if pov_features is not None:
            pov_features_projected = self.pov_projection(pov_features)
        else:
            pov_features_projected = torch.zeros_like(image_features)
        combined_features = torch.cat([
            image_features, 
            roi_features, 
            pov_features_projected
        ], dim=1)
        combined_image_features = self.combined_projection(combined_features)
        combined_image_features = combined_image_features.unsqueeze(1)
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_outputs.last_hidden_state
        multimodal_features = torch.cat([combined_image_features, text_features], dim=1)
        image_attention = torch.ones(batch_size, 1, device=images.device)
        extended_attention_mask = torch.cat([image_attention, attention_mask], dim=1)
        padding_mask = (extended_attention_mask == 0)
        fused_features = self.multimodal_layers(multimodal_features, src_key_padding_mask=padding_mask)
        pooled_output = fused_features[:, 0, :]  # On prend le token [IMG+ROI+POV]
        ego_logits = self.ego_head(pooled_output).squeeze(-1)
        exo_logits = self.exo_head(pooled_output).squeeze(-1)
        ego_prob = torch.sigmoid(ego_logits)
        exo_prob = torch.sigmoid(exo_logits)
        return ego_prob, exo_prob

# --- Entraînement adapté pour deux têtes ---
def train_dualhead_visualbert(model, train_loader, val_loader, num_epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    bce = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-6, verbose=True
    )
    best_val_acc = 0
    patience_counter = 0
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_total = 0
        train_correct = 0
        for batch in train_loader:
            images = batch['images'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pov_labels = batch['pov_labels'].to(device)
            bboxes = batch.get('bboxes', None)
            if bboxes is not None:
                bboxes = [[bbox.to(device) for bbox in img_bboxes] for img_bboxes in bboxes]
            pov_features = batch.get('pov_features', None)
            if pov_features is not None:
                pov_features = pov_features.to(device)
            ego_labels = ((pov_labels == 0) | (pov_labels == 1)).float()
            exo_labels = ((pov_labels == 0) | (pov_labels == 2)).float()
            optimizer.zero_grad()
            ego_prob, exo_prob = model(images, input_ids, attention_mask, bboxes=bboxes, pov_features=pov_features)
            loss = bce(ego_prob, ego_labels) + bce(exo_prob, exo_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            # Pour l'accuracy 4-classes
            pred_4class = dual_head_to_4class(ego_prob, exo_prob)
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
        train_acc = 100. * train_correct / train_total
        print(f"Epoch {epoch+1}/{num_epochs}: Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%")
        # Validation (similaire)
        model.eval()
        val_loss = 0
        val_total = 0
        val_correct = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch['images'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                pov_labels = batch['pov_labels'].to(device)
                bboxes = batch.get('bboxes', None)
                if bboxes is not None:
                    bboxes = [[bbox.to(device) for bbox in img_bboxes] for img_bboxes in bboxes]
                pov_features = batch.get('pov_features', None)
                if pov_features is not None:
                    pov_features = pov_features.to(device)
                ego_labels = ((pov_labels == 0) | (pov_labels == 1)).float()
                exo_labels = ((pov_labels == 0) | (pov_labels == 2)).float()
                ego_prob, exo_prob = model(images, input_ids, attention_mask, bboxes=bboxes, pov_features=pov_features)
                loss = bce(ego_prob, ego_labels) + bce(exo_prob, exo_labels)
                val_loss += loss.item()
                pred_4class = dual_head_to_4class(ego_prob, exo_prob)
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
        scheduler.step(avg_val_loss)
        print(f'  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), 'best_dualhead_visualbert.pth')
            print("  ✓ New best model saved!")
        else:
            patience_counter += 1
            if patience_counter >= 4:
                print("  🛑 Early stopping triggered")
                break
    model.load_state_dict(torch.load('best_dualhead_visualbert.pth'))
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

def dual_head_to_4class(ego_prob, exo_prob, threshold=0.5):
    ego_bin = (ego_prob > threshold).long()
    exo_bin = (exo_prob > threshold).long()
    lookup = {(1,1):0, (1,0):1, (0,1):2, (0,0):3}
    mapping = ["both", "egocentric", "exocentric", "neither"]
    idx = [lookup[(int(e), int(x))] for e, x in zip(ego_bin, exo_bin)]
    return [mapping[i] for i in idx]

def test_dualhead_examples(model, val_dataset, num_examples=5):
    model.eval()
    device = next(model.parameters()).device
    print(f"\n=== TEST DUAL HEAD MODEL ON {num_examples} EXAMPLES ===")
    with torch.no_grad():
        for i in range(min(num_examples, len(val_dataset))):
            sample = val_dataset[i]
            images = sample['image'].unsqueeze(0).to(device)
            tokenized = tokenizer([sample['text']], padding=True, truncation=True, return_tensors='pt')
            input_ids = tokenized['input_ids'].to(device)
            attention_mask = tokenized['attention_mask'].to(device)
            bboxes = None
            if 'bboxes' in sample and len(sample['bboxes']) > 0:
                bboxes = [[bbox.to(device) for bbox in sample['bboxes']]]
            pov_features = None
            if 'pov_features' in sample:
                pov_features = sample['pov_features'].unsqueeze(0).to(device)
            ego_prob, exo_prob = model(images, input_ids, attention_mask, bboxes=bboxes, pov_features=pov_features)
            pred_4class = dual_head_to_4class(ego_prob, exo_prob)[0]
            true_label = sample['pov_label'].item()
            print(f"\nExample {i+1}:")
            print(f"  Image ID: {sample['image_id']}")
            print(f"  Text: '{sample['text']}'")
            print(f"  Ego rel01: {sample['ego_rel01']}")
            print(f"  Exo rel01: {sample['exo_rel01']}")
            print(f"  True label: {POV_CLASSES[true_label]}")
            print(f"  Prediction: {pred_4class}")
            print(f"  Ego prob: {ego_prob.item():.3f}, Exo prob: {exo_prob.item():.3f}")
            print(f"  Correct: {'✓' if pred_4class == POV_CLASSES[true_label] else '✗'}")

# Utilisation :
print("=== CREATING DUAL HEAD VISUALBERT MODEL ===")
dualhead_model = DualHeadVisualBERTModel()
dualhead_model.text_encoder.resize_token_embeddings(len(tokenizer))

print("\n=== STARTING TRAINING ===")
train_dualhead_visualbert(dualhead_model, train_loader, val_loader, num_epochs=25)
print("=== TRAINING COMPLETED ===")
test_dualhead_examples(dualhead_model, val_dataset, num_examples=8)

# %% [3] code
import matplotlib.pyplot as plt
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torchvision.transforms.functional import to_pil_image

def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean

def visualize_dualhead_predictions_and_confusion(model, dataset, num_examples=8, threshold=0.5):
    model.eval()
    device = next(model.parameters()).device
    all_true_4class = []
    all_pred_4class = []
    all_true_ego = []
    all_pred_ego = []
    all_true_exo = []
    all_pred_exo = []

    print(f"\n=== VISUALISATION DES PRÉDICTIONS DUAL-HEAD ===")
    with torch.no_grad():
        indices = list(range(len(dataset)))
        for i in indices:
            sample = dataset[i]
            image = sample['image'].unsqueeze(0).to(device)
            tokenized = tokenizer([sample['text']], padding=True, truncation=True, return_tensors='pt')
            input_ids = tokenized['input_ids'].to(device)
            attention_mask = tokenized['attention_mask'].to(device)
            bboxes = None
            if 'bboxes' in sample and len(sample['bboxes']) > 0:
                bboxes = [[bbox.to(device) for bbox in sample['bboxes']]]
            pov_features = None
            if 'pov_features' in sample:
                pov_features = sample['pov_features'].unsqueeze(0).to(device)
            ego_prob, exo_prob = model(image, input_ids, attention_mask, bboxes=bboxes, pov_features=pov_features)
            pred_4class = dual_head_to_4class(ego_prob, exo_prob, threshold=threshold)[0]
            true_label = sample['pov_label'].item()
            all_true_4class.append(POV_CLASSES[true_label])
            all_pred_4class.append(pred_4class)
            # Ego/exo binaires
            ego_true = int(true_label in [0, 1])
            exo_true = int(true_label in [0, 2])
            ego_pred = int((ego_prob > threshold).item())
            exo_pred = int((exo_prob > threshold).item())
            all_true_ego.append(ego_true)
            all_pred_ego.append(ego_pred)
            all_true_exo.append(exo_true)
            all_pred_exo.append(exo_pred)

            # Affichage exemples
            if i < num_examples:
                img_visu = denormalize(sample['image']).clip(0, 1)
                img_pil = to_pil_image(img_visu)
                plt.figure(figsize=(4, 4))
                plt.imshow(img_pil)
                plt.title(f"Vrai: {POV_CLASSES[true_label]} | Prédit: {pred_4class}")
                plt.axis('off')
                plt.show()
                print(f"Image ID: {sample['image_id']}")
                print(f"Texte: '{sample['text']}'")
                print(f"Ego rel01: {sample['ego_rel01']}")
                print(f"Exo rel01: {sample['exo_rel01']}")
                print(f"Vrai label: {POV_CLASSES[true_label]}")
                print(f"Prédiction: {pred_4class}")
                print(f"Ego prob: {ego_prob.item():.3f}, Exo prob: {exo_prob.item():.3f}")
                print(f"Correct: {'✓' if pred_4class == POV_CLASSES[true_label] else '✗'}")
                print("-" * 40)

    # Matrice de confusion 4 classes
    plt.figure(figsize=(6, 5))
    cm4 = confusion_matrix(all_true_4class, all_pred_4class, labels=POV_CLASSES)
    ConfusionMatrixDisplay(cm4, display_labels=POV_CLASSES).plot(cmap='Blues', values_format='d')
    plt.title("Matrice de confusion 4-classes")
    plt.show()

    # Matrice de confusion ego (binaire)
    plt.figure(figsize=(4, 4))
    cm_ego = confusion_matrix(all_true_ego, all_pred_ego, labels=[0, 1])
    ConfusionMatrixDisplay(cm_ego, display_labels=["non-ego", "ego"]).plot(cmap='Oranges', values_format='d')
    plt.title("Matrice de confusion Ego (binaire)")
    plt.show()

    # Matrice de confusion exo (binaire)
    plt.figure(figsize=(4, 4))
    cm_exo = confusion_matrix(all_true_exo, all_pred_exo, labels=[0, 1])
    ConfusionMatrixDisplay(cm_exo, display_labels=["non-exo", "exo"]).plot(cmap='Greens', values_format='d')
    plt.title("Matrice de confusion Exo (binaire)")
    plt.show()

# Exemple d'utilisation :
visualize_dualhead_predictions_and_confusion(dualhead_model, val_dataset, num_examples=8, threshold=0.5)

# %% [4] code


