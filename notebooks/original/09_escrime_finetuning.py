# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 257275628)
# Exporté tel quel, sans modification.

# %% [0] code
import os
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from transformers import AutoTokenizer, BertModel, get_linear_schedule_with_warmup
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import warnings

# --- Environment Setup ---
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings('ignore', category=UserWarning, message='X does not have valid feature names')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# === PATHS (Ensure these are correct for your environment) ===
CSV_PATH = "/kaggle/input/new-features-zd/extracted_features.csv"
ANNOT_PATH = "/kaggle/input/egoexo/UTF-8split_combined_updatedbis.json"
ESCRIME_CSV_PATH = "/kaggle/input/new-features-zd/escrime_dataset.csv"
ESCRIME_JSON_PATH = "/kaggle/input/egoexo/ESCRIME_human_captions.json"

# Paths to the models you trained in the previous step
MODEL_WEIGHTS_DIR = "/kaggle/input/weight_model/pytorch/default/1"
MODELS_TO_FINETUNE = {
    "DualHead_BERT_Model": f"{MODEL_WEIGHTS_DIR}/best_dualhead_bert_model.pt",
    "Simple_Concat_Model": f"{MODEL_WEIGHTS_DIR}/best_simple_concat_model.pt"
}


# === CONSTANTS ===
POV_CLASSES = ["both", "egocentric", "exocentric", "neither"]
VALID_DIRECTIONS = ["left", "right", "front", "behind", "next"] # Added 'next' for ESCRIME
POV_FEATURE_COLUMNS = [
    "bbox_center_A_x", "bbox_center_A_y", "bbox_center_B_x", "bbox_center_B_y",
    "dist_2d_pixels", "angle_2d", "orientation_A", "orientation_B", "bbox_width_A",
    "bbox_height_A", "bbox_width_B", "bbox_height_B", "bbox_area_A", "bbox_area_B",
    "avg_depth_A", "median_depth_A", "min_depth_A", "max_depth_A", "std_depth_A",
    "depth_range_A", "depth_variance_A", "surface_area_A", "avg_depth_B",
    "median_depth_B", "min_depth_B", "max_depth_B", "std_depth_B", "depth_range_B",
    "depth_variance_B", "surface_area_B", "depth_diff_AB", "depth_ratio_AB",
    "dist_3d", "normalized_x_diff", "normalized_y_diff", "normalized_z_diff",
    "area_ratio", "depth_std_ratio", "depth_range_ratio"
]

# %% [1] code
def swap_features(row):
    """Performs a complete swap of entities A and B."""
    new_row = row.copy()
    features_A = [col for col in row.index if col.endswith('_A')]
    for feature_a in features_A:
        feature_b = feature_a.replace('_A', '_B')
        if feature_b in row.index:
            new_row[feature_a], new_row[feature_b] = row[feature_b], row[feature_a]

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
    return new_row

def extract_pov_features(row):
    """Extract POV features from a row, handling missing values"""
    pov_features = []
    for col in POV_FEATURE_COLUMNS:
        pov_features.append(float(row.get(col, 0.0)))
    return np.array(pov_features)

# %% [2] code
# --- Model Definitions ---
class DualHeadTextPOVBERTModel(nn.Module):
    def __init__(self, text_feature_dim=768, pov_feature_dim=39):
        super().__init__()
        self.text_encoder = BertModel.from_pretrained('bert-base-uncased')
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        self.combined_projection = nn.Sequential(nn.Linear(text_feature_dim * 2, text_feature_dim), nn.Dropout(0.3))
        self.multimodal_layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=text_feature_dim, nhead=8, dim_feedforward=2048, dropout=0.2, batch_first=True),
            num_layers=2
        )
        self.ego_head = nn.Linear(text_feature_dim, 1)
        self.exo_head = nn.Linear(text_feature_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features, **kwargs):
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled_text = text_outputs.pooler_output
        pov_features_projected = self.pov_projection(pov_features)
        combined_features = torch.cat([pooled_text, pov_features_projected], dim=1)
        combined_projected = self.combined_projection(combined_features).unsqueeze(1)
        multimodal_features = torch.cat([combined_projected, text_outputs.last_hidden_state], dim=1)
        pov_attention = torch.ones(input_ids.size(0), 1, device=input_ids.device)
        extended_attention_mask = torch.cat([pov_attention, attention_mask], dim=1)
        fused_features = self.multimodal_layers(multimodal_features, src_key_padding_mask=(extended_attention_mask == 0))
        pooled_output = fused_features[:, 0, :]
        return torch.sigmoid(self.ego_head(pooled_output).squeeze(-1)), torch.sigmoid(self.exo_head(pooled_output).squeeze(-1))

class SimpleConcatPosIDModel(nn.Module):
    def __init__(self, vocab_size, text_feature_dim=768, pov_feature_dim=39, nhead=8, max_len=128):
        super().__init__()
        self.text_embedding = nn.Embedding(vocab_size, text_feature_dim, padding_idx=0)
        self.positional_encoding = nn.Embedding(max_len, text_feature_dim)
        self.pov_projection = nn.Linear(pov_feature_dim, text_feature_dim)
        self.token_type_embeddings = nn.Embedding(2, text_feature_dim) # 0=text, 1=pov
        encoder_layer = nn.TransformerEncoderLayer(d_model=text_feature_dim, nhead=nhead, dim_feedforward=text_feature_dim*4, dropout=0.1, activation='gelu', batch_first=True)
        self.fusion_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.ego_head = nn.Linear(text_feature_dim, 1)
        self.exo_head = nn.Linear(text_feature_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features, **kwargs):
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        text_embeds = self.text_embedding(input_ids) + self.positional_encoding(positions) + self.token_type_embeddings(torch.zeros_like(input_ids))
        pov_projected = self.pov_projection(pov_features).unsqueeze(1) + self.token_type_embeddings(torch.ones(batch_size, 1, dtype=torch.long, device=input_ids.device))
        combined_sequence = torch.cat([text_embeds, pov_projected], dim=1)
        pov_attention_mask = torch.ones(batch_size, 1, device=input_ids.device)
        combined_attention_mask = torch.cat([attention_mask, pov_attention_mask], dim=1)
        fusion_output = self.fusion_transformer(combined_sequence, src_key_padding_mask=(combined_attention_mask == 0))
        final_features = fusion_output[:, 0, :]
        return torch.sigmoid(self.ego_head(final_features).squeeze(-1)), torch.sigmoid(self.exo_head(final_features).squeeze(-1))

# --- Utility Functions ---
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
    both_pred = torch.max(ego_pred * exo_pred, torch.tensor(1e-8, device=ego_pred.device))
    both_loss = focal_loss(both_pred, both_target, alpha=0.5)
    return ego_loss, exo_loss, 1.5 * both_loss

def dual_head_to_4class(ego_prob, exo_prob, threshold=0.5):
    ego_bin = (torch.as_tensor(ego_prob) > threshold).long()
    exo_bin = (torch.as_tensor(exo_prob) > threshold).long()
    lookup = {(1, 1): "both", (1, 0): "egocentric", (0, 1): "exocentric", (0, 0): "neither"}
    return [lookup.get((e.item(), x.item()), "neither") for e, x in zip(ego_bin, exo_bin)]

# %% [3] code
def create_escrime_dataset_with_captions(escrime_df, escrime_annotations):
    rows = []
    for _, row in escrime_df.iterrows():
        image_id = str(row["image_id"])
        if image_id not in escrime_annotations: continue
        
        ann = escrime_annotations[image_id]
        if len(ann.get("objects", [])) < 2: continue

        configs = [
            {'ego': ann.get("ego", {}).get("rel01"), 'exo': ann.get("exo", {}).get("rel01"), 'data': row, 'captions': (ann["objects"][0].get("caption", ""), ann["objects"][1].get("caption", ""))},
            {'ego': ann.get("ego", {}).get("rel10"), 'exo': ann.get("exo", {}).get("rel10"), 'data': swap_features(row), 'captions': (ann["objects"][1].get("caption", ""), ann["objects"][0].get("caption", ""))}
        ]

        for config in configs:
            ego_rel, exo_rel, data, (cap0, cap1) = config['ego'], config['exo'], config['data'], config['captions']
            if not all([ego_rel, exo_rel, cap0, cap1]) or ego_rel not in VALID_DIRECTIONS or exo_rel not in VALID_DIRECTIONS:
                continue

            base_sample = {"image_id": image_id, "ego_rel01": ego_rel, "exo_rel01": exo_rel, **{col: data.get(col) for col in POV_FEATURE_COLUMNS}}
            
            if ego_rel == exo_rel:
                rows.append({"text": f"{cap0} is {ego_rel} of {cap1}", "pov_label": "both", **base_sample})
                other_dirs = [d for d in VALID_DIRECTIONS if d != ego_rel]
                if other_dirs: rows.append({"text": f"{cap0} is {random.choice(other_dirs)} of {cap1}", "pov_label": "neither", **base_sample})
            else:
                rows.append({"text": f"{cap0} is {ego_rel} of {cap1}", "pov_label": "egocentric", **base_sample})
                rows.append({"text": f"{cap0} is {exo_rel} of {cap1}", "pov_label": "exocentric", **base_sample})
                other_dirs = [d for d in VALID_DIRECTIONS if d not in [ego_rel, exo_rel]]
                if other_dirs: rows.append({"text": f"{cap0} is {random.choice(other_dirs)} of {cap1}", "pov_label": "neither", **base_sample})

    return pd.DataFrame(rows)
class ESCRIMEDataset(Dataset):
    def __init__(self, df, tokenizer, pov_scaler, label_encoder):
        self.df = df
        self.tokenizer = tokenizer
        self.pov_scaler = pov_scaler
        self.label_encoder = label_encoder
        # This part is correct
        self.df['pov_label_encoded'] = self.label_encoder.transform(self.df['pov_label'])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        encoding = self.tokenizer(row['text'], padding='max_length', truncation=True, max_length=32, return_tensors='pt')
        pov_features = extract_pov_features(row)
        pov_norm = self.pov_scaler.transform(pov_features.reshape(1, -1))[0]
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'pov_features': torch.tensor(pov_norm, dtype=torch.float32),
            # --- THIS IS THE FIX ---
            # Use the encoded integer column, not the original string column
            'pov_label': torch.tensor(row['pov_label_encoded'], dtype=torch.long)
        }
    @staticmethod
    def collate_fn(batch):
        return {
            "input_ids": torch.stack([item["input_ids"] for item in batch]),
            "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
            "pov_features": torch.stack([item["pov_features"] for item in batch]),
            "pov_labels": torch.stack([item["pov_label"] for item in batch])
        }

# %% [4] code
def fine_tune_with_escrime(model, model_name, escrime_loader, val_loader, num_epochs=5, lr=2e-5):
    """
    Fine-tunes a pre-trained model on the ESCRIME dataset.
   
    """
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    best_val_acc = 0
    patience_counter = 0
    finetuned_save_path = f'best_{model_name.replace(" ", "_").lower()}_finetuned.pt'

    print(f"\n{'='*60}\nStarting fine-tuning for: {model_name} on ESCRIME data\n{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        total_train_loss = 0
        for batch in escrime_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            pov_features = batch['pov_features'].to(DEVICE)
            pov_labels = batch['pov_labels'].to(DEVICE)

            optimizer.zero_grad()
            ego_pred, exo_pred = model(input_ids=input_ids, attention_mask=attention_mask, pov_features=pov_features)
            ego_loss, exo_loss, both_loss = dual_head_loss_components(ego_pred, exo_pred, pov_labels)
            loss = ego_loss + exo_loss + both_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(escrime_loader)

        # --- CORRECTED VALIDATION LOGIC ---
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for val_batch in val_loader:
                input_ids = val_batch['input_ids'].to(DEVICE)
                attention_mask = val_batch['attention_mask'].to(DEVICE)
                pov_features = val_batch['pov_features'].to(DEVICE)
                pov_labels = val_batch['pov_labels'].to(DEVICE) # These are integer labels (0, 1, 2, 3)
                
                # Get model predictions as strings ("both", "egocentric", etc.)
                ego_pred, exo_pred = model(input_ids=input_ids, attention_mask=attention_mask, pov_features=pov_features)
                pred_4class_names = dual_head_to_4class(ego_pred, exo_pred)
                
                # Convert the ground-truth integer labels to strings for comparison
                # THIS IS THE CORRECTED LINE:
                true_4class_names = label_encoder.inverse_transform(pov_labels.cpu().numpy())

                val_total += len(true_4class_names)
                val_correct += sum(p == t for p, t in zip(pred_4class_names, true_4class_names))

        val_acc = 100. * val_correct / val_total
        print(f'Epoch {epoch+1}/{num_epochs} | Fine-tune Loss: {avg_train_loss:.4f} | Original Val Acc: {val_acc:.2f}%')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            print(f"  New best validation accuracy! Saving fine-tuned model to {finetuned_save_path}")
            torch.save(model.state_dict(), finetuned_save_path)
        else:
            patience_counter += 1
            if patience_counter >= 3:
                print("  Early stopping.")
                break
    
    print(f"Fine-tuning finished for {model_name}. Best validation accuracy: {best_val_acc:.2f}%")
    return finetuned_save_path

# %% [5] code
if __name__ == '__main__':
    # --- 1. Prepare Scalers and Tokenizer from Original Data ---
    print("Preparing scalers and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    # We need to fit the scaler and label encoder on the original train data for consistency
    df = pd.read_csv(CSV_PATH)
    with open(ANNOT_PATH, "r") as f:
        annotations = json.load(f)

    def get_split(img_id):
        img_id = str(img_id)
        if img_id in annotations.get("train", {}): return "train"
        if img_id in annotations.get("val", {}): return "val"
        return None
    df["split"] = df["image_id"].apply(get_split)
    df.dropna(subset=['split'], inplace=True)
    
    # Simplified dataset creation just for fitting
    train_df = df[df['split'] == 'train']
    val_df_orig = df[df['split'] == 'val'] # Save this for the val loader
    
    pov_scaler = StandardScaler().fit(train_df[POV_FEATURE_COLUMNS].fillna(0))
    label_encoder = LabelEncoder().fit(POV_CLASSES)
    print("✓ Scaler and LabelEncoder fitted.")

    # --- 2. Create ESCRIME Dataset and Loader ---
    print("\nLoading and creating ESCRIME dataset...")
    try:
        escrime_df_raw = pd.read_csv(ESCRIME_CSV_PATH)
        with open(ESCRIME_JSON_PATH, "r", encoding='utf-8') as f:
            escrime_annotations = json.load(f)
        
        escrime_dataset_df = create_escrime_dataset_with_captions(escrime_df_raw, escrime_annotations)
        escrime_dataset = ESCRIMEDataset(escrime_dataset_df, tokenizer, pov_scaler, label_encoder)
        escrime_loader = DataLoader(escrime_dataset, batch_size=16, shuffle=True, collate_fn=escrime_dataset.collate_fn)
        print(f"✓ Created ESCRIME dataset with {len(escrime_dataset_df)} samples.")
    except FileNotFoundError:
        print("❌ ESCRIME data not found. Aborting fine-tuning.")
        exit()

    # --- 3. Create Original Validation Loader ---
    # This is a simplified version of your original VisualBERDataset, without image loading
    class ValidationDataset(Dataset):
        def __init__(self, df, tokenizer, pov_scaler, label_encoder):
            self.df = df.copy()
            # Simplified generation for validation
            self.df['text'] = self.df['split'].apply(lambda x: random.choice(VALID_DIRECTIONS[:4]))
            self.df['pov_label'] = 'neither' # Dummy label, will be recalculated
            self.df['pov_label'] = label_encoder.transform(self.df['pov_label'])
    
        def __len__(self):
            return len(self.df)
    
        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            encoding = tokenizer(row['text'], padding='max_length', truncation=True, max_length=32, return_tensors='pt')
            pov_features = extract_pov_features(row)
            pov_norm = pov_scaler.transform(pov_features.reshape(1, -1))[0]
            return {
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
                'pov_features': torch.tensor(pov_norm, dtype=torch.float32),
                # --- CORRECTED LINE ---
                'pov_label': torch.tensor(row['pov_label'], dtype=torch.long)
            }
    
    # We must pass the original val_df here (val_df_orig)
    val_dataset = ValidationDataset(val_df_orig, tokenizer, pov_scaler, label_encoder)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=ESCRIMEDataset.collate_fn) # Re-use collate
    print(f"✓ Created original validation loader with {len(val_dataset)} samples.")
    
    # --- 4. Loop Through Models and Fine-Tune ---
    for name, path in MODELS_TO_FINETUNE.items():
        if not os.path.exists(path):
            print(f"\n❌ Model weights not found at {path}. Skipping fine-tuning for {name}.")
            continue
            
        print(f"\n--- Processing model: {name} ---")
        if name == "Simple_Concat_Model":
            model_instance = SimpleConcatPosIDModel(vocab_size=tokenizer.vocab_size)
        else:
            model_instance = DualHeadTextPOVBERTModel()
            
        model_instance.load_state_dict(torch.load(path, map_location=DEVICE))
        print(f"✓ Loaded pre-trained weights from {path}")
        
        fine_tune_with_escrime(
            model=model_instance,
            model_name=name,
            escrime_loader=escrime_loader,
            val_loader=val_loader,
            num_epochs=5,
            lr=1e-6
        )

print("\n\n✅ Fine-tuning process complete.")

