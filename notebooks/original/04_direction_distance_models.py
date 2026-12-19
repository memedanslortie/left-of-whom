# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 243404404)
# Exporté tel quel, sans modification.

# %% [0] code
import os
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

DIRECTIONAL_CLASSES = ["left", "right", "front", "behind"]
DISTANCE_CLASSES = ["far", "next"]

DIRECTION_FEATURE_COLUMNS = [
    "normalized_x_diff",      

    "normalized_z_diff",      

    "angle_2d",               # Angle entre les centres des objets

    "orientation_A", "orientation_B",
    
    "depth_diff_AB",        
]

DISTANCE_FEATURE_COLUMNS = [
    "dist_3d",                
    "normalized_z_diff",      
    "depth_diff_AB",          
    "depth_ratio_AB",         

    "avg_depth_A", "avg_depth_B",
 
    
    "bbox_area_A", "bbox_area_B", "area_ratio",
    
    "depth_range_A", "depth_range_B",
   
]

ALL_FEATURE_COLUMNS = [
    "bbox_center_A_x", "bbox_center_A_y", 
    "bbox_center_B_x", "bbox_center_B_y",
    "dist_2d_pixels", "angle_2d",
    
    "orientation_A", "orientation_B",
    
    "bbox_width_A", "bbox_height_A", 
    "bbox_width_B", "bbox_height_B",
    "bbox_area_A", "bbox_area_B", 
    "area_ratio",

    "avg_depth_A",
    "min_depth_A", "max_depth_A",
    "std_depth_A", 
    "depth_range_A",
    "depth_variance_A", "surface_area_A",
    
    "avg_depth_B",
    "min_depth_B", "max_depth_B",
    "std_depth_B", 
    "depth_range_B",
    "depth_variance_B", "surface_area_B",
    
    "depth_diff_AB", "depth_ratio_AB",
    "dist_3d", "normalized_x_diff",
    "normalized_y_diff", "normalized_z_diff",
    
    "depth_std_ratio", "depth_range_ratio",
    
]

CSV_PATH = "/kaggle/input/depthmaps-marigold/extracted_features_depth_normZoe.csv"
ANNOT_PATH = "/kaggle/input/egoexo/UTF-8split_combined_updatedbis.json"

# === CHARGEMENT DES DONNÉES ===
df = pd.read_csv(CSV_PATH)
with open(ANNOT_PATH, "r") as f:
    annotations = json.load(f)

def get_split(img_id):
    img_id = str(img_id)
    return "train" if img_id in annotations["train"] else "val" if img_id in annotations["val"] else None

df["split"] = df["image_id"].map(get_split)
df = df[df["split"].notna()]

def get_labels(row):
    img_id = str(row["image_id"])
    split = row["split"]
    ann = annotations[split].get(img_id, {})
    direction = ann.get("exo", {}).get("rel01")
    distance = ann.get("exo_distance")
    return pd.Series([direction, distance])

df[["direction", "distance"]] = df.apply(get_labels, axis=1)
df = df[df["direction"].isin(DIRECTIONAL_CLASSES) & df["distance"].isin(DISTANCE_CLASSES)]

direction_encoder = LabelEncoder()
distance_encoder = LabelEncoder()
direction_encoder.fit(DIRECTIONAL_CLASSES)
distance_encoder.fit(DISTANCE_CLASSES)

df["dir_label"] = direction_encoder.transform(df["direction"])
df["dist_label"] = distance_encoder.transform(df["distance"])

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]

dir_scaler = StandardScaler()
X_dir_train = dir_scaler.fit_transform(train_df[DIRECTION_FEATURE_COLUMNS])
X_dir_val = dir_scaler.transform(val_df[DIRECTION_FEATURE_COLUMNS])

X_dir_train = torch.tensor(X_dir_train, dtype=torch.float32)
X_dir_val = torch.tensor(X_dir_val, dtype=torch.float32)
y_dir_train = torch.tensor(train_df["dir_label"].values, dtype=torch.long)
y_dir_val = torch.tensor(val_df["dir_label"].values, dtype=torch.long)

dist_scaler = StandardScaler()
X_dist_train = dist_scaler.fit_transform(train_df[DISTANCE_FEATURE_COLUMNS])
X_dist_val = dist_scaler.transform(val_df[DISTANCE_FEATURE_COLUMNS])

X_dist_train = torch.tensor(X_dist_train, dtype=torch.float32)
X_dist_val = torch.tensor(X_dist_val, dtype=torch.float32)
y_dist_train = torch.tensor(train_df["dist_label"].values, dtype=torch.long)
y_dist_val = torch.tensor(val_df["dist_label"].values, dtype=torch.long)

dir_train_ds = TensorDataset(X_dir_train, y_dir_train)
dir_val_ds = TensorDataset(X_dir_val, y_dir_val)
dir_train_loader = DataLoader(dir_train_ds, batch_size=32, shuffle=True)
dir_val_loader = DataLoader(dir_val_ds, batch_size=32)

dist_train_ds = TensorDataset(X_dist_train, y_dist_train)
dist_val_ds = TensorDataset(X_dist_val, y_dist_val)
dist_train_loader = DataLoader(dist_train_ds, batch_size=32, shuffle=True)
dist_val_loader = DataLoader(dist_val_ds, batch_size=32)

print(f"Caractéristiques pour direction: {len(DIRECTION_FEATURE_COLUMNS)}")
print(f"Caractéristiques pour distance: {len(DISTANCE_FEATURE_COLUMNS)}")
print(f"Échantillons d'entraînement: {len(train_df)}")
print(f"Échantillons de validation: {len(val_df)}")
print(f"Classes de direction: {DIRECTIONAL_CLASSES}")
print(f"Classes de distance: {DISTANCE_CLASSES}")

# %% [1] code


from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

plt.figure(figsize=(20, 15))
plt.subplots_adjust(hspace=0.5)

all_importances = {}

for task_idx, (task_name, X_train, y_train, X_val, y_val, features, all_classes) in enumerate([
    ("Direction", X_dir_train, y_dir_train, X_dir_val, y_dir_val, DIRECTION_FEATURE_COLUMNS, DIRECTIONAL_CLASSES),
    ("Distance", X_dist_train, y_dist_train, X_dist_val, y_dist_val, DISTANCE_FEATURE_COLUMNS, DISTANCE_CLASSES)
]):
    rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf_model.fit(X_train.numpy(), y_train.numpy())
    
    train_accuracy = rf_model.score(X_train.numpy(), y_train.numpy())
    val_accuracy = rf_model.score(X_val.numpy(), y_val.numpy())
    
    importances = rf_model.feature_importances_
    all_importances[task_name] = importances
    indices = np.argsort(importances)[::-1]

    y_pred = rf_model.predict(X_val.numpy())
    
    unique_classes = np.unique(np.concatenate([y_train.numpy(), y_val.numpy()]))
    actual_classes = [all_classes[i] for i in unique_classes]
    
    print(f"\n=== {task_name} ===")
    print(f"Accuracy - Train: {train_accuracy:.4f}, Validation: {val_accuracy:.4f}")
    print(f"Nombre de classes dans les données: {len(unique_classes)}")
    print(f"Classes réellement présentes: {actual_classes}")
    print("\nClassification Report:")
    print(classification_report(y_val.numpy(), y_pred, target_names=actual_classes))
    
    plt.subplot(2, 2, task_idx * 2 + 1)
    cm = confusion_matrix(y_val.numpy(), y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=actual_classes, yticklabels=actual_classes)
    plt.title(f'Matrice de Confusion - {task_name}')
    plt.xlabel('Prédiction')
    plt.ylabel('Vérité')
    
    plt.subplot(2, 2, task_idx * 2 + 2)
    top_n = min(40, len(features))
    sorted_indices = np.argsort(importances)[::-1][:top_n]
    top_features = [features[i] for i in sorted_indices]
    top_importances = importances[sorted_indices]
    
    bars = plt.barh(range(top_n), top_importances, align='center', color='#2c7fb8')
    plt.yticks(range(top_n), top_features)
    plt.gca().invert_yaxis()  # Les plus importantes en haut
    plt.title(f'Top {top_n} Caractéristiques - {task_name}')
    plt.xlabel('Importance Relative')

    for i, v in enumerate(top_importances):
        plt.text(v + 0.002, i, f"{v:.3f}", va='center')

plt.tight_layout()
plt.show()



# %% [2] code
class DualHeadTransformer(nn.Module):
    def __init__(self, num_direction_features, num_distance_features, 
                 d_model=32, nhead=4, num_layers=4, dropout=0.1,
                 num_direction=4, num_distance=2):
        super().__init__()
        self.dir_embedding = nn.Linear(1, d_model)
        self.dist_embedding = nn.Linear(1, d_model)
        
        dir_encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dropout=dropout, batch_first=True)
        self.dir_encoder = nn.TransformerEncoder(dir_encoder_layer, num_layers=num_layers)
        
        dist_encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dropout=dropout, batch_first=True)
        self.dist_encoder = nn.TransformerEncoder(dist_encoder_layer, num_layers=num_layers)
        
        # Têtes de classification
        self.head_direction = nn.Sequential(
            nn.Linear(num_direction_features * d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_direction)
        )
        
        self.head_distance = nn.Sequential(
            nn.Linear(num_distance_features * d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_distance)
        )

    def forward(self, x_dir, x_dist):
        # direction
        x_dir = x_dir.unsqueeze(-1)
        x_dir = self.dir_embedding(x_dir)
        x_dir = self.dir_encoder(x_dir)
        x_dir = x_dir.flatten(start_dim=1)
        dir_output = self.head_direction(x_dir)

        # distance
        x_dist = x_dist.unsqueeze(-1)
        x_dist = self.dist_embedding(x_dist)
        x_dist = self.dist_encoder(x_dist)
        x_dist = x_dist.flatten(start_dim=1)
        dist_output = self.head_distance(x_dist)
        
        return dir_output, dist_output

# === Entraînement ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DualHeadTransformer(
    num_direction_features=X_dir_train.shape[1],
    num_distance_features=X_dist_train.shape[1],
    num_direction=len(direction_encoder.classes_),  
    num_distance=len(distance_encoder.classes_)     
).to(device)

criterion_dir = nn.CrossEntropyLoss()
criterion_dist = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=3)

epochs = 50
train_losses, val_losses = [], []
dir_train_accs, dir_val_accs = [], []
dist_train_accs, dist_val_accs = [], []

combined_train_ds = TensorDataset(X_dir_train, X_dist_train, y_dir_train, y_dist_train)
combined_val_ds = TensorDataset(X_dir_val, X_dist_val, y_dir_val, y_dist_val)
combined_train_loader = DataLoader(combined_train_ds, batch_size=32, shuffle=True)
combined_val_loader = DataLoader(combined_val_ds, batch_size=32)

for epoch in range(epochs):
    model.train()
    total_loss = 0
    dir_correct, dist_correct = 0, 0
    total_samples = 0
    
    for X_dir, X_dist, y_dir, y_dist in combined_train_loader:
        X_dir, X_dist = X_dir.to(device), X_dist.to(device)
        y_dir, y_dist = y_dir.to(device), y_dist.to(device)
        
        optimizer.zero_grad()
        pred_dir, pred_dist = model(X_dir, X_dist)
        
        loss_dir = criterion_dir(pred_dir, y_dir)
        loss_dist = criterion_dist(pred_dist, y_dist)
        loss = loss_dir + loss_dist
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * X_dir.size(0)
        
        dir_correct += (pred_dir.argmax(1) == y_dir).sum().item()
        dist_correct += (pred_dist.argmax(1) == y_dist).sum().item()
        total_samples += X_dir.size(0)
    
    train_losses.append(total_loss / total_samples)
    dir_train_accs.append(dir_correct / total_samples)
    dist_train_accs.append(dist_correct / total_samples)

    model.eval()
    val_loss = 0
    dir_correct, dist_correct = 0, 0
    pred_dirs, pred_dists, true_dirs, true_dists = [], [], [], []
    total_val_samples = 0
    
    with torch.no_grad():
        for X_dir, X_dist, y_dir, y_dist in combined_val_loader:
            X_dir, X_dist = X_dir.to(device), X_dist.to(device)
            y_dir, y_dist = y_dir.to(device), y_dist.to(device)
            
            pred_dir, pred_dist = model(X_dir, X_dist)
            
            loss_dir = criterion_dir(pred_dir, y_dir)
            loss_dist = criterion_dist(pred_dist, y_dist)
            loss = loss_dir + loss_dist
            
            val_loss += loss.item() * X_dir.size(0)
            
            pred_dirs.extend(pred_dir.argmax(1).cpu().numpy())
            pred_dists.extend(pred_dist.argmax(1).cpu().numpy())
            true_dirs.extend(y_dir.cpu().numpy())
            true_dists.extend(y_dist.cpu().numpy())
            
            dir_correct += (pred_dir.argmax(1) == y_dir).sum().item()
            dist_correct += (pred_dist.argmax(1) == y_dist).sum().item()
            total_val_samples += X_dir.size(0)
    
    val_losses.append(val_loss / total_val_samples)
    dir_val_accs.append(dir_correct / total_val_samples)
    dist_val_accs.append(dist_correct / total_val_samples)
    
    scheduler.step(val_loss)
    
    print(f"Epoch {epoch+1:02d} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f} | "
          f"Dir Train: {dir_train_accs[-1]:.4f} | Dir Val: {dir_val_accs[-1]:.4f} | "
          f"Dist Train: {dist_train_accs[-1]:.4f} | Dist Val: {dist_val_accs[-1]:.4f}")

# === VISUALISATION DES RÉSULTATS ===

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curves")
plt.legend()
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(dir_train_accs, label="Direction Train")
plt.plot(dir_val_accs, label="Direction Val")
plt.plot(dist_train_accs, label="Distance Train")
plt.plot(dist_val_accs, label="Distance Val")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Curves")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

cm_dir = confusion_matrix(true_dirs, pred_dirs)
sns.heatmap(cm_dir, annot=True, fmt="d", cmap="Blues",
            xticklabels=direction_encoder.classes_, yticklabels=direction_encoder.classes_,
            ax=ax1)
ax1.set_title("Confusion Matrix – Direction")
ax1.set_xlabel("Predicted")
ax1.set_ylabel("True")

cm_dist = confusion_matrix(true_dists, pred_dists)
sns.heatmap(cm_dist, annot=True, fmt="d", cmap="Oranges",
            xticklabels=distance_encoder.classes_, yticklabels=distance_encoder.classes_,
            ax=ax2)
ax2.set_title("Confusion Matrix – Distance")
ax2.set_xlabel("Predicted")
ax2.set_ylabel("True")

plt.tight_layout()
plt.show()

print("\n=== Direction Report ===")
print(classification_report(true_dirs, pred_dirs, target_names=direction_encoder.classes_))

print("\n=== Distance Report ===")
print(classification_report(true_dists, pred_dists, target_names=distance_encoder.classes_))

print(f"\nFinal Accuracy – Direction: {accuracy_score(true_dirs, pred_dirs):.4f}")
print(f"Final Accuracy – Distance:  {accuracy_score(true_dists, pred_dists):.4f}")

