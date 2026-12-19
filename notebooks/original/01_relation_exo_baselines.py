# Notebook Kaggle d'origine : kaggle.com/code/almanoff/... (version 233044866)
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



root_path = "/kaggle/input/egoexo/EgoExo/" 
image_path = os.path.join(root_path, "images")
depth_path = os.path.join(root_path, "depthmaps")
mask_path = os.path.join(root_path, "masks")
annotations_path = os.path.join(root_path, "egoexo_annotations.json")

with open(annotations_path, "r") as f:
    annotations = json.load(f)

# %% [1] code
image_id = list(annotations.keys())[51] 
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

# %% [2] code
import os

base_path = "/kaggle/input/egosplit/EgoRelSplit/"
splits = ["train", "val", "test"]

for split in splits:
    split_path = os.path.join(base_path, split)
    print(f"{split}: {len(os.listdir(split_path))} images")

# %% [3] code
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
mask_test_path = "/kaggle/input/egoexo/EgoExo/masks/10005_205677.png" 
visualize_bbox(mask_test_path)

# %% [4] code
import pandas as pd

csv_path = "/kaggle/input/allfeatures/extracted_features.csv"

df = pd.read_csv(csv_path)
print(f"Nombre total de lignes dans le fichier CSV : {len(df)}")
print(df.isnull().sum())
print(df.describe())
print(df.duplicated().sum())

# %% [5] code


# %% [6] code
import pandas as pd
import os
import json

# Load the CSV file
df = pd.read_csv("/kaggle/input/allfeatures/extracted_features.csv")

# Load image sets
train_images = set(os.listdir("/kaggle/input/egosplit/EgoRelSplit/train"))
val_images = set(os.listdir("/kaggle/input/egosplit/EgoRelSplit/val"))
test_images = set(os.listdir("/kaggle/input/egosplit/EgoRelSplit/test"))

# Extract image IDs
train_ids = {int(img.split(".")[0]) for img in train_images}
val_ids = {int(img.split(".")[0]) for img in val_images}
test_ids = {int(img.split(".")[0]) for img in test_images}

# Filter DataFrame based on image IDs
train_df = df[df["image_id"].isin(train_ids)].copy()
val_df = df[df["image_id"].isin(val_ids)].copy()
test_df = df[df["image_id"].isin(test_ids)].copy()

# Load annotations
with open("/kaggle/input/egoexo/EgoExo/egoexo_annotations.json", "r") as f:
    annotations = json.load(f)

# Define function to get relations
def get_relations(img_id):
    img_id = str(img_id)
    rel01 = annotations.get(img_id, {}).get("exo", {}).get("rel01", None)  # A → B
    rel10 = annotations.get(img_id, {}).get("exo", {}).get("rel10", None)  # B → A
    return rel01, rel10

# Extract relations
train_df["relation"] = train_df["image_id"].map(lambda img_id: get_relations(img_id)[0])
val_df["relation"] = val_df["image_id"].map(lambda img_id: get_relations(img_id)[0])
test_df["relation"] = test_df["image_id"].map(lambda img_id: get_relations(img_id)[0])

def augment_with_vertical_flip(df, img_height=320):
    
    flipped_df = df[df['relation'].isin(['next to', 'far'])].copy()
    if len(flipped_df) == 0:
        return df
    
    flipped_df['bbox_center_A_y'] = img_height - flipped_df['bbox_center_A_y']
    flipped_df['bbox_center_B_y'] = img_height - flipped_df['bbox_center_B_y']
    
    flipped_df['orientation_A'] = (360 - flipped_df['orientation_A']) % 360
    flipped_df['orientation_B'] = (360 - flipped_df['orientation_B']) % 360
    
    combined_df = pd.concat([df, flipped_df], ignore_index=True)
        
    return combined_df
    
train_df = augment_with_vertical_flip(train_df)
val_df = augment_with_vertical_flip(val_df)
test_df = augment_with_vertical_flip(test_df)


# %% [7] code
train_df_swapped = train_df.copy()
train_df_swapped["relation"] = train_df["image_id"].map(lambda img_id: get_relations(img_id)[1])

val_df["relation"] = val_df["image_id"].map(lambda img_id: get_relations(img_id)[0])
val_df_swapped = val_df.copy()
val_df_swapped["relation"] = val_df["image_id"].map(lambda img_id: get_relations(img_id)[1])

test_df["relation"] = test_df["image_id"].map(lambda img_id: get_relations(img_id)[0])
test_df_swapped = test_df.copy()
test_df_swapped["relation"] = test_df["image_id"].map(lambda img_id: get_relations(img_id)[1])
# Function to swap object A and B features, including the relation
def swap_objects(df):
    swapped_df = df.copy()
    swapped_df.rename(columns={
        "bbox_center_A_x": "bbox_center_B_x", "bbox_center_B_x": "bbox_center_A_x",
        "bbox_center_A_y": "bbox_center_B_y", "bbox_center_B_y": "bbox_center_A_y",
        "orientation_A": "orientation_B", "orientation_B": "orientation_A",
        "avg_depth_A": "avg_depth_B", "avg_depth_B": "avg_depth_A"
    }, inplace=True)

    swapped_df["relation"] = swapped_df["image_id"].map(lambda img_id: annotations.get(str(img_id), {}).get("exo", {})
                                                           .get("rel10", "❌ Non trouvé"))
    return swapped_df

# Apply swaps to datasets
train_df_swapped = swap_objects(train_df)
val_df_swapped = swap_objects(val_df)
test_df_swapped = swap_objects(test_df)

# Concatenate original and swapped DataFrames
train_df = pd.concat([train_df, train_df_swapped], ignore_index=True)
val_df = pd.concat([val_df, val_df_swapped], ignore_index=True)
test_df = pd.concat([test_df, test_df_swapped], ignore_index=True)
# Verify dataset structure
print(train_df.head())

# %% [8] code
import matplotlib.pyplot as plt
import random
from PIL import Image
import os

# Function to display images with labels for original and swapped dataset
def display_images_comparison(df, swapped_df, annotations, num_samples=5):
    # Ensure that we're sampling from the correct concatenated DataFrame
    full_df = pd.concat([df, swapped_df], ignore_index=True)
    samples = random.sample(range(len(full_df)), num_samples)

    fig, axes = plt.subplots(num_samples, 2, figsize=(15, 15))
    
    for i, idx in enumerate(samples):
        img_id = full_df.iloc[idx]["image_id"]
        
        # Get the paths for both the original and swapped images
        img_path = os.path.join("/kaggle/input/egosplit/EgoRelSplit/train", f"{img_id}.jpg")  # Adjust the path accordingly
        swapped_img_path = os.path.join("/kaggle/input/egosplit/EgoRelSplit/train", f"{img_id}.jpg")  # Adjust for swapped
        
        if not os.path.exists(img_path):
            print(f"⚠ Image not found: {img_path}")
            continue
        
        img = Image.open(img_path)
        swapped_img = Image.open(swapped_img_path)
        
        # Extract relation labels from both original and swapped DataFrames
        true_label = df[df['image_id'] == img_id].iloc[0]["relation"]
        swapped_label = swapped_df[swapped_df['image_id'] == img_id].iloc[0]["relation"]

        # Extract details of obj1 from the annotations for both original and swapped
        img_annotations = annotations.get(str(img_id), {})
        swapped_img_annotations = annotations.get(str(img_id), {})  # Assuming annotations are the same for swapped images
        objects = img_annotations.get("objects", [])
        swapped_objects = swapped_img_annotations.get("objects", [])
        
        obj1_info = None
        swapped_obj1_info = None

        if len(objects) > 0:
            obj1 = objects[0]  # Assuming obj1 is the first object in the list
            obj1_info = f"Mask ID: {obj1['mask_id']}, Label: {obj1.get('label', 'No label')}"
        
        if len(swapped_objects) > 0:
            swapped_obj1 = swapped_objects[0]
            swapped_obj1_info = f"Mask ID: {swapped_obj1['mask_id']}, Label: {swapped_obj1.get('label', 'No label')}"
        
        # Plot the images with the corresponding relation labels
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Original: {true_label}\nObj1: {obj1_info if obj1_info else 'No obj1'}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(swapped_img)
        axes[i, 1].set_title(f"Swapped: {swapped_label}\nObj1: {swapped_obj1_info if swapped_obj1_info else 'No obj1'}")
        axes[i, 1].axis("off")
    
    plt.tight_layout()
    plt.show()

# Display a comparison of original vs swapped images with obj1 info
display_images_comparison(
    df=train_df,  # Original DataFrame
    swapped_df=train_df_swapped,  # Swapped DataFrame
    annotations=annotations,  # Annotations dictionary with object mask info
    num_samples=5  # Number of samples to display
)


# %% [9] code
# Print shapes
print("Shape de X_train :", train_df.shape)  
print("Shape de X_val :", val_df.shape)  
print("Shape de X_test :", test_df.shape)

# %% [10] code

# Function to check if an image has "above" or "under" relations
def has_above_under_relation(img_id):
    """Check if an image has 'above' or 'under' relations in annotations"""
    img_id_str = str(int(img_id))
    
    if img_id_str in annotations and 'exo' in annotations[img_id_str]:
        rel01 = annotations[img_id_str]['exo'].get('rel01', '')
        rel10 = annotations[img_id_str]['exo'].get('rel10', '')
        
        if rel01 in ['above', 'under'] or rel10 in ['above', 'under']:
            return True
    
    return False


# Filter out images with "above" or "under" relations
print("Filtering out images with 'above' or 'under' relations...")

# Create mask for images to keep (not having above/under relations)
train_keep_mask = ~train_df['image_id'].apply(has_above_under_relation)
val_keep_mask = ~val_df['image_id'].apply(has_above_under_relation)
test_keep_mask = ~test_df['image_id'].apply(has_above_under_relation)

# Filter original datasets
train_df = train_df[train_keep_mask]
val_df = val_df[val_keep_mask]
test_df = test_df[test_keep_mask]


# %% [11] code
# Print shapes
print("Shape de X_train :", train_df.shape)  
print("Shape de X_val :", val_df.shape)  
print("Shape de X_test :", test_df.shape)

# %% [12] code
print("Nombre de valeurs manquantes dans relation_AB:")
print("Train :", train_df["relation"].isnull().sum())
print("Val :", val_df["relation"].isnull().sum())
print("Test :", test_df["relation"].isnull().sum())

# %% [13] code
import random

for dataset_name, dataset in zip(["Train", "Val", "Test"], [train_df, val_df, test_df]):
    sample = dataset.sample(5)  
    print(f"\n🔍 Vérification pour {dataset_name} :")
    
    for _, row in sample.iterrows():
        img_id = str(row["image_id"])
        
        if img_id in annotations:
            rel01 = annotations[img_id]["exo"].get("rel01", "❌ Non trouvé")  # A → B
            rel10 = annotations[img_id]["exo"].get("rel10", "❌ Non trouvé")  # B → A
            
            # Determine whether this row corresponds to rel01 or rel10
            if row["relation"] == rel01:
                match_status = "✅ Correspond à rel01 (A → B)"
            elif row["relation"] == rel10:
                match_status = "✅ Correspond à rel10 (B → A)"
            else:
                match_status = "❌ Aucune correspondance"

            print(f"Image {img_id} → CSV: {row['relation']}, JSON: rel01={rel01}, rel10={rel10} → {match_status}")
        
        else:
            print(f"Image {img_id} → ❌ Non trouvé dans annotations")


# %% [14] code
from sklearn.preprocessing import StandardScaler

feature_columns = ["bbox_center_A_x", "bbox_center_A_y", "bbox_center_B_x", "bbox_center_B_y", "dist_AB", "orientation_A", "orientation_B", "avg_depth_A", "avg_depth_B"]
# Identify ResNet feature columns
resnet_columns = [col for col in train_df.columns if col.startswith("resnet_")]

# Combine existing features with ResNet features
all_feature_columns = feature_columns + resnet_columns
# Initialize scaler
scaler = StandardScaler()

# Fit on train data and transform all datasets
X_train = scaler.fit_transform(train_df[all_feature_columns])  
X_val = scaler.transform(val_df[all_feature_columns])  
X_test = scaler.transform(test_df[all_feature_columns])  

# Print shapes
print("Shape de X_train :", X_train.shape)  
print("Shape de X_val :", X_val.shape)  
print("Shape de X_test :", X_test.shape)


# %% [15] code
from sklearn.preprocessing import LabelEncoder

# Initialize LabelEncoder
encoder = LabelEncoder()

# Fit the encoder on all relations (from train, val, and test sets)
print("📌 Fitting LabelEncoder on relation labels...")
encoder.fit(pd.concat([train_df["relation"], val_df["relation"], test_df["relation"]]))

print("✅ Label encoding complete. Unique labels:", encoder.classes_)

# Transform relation labels
y_train = encoder.transform(train_df["relation"])
y_val = encoder.transform(val_df["relation"])
y_test = encoder.transform(test_df["relation"])

# Print samples for verification
print("\n🎯 Encoded relation (Train Sample):", y_train[:10])  # First 10 values
print("🎯 Encoded relation (Val Sample):", y_val[:10])
print("🎯 Encoded relation (Test Sample):", y_test[:10])


# %% [16] code
import torch
from torch.utils.data import TensorDataset, DataLoader

# Assuming X_train, X_val, and X_test are already defined
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

print("Shape of X_train_tensor:", X_train_tensor.shape)
print("Shape of y_train_tensor:", y_train_tensor.shape)


# %% [17] code
from torch.utils.data import DataLoader, TensorDataset
import torch

# Print dataset sizes
print("Taille du fichier original :", len(df))
print("Taille du train set :", len(train_df))
print("Taille du val set :", len(val_df))
print("Taille du test set :", len(test_df))
print("Total train + val + test :", len(train_df) + len(val_df) + len(test_df))

# Create sets for image_ids
train_ids = set(train_df["image_id"])
val_ids = set(val_df["image_id"])
test_ids = set(test_df["image_id"])

# Find overlaps between sets
overlap_train_val = train_ids.intersection(val_ids)
overlap_train_test = train_ids.intersection(test_ids)
overlap_val_test = val_ids.intersection(test_ids)

# Print overlap statistics
print("Nombre d'images en double entre train et val :", len(overlap_train_val))
print("Nombre d'images en double entre train et test :", len(overlap_train_test))
print("Nombre d'images en double entre val et test :", len(overlap_val_test))

# Print columns of each set
print("Colonnes du train :", train_df.columns.tolist())
print("Colonnes du val :", val_df.columns.tolist())
print("Colonnes du test :", test_df.columns.tolist())

# Create TensorDataset for all relations
train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))

# Create DataLoader for all datasets
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print("✅ DataLoader for train, val, and test datasets created successfully.")


# %% [18] code
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Initialize and train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)  # Increased estimators, parallel processing
rf_model.fit(X_train, y_train)

# Predictions on validation set
y_val_pred = rf_model.predict(X_val)

# Calculate and display validation accuracy
val_accuracy = accuracy_score(y_val, y_val_pred)
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")

# Print detailed classification report
print("\n📊 Classification Report:")
print(classification_report(y_val, y_val_pred, zero_division=0))

# Feature importance visualization
importances = rf_model.feature_importances_
sorted_indices = np.argsort(importances)[::-1]

# Plot feature importances
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.title("Feature Importance in RandomForest")
plt.bar(range(len(importances)), importances[sorted_indices], align="center")
plt.xlabel("Feature Index")
plt.ylabel("Importance Score")
plt.show()



# %% [19] code
import matplotlib.pyplot as plt
import pandas as pd

# Get feature importances
feature_importances = rf_model.feature_importances_

# Create DataFrame and sort by importance
features_df = pd.DataFrame({"Feature": feature_columns, "Importance": feature_importances})
top_10_features = features_df.sort_values(by="Importance", ascending=False).head(10)  # Get top 10 features

# Plot the top 10 features
plt.figure(figsize=(8, 5))
plt.barh(top_10_features["Feature"], top_10_features["Importance"], color="royalblue")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Features les plus importants")
plt.gca().invert_yaxis()  # Reverse the y-axis for better readability
plt.show()

# Print the top 10 features
print("🔥 Top 10 features les plus importants :")
print(top_10_features.to_string(index=False))


# %% [20] markdown
# APPRENTISSAGE DU MLP 
## Ici en entrée on a les features suivantes : 
- bbox_center_A_x
- bbox_center_A_y
- bbox_center_B_x
- bbox_center_B_y
- dist (euclidienne)
- orientation_A
- orientation_B
- avg_depth_A
- avg_depth_B (moyenne des valeurs des pixels de l'objet B sur la depth map)
- Les Features Resnet18

# %% [21] code
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# MLP architecture
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, embedding_dim=128, dropout_rate=0.5):
        super(MLP, self).__init__()

        # First block
        self.fc1 = nn.Linear(input_dim, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Second block
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Third block
        self.fc3 = nn.Linear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # Embedding layer
        self.fc4 = nn.Linear(256, embedding_dim)
        self.bn4 = nn.BatchNorm1d(embedding_dim)
        
        # Classification layer (optional, depending on whether you need classification output)
        self.fc5 = nn.Linear(embedding_dim, output_dim)
    
    def forward(self, x):
        # If input is a tuple (from multimodal dataloader), concatenate or use first element
        if isinstance(x, tuple):
            if len(x) == 5:  # For the complete multimodal case with 5 inputs
                # Concatenate all inputs
                x = torch.cat([x[0], x[1], x[2], x[3], x[4]], dim=1)
            else:
                # Just use the first element and print a warning
                print("Warning: Input is a tuple but doesn't have 5 elements. Using first element.")
                x = x[0]
        
        # Block 1
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        
        # Block 2
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        
        # Block 3
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        
        # Embedding (normalized)
        embedding = F.relu(self.bn4(self.fc4(x)))
        embedding_normalized = F.normalize(embedding, p=2, dim=1)  # L2 normalization
        
        # Classification output
        logits = self.fc5(embedding_normalized)
        
        return logits, embedding_normalized

# Triplet Loss implementation
class TripletLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin
        
    def forward(self, anchor, positive, negative):
        """
        Args:
            anchor: embeddings for anchor samples, shape [batch_size, embedding_dim]
            positive: embeddings for positive samples, shape [batch_size, embedding_dim]
            negative: embeddings for negative samples, shape [batch_size, embedding_dim]
        Returns:
            triplet_loss: scalar tensor containing the triplet loss
        """
        distance_pos = torch.sum((anchor - positive) ** 2, dim=1)  # squared distances
        distance_neg = torch.sum((anchor - negative) ** 2, dim=1)  # squared distances
        
        # Compute triplet loss with margin
        losses = F.relu(distance_pos - distance_neg + self.margin)
        
        # Return mean triplet loss
        return torch.mean(losses)

# Function to create triplets from a batch
def create_triplets(embeddings, labels):
    """
    Create triplets from a batch of embeddings and labels.
    
    Args:
        embeddings: tensor of shape [batch_size, embedding_dim]
        labels: tensor of shape [batch_size]
        
    Returns:
        anchors, positives, negatives: tensors of shape [n_triplets, embedding_dim]
    """
    anchors, positives, negatives = [], [], []
    
    # Group embeddings by label
    label_to_indices = {}
    for i, label in enumerate(labels):
        label_item = label.item()
        if label_item not in label_to_indices:
            label_to_indices[label_item] = []
        label_to_indices[label_item].append(i)
    
    # For each label with at least 2 examples
    for label, indices in label_to_indices.items():
        if len(indices) < 2:
            continue
            
        # For each example in this label
        for i in indices:
            # Pick another example from same label (positive)
            positive_indices = [idx for idx in indices if idx != i]
            if not positive_indices:
                continue
                
            p_idx = np.random.choice(positive_indices)
            
            # Pick an example from any other label (negative)
            negative_labels = [l for l in label_to_indices.keys() if l != label]
            if not negative_labels:
                continue
                
            n_label = np.random.choice(negative_labels)
            n_idx = np.random.choice(label_to_indices[n_label])
            
            # Add the triplet
            anchors.append(embeddings[i])
            positives.append(embeddings[p_idx])
            negatives.append(embeddings[n_idx])
    
    if not anchors:  # No triplets could be formed
        return None, None, None
        
    return torch.stack(anchors), torch.stack(positives), torch.stack(negatives)

# Training function with triplet loss
def train_with_triplet_loss(model, train_loader, val_loader, optimizer, scheduler, 
                           criterion_cls, criterion_triplet, num_epochs, patience=15):
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_loss = float('inf')
    best_model = None
    epochs_no_improve = 0
    best_val_acc = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0
        running_triplet_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            
            # Forward pass
            logits, embeddings = model(inputs)
            
            # Classification loss
            cls_loss = criterion_cls(logits, labels)
            
            # Create triplets
            anchors, positives, negatives = create_triplets(embeddings, labels)
            
            # Compute total loss
            if anchors is not None:
                triplet_loss = criterion_triplet(anchors, positives, negatives)
                loss = cls_loss + triplet_loss
                running_triplet_loss += triplet_loss.item() * inputs.size(0)
            else:
                loss = cls_loss
                triplet_loss = torch.tensor(0.0)
                
            # Backward and optimize
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_cls_loss += cls_loss.item() * inputs.size(0)
            
            # Calculate accuracy
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_loss = running_loss / len(train_loader.dataset)
        train_cls_loss = running_cls_loss / len(train_loader.dataset)
        train_triplet_loss = running_triplet_loss / len(train_loader.dataset)
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validation phase
        model.eval()
        running_loss = 0.0
        running_cls_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                logits, embeddings = model(inputs)
                cls_loss = criterion_cls(logits, labels)
                
                running_loss += cls_loss.item() * inputs.size(0)
                running_cls_loss += cls_loss.item() * inputs.size(0)
                
                # Calculate accuracy
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss = running_loss / len(val_loader.dataset)
        val_cls_loss = running_cls_loss / len(val_loader.dataset)
        val_acc = correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Step the scheduler
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}, "
              f"Train Loss: {train_loss:.4f} (Cls: {train_cls_loss:.4f}, Triplet: {train_triplet_loss:.4f}), "
              f"Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model (based on validation accuracy)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_model = model.state_dict().copy()
            epochs_no_improve = 0
            print(f"✅ New best model! Val Acc: {val_acc:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve == patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    # Load best model
    if best_model is not None:
        model.load_state_dict(best_model)
        print(f"Loaded best model with validation accuracy: {best_val_acc:.4f}")
    
    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(range(1, len(train_losses)+1), train_losses, label='Train Loss')
    ax1.plot(range(1, len(val_losses)+1), val_losses, label='Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.set_title('Training and Validation Loss')
    
    # Accuracy plot
    ax2.plot(range(1, len(train_accs)+1), train_accs, label='Train Accuracy')
    ax2.plot(range(1, len(val_accs)+1), val_accs, label='Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.set_title('Training and Validation Accuracy')
    
    plt.tight_layout()
    plt.show()

# Modified evaluate_model function
def evaluate_model(model, val_loader, encoder):
    # Evaluate on validation set
    model.eval()
    val_pred, val_true = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            logits, _ = model(inputs)
            _, preds = torch.max(logits, 1)
            val_pred.extend(preds.cpu().numpy())
            val_true.extend(labels.cpu().numpy())

    val_accuracy = accuracy_score(val_true, val_pred)
    print(f"Validation Accuracy: {val_accuracy:.4f}")


    # Confusion matrix for validation set - raw counts
    cm = confusion_matrix(val_true, val_pred, labels=range(len(encoder.classes_)))
    cm_df = pd.DataFrame(cm, index=encoder.classes_, columns=encoder.classes_)

    plt.figure(figsize=(12, 9))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Validation Confusion Matrix (Raw Counts)')
    plt.tight_layout()
    plt.show()

    # Normalized confusion matrix (by row - each row sums to 1)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)  # Replace NaN with 0
    cm_norm_df = pd.DataFrame(cm_normalized, index=encoder.classes_, columns=encoder.classes_)

    plt.figure(figsize=(12, 9))
    sns.heatmap(cm_norm_df, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, cbar=True)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Validation Confusion Matrix (Normalized by Row)')
    plt.tight_layout()
    plt.show()

    return val_accuracy

# Main training code
# Determine input dimensions
sample_batch, _ = next(iter(train_loader))
print(f"Sample batch type: {type(sample_batch)}")
if isinstance(sample_batch, tuple):
    print(f"Sample batch has {len(sample_batch)} elements")
    total_dim = sum(x.shape[1] for x in sample_batch)
    print(f"Total dimension after concatenation: {total_dim}")
    input_dim = total_dim
else:
    input_dim = sample_batch.shape[1]

print(f"Using input dimension: {input_dim}")
output_dim = len(encoder.classes_)
embedding_dim = 128  # Size of embedding space for triplet loss

# Initialize model with correct dimensions
model = MLP(input_dim, output_dim, embedding_dim=embedding_dim)

# Calculate class weights
class_counts = np.bincount(y_train)
class_weights = 1.0 / class_counts
class_weights = class_weights / np.sum(class_weights) * len(class_weights)
class_weights = torch.tensor(class_weights, dtype=torch.float32)

print(f"Classes: {encoder.classes_}")
print(f"Class distribution: {class_counts}")
print(f"Class weights: {class_weights}")

# Define loss functions
criterion_cls = nn.CrossEntropyLoss(weight=class_weights)
criterion_triplet = TripletLoss(margin=1.0)

# Optimizer and scheduler
optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.2, patience=3, verbose=True)

# Train with triplet loss
print("Training model with triplet loss...")
num_epochs = 100
train_with_triplet_loss(model, train_loader, val_loader, optimizer, scheduler, 
                       criterion_cls, criterion_triplet, num_epochs, patience=10)

# Save the trained model
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'relation_mapping': encoder.classes_,
    'embedding_dim': embedding_dim
}, "relation_classifier_triplet_model.pth")

# Evaluate the model
print("\nEvaluating model on validation and test sets:")
val_acc = evaluate_model(model, val_loader, encoder)

# Visualize embeddings (optional)
def plot_embeddings(model, loader, encoder, n_samples=1000):
    """Plot embeddings in 2D using PCA or t-SNE"""
    from sklearn.manifold import TSNE
    
    model.eval()
    embeddings = []
    labels = []
    
    with torch.no_grad():
        for inputs, y in loader:
            _, batch_embeddings = model(inputs)
            embeddings.append(batch_embeddings)
            labels.append(y)
    
    embeddings = torch.cat(embeddings, dim=0).cpu().numpy()
    labels = torch.cat(labels, dim=0).cpu().numpy()
    
    # Sample if too many points
    if len(embeddings) > n_samples:
        indices = np.random.choice(len(embeddings), n_samples, replace=False)
        embeddings = embeddings[indices]
        labels = labels[indices]
    
    # Reduce to 2D for visualization
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Plot
    plt.figure(figsize=(12, 10))
    
    # Color each class separately
    for i, class_name in enumerate(encoder.classes_):
        mask = labels == i
        plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                   alpha=0.6, label=class_name)
    
    plt.title("t-SNE visualization of embeddings")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

# Uncomment to visualize embeddings
plot_embeddings(model, val_loader, encoder)

# %% [22] code
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.manifold import TSNE

# MLP architecture avec embedding normalisé
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, embedding_dim=256, dropout_rate=0.5):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        self.fc4 = nn.Linear(256, embedding_dim)
        self.bn4 = nn.BatchNorm1d(embedding_dim)
        
        self.fc5 = nn.Linear(embedding_dim, output_dim)
    
    def forward(self, x):
        if isinstance(x, tuple):
            if len(x) == 5:
                x = torch.cat([x[0], x[1], x[2], x[3], x[4]], dim=1)
            else:
                x = x[0]
        
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        
        embedding = F.relu(self.bn4(self.fc4(x)))
        embedding_normalized = F.normalize(embedding, p=2, dim=1)
        
        logits = self.fc5(embedding_normalized)
        
        return logits, embedding_normalized

# Triplet loss adaptée pour le problème "next"
class NextFocusedTripletLoss(nn.Module):
    def __init__(self, margin=1.0, next_margin=2.0, encoder=None):
        super(NextFocusedTripletLoss, self).__init__()
        self.margin = margin
        self.next_margin = next_margin
        self.encoder = encoder
        if encoder is not None:
            self.next_idx = np.where(encoder.classes_ == "next")[0][0]
        else:
            self.next_idx = None
        
    def forward(self, anchor, positive, negative, anchor_labels=None):
        """
        Calcule la perte de triplet avec une marge adaptative
        
        Args:
            anchor: embeddings des échantillons d'ancre
            positive: embeddings des échantillons positifs
            negative: embeddings des échantillons négatifs
            anchor_labels: étiquettes des échantillons d'ancre (si disponibles)
        """
        distance_pos = torch.sum((anchor - positive) ** 2, dim=1)
        distance_neg = torch.sum((anchor - negative) ** 2, dim=1)
        
        # Marge fixe par défaut
        margins = torch.ones_like(distance_pos) * self.margin
        
        # Si les labels sont fournis et que next_idx est défini
        # Note: anchor_labels peut être None ou avoir une taille différente
        if anchor_labels is not None and self.next_idx is not None:
            # Assurez-vous que anchor_labels est de la même taille que margins
            if len(anchor_labels) == len(margins):
                # Augmenter la marge pour les triplets où l'ancre est "next"
                next_mask = (anchor_labels == self.next_idx)
                margins[next_mask] = self.next_margin
        
        losses = F.relu(distance_pos - distance_neg + margins)
        return torch.mean(losses)

# Fonction pour créer des triplets ciblés avec les labels de l'ancre
# Fonction pour créer des triplets ciblés avec les labels de l'ancre
def create_focused_triplets(embeddings, labels, encoder):
    next_idx = np.where(encoder.classes_ == "next")[0][0]
    next_indices = np.where(labels.cpu() == next_idx)[0]
    other_indices = np.where(labels.cpu() != next_idx)[0]
    
    anchors, positives, negatives = [], [], []
    anchor_labels = []  # Stocker les labels des ancres
    
    # Vérifier si nous avons des exemples "next" dans ce batch
    has_next = len(next_indices) > 0
    
    # 1. Créer plus de triplets pour "next" comme ancre (si présent)
    if has_next:
        for i in next_indices:
            pos_indices = [idx for idx in next_indices if idx != i]
            if not pos_indices:
                continue
                
            p_idx = np.random.choice(pos_indices)
            
            # Générer plusieurs triplets pour chaque paire (next-ancre, next-positif)
            for _ in range(3):  # Créer 3 fois plus de triplets pour "next"
                n_idx = np.random.choice(other_indices)
                
                anchors.append(embeddings[i])
                positives.append(embeddings[p_idx])
                negatives.append(embeddings[n_idx])
                anchor_labels.append(labels[i])  # Ajouter le label de l'ancre
    
    # 2. Créer des triplets avec "next" comme négatif (si présent)
    if has_next:
        for i in other_indices:
            label = labels[i].item()
            same_class_indices = [idx for idx in other_indices if labels[idx].item() == label and idx != i]
            if not same_class_indices:
                continue
                
            p_idx = np.random.choice(same_class_indices)
            n_idx = np.random.choice(next_indices)
            
            anchors.append(embeddings[i])
            positives.append(embeddings[p_idx])
            negatives.append(embeddings[n_idx])
            anchor_labels.append(labels[i])  # Ajouter le label de l'ancre
    
    # 3. Ajouter des triplets standards pour tous les exemples
    label_to_indices = {}
    for i, label in enumerate(labels):
        label_item = label.item()
        if label_item not in label_to_indices:
            label_to_indices[label_item] = []
        label_to_indices[label_item].append(i)
    
    for label, indices in label_to_indices.items():
        if len(indices) < 2:  # Besoin d'au moins 2 exemples de la classe
            continue
            
        # Limiter le nombre de triplets par classe pour éviter le déséquilibre
        for i in indices[:3]:
            positive_indices = [idx for idx in indices if idx != i]
            if not positive_indices:
                continue
                
            p_idx = np.random.choice(positive_indices)
            
            # Créer un négatif de toute autre classe
            negative_labels = [l for l in label_to_indices.keys() if l != label]
            if not negative_labels:
                continue
                
            n_label = np.random.choice(negative_labels)
            n_idx = np.random.choice(label_to_indices[n_label])
            
            anchors.append(embeddings[i])
            positives.append(embeddings[p_idx])
            negatives.append(embeddings[n_idx])
            anchor_labels.append(labels[i])
    
    if not anchors:
        return None, None, None, None
        
    return torch.stack(anchors), torch.stack(positives), torch.stack(negatives), torch.stack(anchor_labels)
# Fonction d'entrainement corrigée
def train_model(model, train_loader, val_loader, optimizer, scheduler, 
               criterion_cls, criterion_triplet, encoder, num_epochs=100, patience=10):
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0
    best_model = None
    epochs_no_improve = 0
    next_idx = np.where(encoder.classes_ == "next")[0][0]
    
    for epoch in range(num_epochs):
        # Phase d'entrainement
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0
        running_triplet_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            
            logits, embeddings = model(inputs)
            cls_loss = criterion_cls(logits, labels)
            
            # Utiliser les triplets ciblés pour "next"
            anchors, positives, negatives, anchor_labels = create_focused_triplets(embeddings, labels, encoder)
            
                        # Dans train_model:
            # Utiliser les triplets ciblés pour "next"
            triplet_result = create_focused_triplets(embeddings, labels, encoder)
            
            if triplet_result[0] is not None:
                anchors, positives, negatives, anchor_labels = triplet_result
                # Passer les labels des ancres à la fonction de perte de triplet
                triplet_loss = criterion_triplet(anchors, positives, negatives, anchor_labels)
                # Augmenter le poids de la perte de triplet pour améliorer la séparation
                loss = cls_loss + 1.5 * triplet_loss
                running_triplet_loss += triplet_loss.item() * inputs.size(0)
            else:
                loss = cls_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_cls_loss += cls_loss.item() * inputs.size(0)
            
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Phase de validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        next_correct = 0
        next_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                logits, _ = model(inputs)
                loss = criterion_cls(logits, labels)
                val_loss += loss.item() * inputs.size(0)
                
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Suivi spécifique pour "next"
                next_mask = (labels == next_idx)
                next_total += next_mask.sum().item()
                next_correct += ((predicted == labels) & next_mask).sum().item()
        
        val_loss = val_loss / len(val_loader.dataset)
        val_acc = correct / total
        next_acc = next_correct / next_total if next_total > 0 else 0
        
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Mise à jour du scheduler
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}, "
              f"Train: {train_acc:.4f}, Val: {val_acc:.4f}, Next-Val: {next_acc:.4f}, "
              f"Loss: {train_loss:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model.state_dict().copy()
            epochs_no_improve = 0
            print(f"✅ New best model! Val Acc: {val_acc:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve == patience:
                print(f"Early stopping after {epoch+1} epochs")
                break
    
    # Charger le meilleur modèle
    if best_model is not None:
        model.load_state_dict(best_model)
        print(f"Loaded best model with validation accuracy: {best_val_acc:.4f}")
    
    # Tracer les courbes d'apprentissage
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.title('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.legend()
    plt.title('Accuracy')
    
    plt.tight_layout()
    plt.show()
    
    return model

# Visualisation des embeddings
def plot_embeddings(model, loader, encoder):
    model.eval()
    embeddings = []
    labels = []
    
    with torch.no_grad():
        for inputs, y in loader:
            _, batch_embeddings = model(inputs)
            embeddings.append(batch_embeddings)
            labels.append(y)
    
    embeddings = torch.cat(embeddings, dim=0).cpu().numpy()
    labels = torch.cat(labels, dim=0).cpu().numpy()
    
    # Réduction à 2D avec t-SNE
    print("Computing t-SNE projection...")
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Créer une palette de couleurs distinctes
    plt.figure(figsize=(14, 10))
    
    # Tracer chaque classe séparément
    for i, class_name in enumerate(encoder.classes_):
        mask = labels == i
        plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                   alpha=0.7, s=50, label=class_name)
    
    plt.title("t-SNE visualization of embeddings")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

# Entrainement du modèle
# Déterminer la dimension d'entrée
sample_batch, _ = next(iter(train_loader))
if isinstance(sample_batch, tuple):
    input_dim = sum(x.shape[1] for x in sample_batch)
else:
    input_dim = sample_batch.shape[1]

print(f"Input dimension: {input_dim}")
output_dim = len(encoder.classes_)
embedding_dim = 256  # Dimension d'embedding augmentée

# Initialiser le modèle
model = MLP(input_dim, output_dim, embedding_dim=embedding_dim)

# Calculer les poids des classes
class_counts = np.bincount(y_train)
# Augmenter le poids de "next" pour pénaliser les faux positifs
next_idx = np.where(encoder.classes_ == "next")[0][0]
weights = 1.0 / class_counts
weights[next_idx] *= 0.5  # Réduire le poids de "next" pour diminuer les faux positifs
weights = weights / np.sum(weights) * len(weights)
class_weights = torch.tensor(weights, dtype=torch.float32)

print(f"Classes: {encoder.classes_}")
print(f"Class distribution: {class_counts}")
print(f"Class weights: {class_weights}")

# Définir les critères avec focus sur "next"
criterion_cls = nn.CrossEntropyLoss(weight=class_weights)
criterion_triplet = NextFocusedTripletLoss(margin=1.0, next_margin=2.0, encoder=encoder)

# Optimiseur et scheduler
optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.2, patience=3)

# Entrainement du modèle
print("Training model with focused triplet loss...")
model = train_model(model, train_loader, val_loader, optimizer, scheduler, 
                  criterion_cls, criterion_triplet, encoder, num_epochs=50)

# Sauvegarder le modèle
torch.save({
    'model_state_dict': model.state_dict(),
    'relation_mapping': encoder.classes_,
    'embedding_dim': embedding_dim
}, "relation_classifier_next_focused.pth")

# Visualiser les embeddings
print("\nVisualizing embeddings...")
plot_embeddings(model, val_loader, encoder)


# Évaluer le modèle sur l'ensemble de test
model.eval()
val_pred, val_true = [], []
with torch.no_grad():
    for inputs, labels in val_loader:
        logits, _ = model(inputs)
        _, preds = torch.max(logits, 1)
        val_pred.extend(preds.cpu().numpy())
        val_true.extend(labels.cpu().numpy())

cm_test = confusion_matrix(val_true, val_pred, labels=range(len(encoder.classes_)))
cm_test_norm = cm_test.astype('float') / cm_test.sum(axis=1)[:, np.newaxis]
cm_test_norm = np.nan_to_num(cm_test_norm)

plt.figure(figsize=(10, 8))
sns.heatmap(pd.DataFrame(cm_test_norm, index=encoder.classes_, columns=encoder.classes_), 
           annot=True, fmt='.2f', cmap='Blues')
plt.title('Test Confusion Matrix (Normalized)')
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.show()

# %% [23] code
def analyze_confusion(model, loader, encoder):
    next_idx = np.where(encoder.classes_ == "next")[0][0]
    
    # Collecter les prédictions et les vraies étiquettes
    all_preds = []
    all_labels = []
    all_embeddings = []
    
    model.eval()
    with torch.no_grad():
        for inputs, labels in loader:
            logits, embeddings = model(inputs)
            _, preds = torch.max(logits, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_embeddings.append(embeddings.cpu().numpy())
    
    # Convertir en arrays numpy
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_embeddings = np.concatenate(all_embeddings, axis=0)
    
    # Analyser les confusions impliquant "next"
    next_true_indices = np.where(all_labels == next_idx)[0]
    next_false_indices = np.where((all_preds == next_idx) & (all_labels != next_idx))[0]
    
    # Visualiser les embeddings des confusions
    plt.figure(figsize=(14, 7))
    
    # Tracer les embeddings réduits avec t-SNE
    from sklearn.manifold import TSNE
    reduced_embeddings = TSNE(n_components=2).fit_transform(all_embeddings)
    
    # Tracer tous les points en gris clair
    plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], 
                c='lightgray', alpha=0.3, label='Autres points')
    
    # Mettre en évidence les points "next" correctement classés
    correct_next = np.where((all_preds == next_idx) & (all_labels == next_idx))[0]
    plt.scatter(reduced_embeddings[correct_next, 0], reduced_embeddings[correct_next, 1], 
                c='green', marker='o', label='"next" correct')
    
    # Mettre en évidence les erreurs
    plt.scatter(reduced_embeddings[next_false_indices, 0], reduced_embeddings[next_false_indices, 1], 
                c='red', marker='x', label='Faux "next"')
    
    plt.title('Analyse des confusions avec la relation "next"')
    plt.legend()
    plt.show()
    
    # Afficher les statistiques de confusion
    print(f"Nombre total d'exemples 'next': {len(next_true_indices)}")
    print(f"Nombre d'exemples incorrectement classés comme 'next': {len(next_false_indices)}")
    
    # Analyser avec quelles autres classes "next" se confond le plus
    if len(next_false_indices) > 0:
        confused_labels = all_labels[next_false_indices]
        confusion_counts = {encoder.classes_[i]: np.sum(confused_labels == i) 
                           for i in range(len(encoder.classes_)) if i != next_idx}
        
        print("\nConfusion de 'next' avec d'autres classes:")
        for cls, count in sorted(confusion_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  - {cls}: {count} exemples")

analyze_confusion(model, val_loader, encoder)

# %% [24] markdown
RESNET

# %% [25] code
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
import os
import pandas as pd

# Load Pretrained ResNet Model (without classification layer)
print("📌 Loading ResNet18 model...")
resnet = models.resnet18(pretrained=True)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1])  # Remove last FC layer
resnet.eval()  # Set model to evaluation mode
print("✅ ResNet model loaded and ready for feature extraction.")

# Image transformation (ResNet expects images to be normalized in a specific way)
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize to match ResNet input size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Function to extract features from an image
def extract_resnet_features(image_path):
    try:
        image = Image.open(image_path).convert("RGB")  # Load image
        image = transform(image).unsqueeze(0)  # Apply transformations and add batch dimension

        with torch.no_grad():
            features = resnet(image)  # Forward pass

        return features.squeeze().numpy()  # Remove unnecessary dimensions
    except Exception as e:
        print(f"❌ Error processing {image_path}: {e}")
        return np.zeros(2048)  # Return zero vector in case of failure

# Function to get features for all images in a dataset
def get_resnet_features_for_dataset(df, image_folder):
    print(f"\n📌 Extracting ResNet features for dataset ({len(df)} images) in {image_folder}...")
    resnet_features = []
    
    for idx, img_id in enumerate(df["image_id"]):
        img_path = os.path.join(image_folder, f"{img_id}.jpg")  # Adjust if different format
        if idx % 100 == 0:  # Print every 100 images
            print(f"🔄 Processing {idx}/{len(df)}: {img_path}")
        
        if os.path.exists(img_path):
            features = extract_resnet_features(img_path)
        else:
            print(f"⚠️ Missing image: {img_path}")
            features = np.zeros(2048)  # Use zero vector if image not found
            
        resnet_features.append(features)
    
    print("✅ ResNet feature extraction completed.")
    return np.array(resnet_features)

# Extract ResNet features for each dataset
train_resnet_features = get_resnet_features_for_dataset(train_df, "/kaggle/input/egosplit/EgoRelSplit/train")
val_resnet_features = get_resnet_features_for_dataset(val_df, "/kaggle/input/egosplit/EgoRelSplit/val")
test_resnet_features = get_resnet_features_for_dataset(test_df, "/kaggle/input/egosplit/EgoRelSplit/test")

# Convert to DataFrame and merge with existing features
print("\n📌 Merging ResNet features with structured dataset...")

train_resnet_df = pd.DataFrame(train_resnet_features, columns=[f"resnet_{i}" for i in range(512)])
val_resnet_df = pd.DataFrame(val_resnet_features, columns=[f"resnet_{i}" for i in range(512)])
test_resnet_df = pd.DataFrame(test_resnet_features, columns=[f"resnet_{i}" for i in range(512)])

train_df = pd.concat([train_df.reset_index(drop=True), train_resnet_df], axis=1)
val_df = pd.concat([val_df.reset_index(drop=True), val_resnet_df], axis=1)
test_df = pd.concat([test_df.reset_index(drop=True), test_resnet_df], axis=1)

print("✅ Feature merging complete.")
print("📊 Final dataset shapes:")
print("Train:", train_df.shape, "Val:", val_df.shape, "Test:", test_df.shape)


# %% [26] code
from sklearn.preprocessing import LabelEncoder

# Encode labels to integers (if they are not already)
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train)
y_val = label_encoder.transform(y_val)
y_test = label_encoder.transform(y_test)

# Convert to PyTorch tensors
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)


# %% [27] code
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score

# ✅ Encode labels correctly (before tensor conversion)
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_df["relation"])
y_val = label_encoder.transform(val_df["relation"])
y_test = label_encoder.transform(test_df["relation"])

# ✅ Extract only ResNet features
resnet_feature_columns = [f"resnet_{i}" for i in range(512)]
X_train = train_df[resnet_feature_columns].values
X_val = val_df[resnet_feature_columns].values
X_test = test_df[resnet_feature_columns].values

# 🔄 Normalize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# Create DataLoader
batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ✅ Define MLP Model
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 🔥 Initialize Model
input_size = 512  # ResNet feature size
hidden_size = 256
num_classes = len(label_encoder.classes_)  # Correct way to get class count
model = MLP(input_size, hidden_size, num_classes)

# ✅ Define Loss & Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 🚀 Training Loop
num_epochs = 100  # Increase if needed
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print("\n📌 Training MLP Model...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

print("✅ Training Complete.")

# 📊 Evaluate Model
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    return accuracy_score(all_labels, all_preds)

val_acc = evaluate(model, val_loader)
test_acc = evaluate(model, test_loader)
print(f"\n📊 Validation Accuracy: {val_acc:.4f}")
print(f"📊 Test Accuracy: {test_acc:.4f}")


