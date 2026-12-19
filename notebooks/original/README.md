# Internship notebooks (May–August 2025)

The Kaggle notebooks of the internship, exported as Python scripts and left as they were
(comments and prints in French, Kaggle paths). Each file starts with the Kaggle version it comes from.

| File | What it does |
|---|---|
| `01_relation_exo_baselines.py` | First baselines on the exocentric relation (random forest, MLP + triplet loss, ResNet18 features) |
| `02_marigold_depth_maps.py` | Marigold depth maps for the 4 803 images |
| `03_extract_geometric_features.py` | The geometric features from masks + ZoeDepth |
| `04_direction_distance_models.py` | Direction and distance models (random forest, feature-token Transformer) |
| `05_dualhead_visualbert.py` | First dual-head model: ViT + ResNet ROI + BERT + 17 features |
| `06_dualhead_text_pov_bert.py` | Dual-head text + 39 features, 80.3 % (validation, 4 classes) |
| `07_trimodal_dinov2_escrime.py` | Tri-modal model with DINOv2 on the free-text captions (collapsed, dropped) |
| `08_best_model_swap_augmentation.py` | Final models with A↔B swap augmentation (DualHead BERT, SimpleConcat) |
| `09_escrime_finetuning.py` | Fine-tuning on the ESCRIME captions |

The cleaned-up code is in `src/leftofwhom/`.
