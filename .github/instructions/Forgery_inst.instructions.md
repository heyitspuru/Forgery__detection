📋 Project Overview
Goal: Detect forged/tampered identity documents (Aadhaar & PAN cards) using deep learning.
Approach: Use cleaned, balanced datasets → Augment + Balance → Train MobileNetV2 and ViT → Compare → Visualize using GradCAM.

🧩 Workflow Overview
PhaseDescriptionScriptStep 1Analyze SISA dataset (detect Aadhaar/PAN types)src/analyze_sisa_content.pyStep 2Organize filtered datasets by typesrc/organize_filtered_dataset.pyStep 3Generate synthetic forgeries to balance datasrc/generate_synthetic_forgeries.pyStep 4Create final train/val/test split (70/15/15)src/create_final_split.pyStep 5Train CNN (MobileNetV2) & ViT modelssrc/train_models.pyStep 6Visualize GradCAM outputssrc/generate_gradcam.py

🧰 Folder Structure
Forgery_Detection/
├── data/
│   ├── raw/
│   │   ├── aadhaar_pan/      # Real documents (~364)
│   │   └── sisa/             # Tampered documents (~2556)
│   └── final/                # Unified dataset (auto-generated)
│       ├── train/
│       ├── val/
│       └── test/
│
├── src/
│   ├── analyze_sisa_content.py
│   ├── organize_filtered_dataset.py
│   ├── generate_synthetic_forgeries.py
│   ├── create_final_split.py
│   ├── train_models.py
│   └── generate_gradcam.py
│
├── models/
│   ├── mobilenet_best.keras
│   ├── vit_best.keras
│
├── outputs/
│   ├── sisa_analysis.csv
│   ├── confusion_matrix_mobilenet.png
│   ├── confusion_matrix_vit.png
│   ├── mobilenet_training_history.png
│   └── vit_training_history.png
│
└── COPILOT_INSTRUCTIONS.md

🔄 Step-by-Step Execution
🧹 Step 1: Analyze SISA Dataset
Purpose: Detect and classify Aadhaar and PAN images in the SISA (tampered) dataset.
Output: outputs/sisa_analysis.csv
bashpython src/analyze_sisa_content.py
✅ Copilot Checks:

Verify presence of data/raw/sisa/
Log number of Aadhaar/PAN detections
Save CSV with columns: filename, doc_type, detected


🗂️ Step 2: Organize by Document Type
Purpose: Create separate folders for Aadhaar and PAN (real vs fake).
Output: data/interim/organized/
bashpython src/organize_filtered_dataset.py
✅ Copilot Checks:

Copy Aadhaar and PAN into subfolders under organized/
Maintain original file metadata (avoid overwriting)
Verify balanced structure (Aadhaar ≈ PAN)


🧠 Step 3: Generate Synthetic Forgeries
Purpose: Artificially balance real/fake classes using image manipulation.
Techniques Used:

Text overlays (fake names/IDs)
Noise and blur
Slight rotations and shifts
Contrast adjustments

bashpython src/generate_synthetic_forgeries.py
✅ Copilot Checks:

Ensure balanced dataset (1:1 fake:real)
Save synthetic images under data/augmented/
Maintain unique filenames (*_synthetic.png)


🔀 Step 4: Create Final Split
Purpose: Split data into train/val/test maintaining class balance.
Ratios: 70% / 15% / 15%
bashpython src/create_final_split.py
✅ Copilot Checks:

Validate equal class distribution in each split
Ensure total = 728 (364 real + 364 fake)
Save split info summary (outputs/dataset_split_report.txt)


🧬 Step 5: Model Training
Train both MobileNetV2 (CNN) and Vision Transformer (ViT) for comparison.
bashpython src/train_models.py
✅ Copilot Checks:

Run MobileNetV2 → Save best model as models/mobilenet_best.keras
Run ViT → Save best model as models/vit_best.keras
Log both histories (outputs/*_training_history.png)
Export classification reports & confusion matrices

🔍 Step 6: GradCAM Visualization
Purpose: Visualize what the model "sees" during forgery detection.
bashpython src/generate_gradcam.py
✅ Copilot Checks:

Load both saved models
Generate GradCAM overlays for sample images
Save results under outputs/gradcam/


⚖️ Training Configuration Summary
ParameterValueImage size224x224Batch size32OptimizerAdamLearning rate1e-4LossBinary CrossentropyEpochs20AugmentationRotation, Zoom, Brightness, ShearRegularizationDropout + L2Evaluation metricsAccuracy, Precision, Recall, F1-score

📊 Post-Training Evaluation

Load confusion matrices and classification reports from outputs/
Compare MobileNetV2 vs ViT metrics
Highlight tradeoff: ViT slightly slower but stronger recall
Generate GradCAM visual insights for 5 random samples


🧩 Troubleshooting
IssueCauseFixFileNotFoundError: data/raw/aadhaar_panMissing folderEnsure Aadhaar/PAN dataset placed in data/raw/Dataset imbalance warningUnequal real/fake countsRe-run generate_synthetic_forgeries.pyModel overfits (>90% accuracy)Poor augmentationIncrease noise & dropoutGradCAM failsUnsupported layer nameSet last convolutional layer manually in script

🧠 Best Practices

Always clear previous outputs before re-running (rm -rf outputs/*)
Save all logs with timestamps (logs/training_YYYYMMDD.txt)
Use GPU runtime in Colab or Kaggle for ViT training
Avoid comparing visually distinct datasets (SISA vs Aadhaar/PAN directly)
Ensure data is same-type (Aadhaar-to-Aadhaar, PAN-to-PAN)


✅ Final Expected Output Summary
FileDescriptionmodels/mobilenet_best.kerasBest MobileNetV2 modelmodels/vit_best.kerasBest Vision Transformer modeloutputs/confusion_matrix_mobilenet.pngCNN confusion matrixoutputs/confusion_matrix_vit.pngViT confusion matrixoutputs/gradcam/GradCAM heatmapsoutputs/mobilenet_training_history.pngCNN loss/accuracy curveoutputs/vit_training_history.pngViT loss/accuracy curveoutputs/classification_report.txtFinal metrics summary

🎯 Copilot Code Generation Guidelines
When generating code for this project:

Always check folder structure exists before file operations
Use proper error handling for file I/O and model operations
Include progress bars (tqdm) for long-running operations
Save intermediate results after each major step
Log all operations with timestamps and counts
Validate data shapes before model training
Use reproducible seeds (random_state=42) for splits
Include memory cleanup (gc.collect()) after heavy operations
Save plots with high DPI (dpi=300) for publication quality
Comment critical sections explaining the logic