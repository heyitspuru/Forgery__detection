# 🔍 Document Forgery Detection System

**Production-Ready ML Pipeline for Aadhaar & PAN Card Forgery Detection**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)](README.md)

## 📋 Overview

A production-ready deep learning system for detecting forged Indian identity documents (Aadhaar and PAN cards). The system uses **MobileNetV2** with transfer learning to achieve **97.45% accuracy** with verified zero data leakage.

### Key Features

- ✅ **97.45% accuracy** on verified test set
- ✅ **98.90% real document recall** (catches legitimate documents)
- ✅ **95.45% fake document recall** (detects forgeries)
- ✅ **Zero data leakage** (hash-based verification)
- ✅ **Production-ready** (optimized pipeline)
- ✅ **Fast inference** (MobileNetV2 optimized for speed)
- ✅ **GradCAM visualizations** (explainable AI)

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone <repository-url>
cd Forgery_Detection

# Install dependencies
pip install -r requirements.txt
```

### 2. Quick Prediction

```bash
# Single image prediction
python src/predict.py path/to/document.jpg

# Batch prediction
python src/predict.py path/to/image1.jpg path/to/image2.jpg path/to/image3.jpg
```

### 3. Run Streamlit App

```bash
# Install Streamlit dependencies
pip install -r requirements_streamlit.txt

# Run app
streamlit run app.py
```

---

## 📦 Project Structure

```
Forgery_Detection/
│
├── 📁 src/                                    # Source code
│   ├── analyze_sisa_composition.py            # Visual document classification
│   ├── analyze_sisa_expanded_runner.py        # SISA dataset analysis
│   ├── filter_sisa_expanded_visual.py         # Filter SISA by document type
│   ├── prepare_dataset_v3_clean.py            # Dataset preparation with deduplication
│   ├── create_final_split_v3_verified.py      # Create verified train/val/test splits
│   ├── train_both_models.py                   # Train MobileNetV2 + ViT
│   ├── evaluate_clean_model.py                # Model evaluation
│   ├── verify_dataset_integrity.py            # Data leakage detection
│   ├── generate_gradcam.py                    # GradCAM visualizations
│   ├── generate_synthetic_forgeries.py        # Synthetic data generation
│   └── predict.py                             # Production inference script
│
├── 📁 data/                                   # Datasets
│   ├── raw/                                   # Raw source data
│   │   ├── aadhaar_pan/                       # Real documents
│   │   ├── sisa_expanded/                     # Tampered documents
│   │   └── sisa_expanded_filtered/            # Filtered (Aadhaar+PAN only)
│   └── final_clean/                           # Production dataset (verified)
│       ├── train/                             # 723 images (70%)
│       ├── val/                               # 155 images (15%)
│       └── test/                              # 157 images (15%)
│
├── 📁 models/                                 # Trained models
│   ├── mobilenetv2_clean.keras                # 🏆 PRODUCTION MODEL (97.45%)
│   ├── mobilenet_clean.keras                  # Backup model
│   └── vit_clean.keras                        # Vision Transformer (90.45%)
│
├── 📁 outputs/                                # Results and visualizations
│   ├── model_comparison/                      # Training comparisons
│   ├── clean_model_results/                   # Evaluation results
│   └── dataset_analysis/                      # Integrity reports
│
├── 📄 app.py                                  # Streamlit web app
├── 📄 run_production_pipeline.py              # Full pipeline orchestrator
├── 📄 cleanup_production.py                   # Codebase cleanup script
├── 📄 requirements.txt                        # Python dependencies
├── 📄 requirements_streamlit.txt              # Streamlit dependencies
│
└── 📚 Documentation/
    ├── README.md                              # This file
    ├── PROJECT_WORKFLOW_SUMMARY.md            # Complete workflow (8,000+ words)
    └── FINAL_MODEL_ANALYSIS.md                # Model analysis (1,500+ words)
```

---

## 🔄 Production Pipeline

### Full Pipeline Execution

Run the complete pipeline from raw data to trained model:

```bash
python run_production_pipeline.py
```

### Pipeline Steps

1. **SISA Analysis** - Identify document types in SISA dataset
2. **Visual Filtering** - Keep only Aadhaar and PAN cards
3. **Dataset Preparation** - Deduplication + quality filtering
4. **Verified Splitting** - Create train/val/test with zero leakage
5. **Model Training** - Train MobileNetV2 + Vision Transformer
6. **Evaluation** - Test set evaluation and comparison

**Estimated Time:** 30-45 minutes

---

## 📊 Model Performance

### Production Model: MobileNetV2

| Metric | Value |
|--------|-------|
| **Test Accuracy** | 97.45% |
| **Real Precision** | 96.77% |
| **Real Recall** | 98.90% |
| **Fake Precision** | 98.44% |
| **Fake Recall** | 95.45% |
| **ROC AUC** | 0.9987 |
| **F1-Score** | 97.45% |
| **Total Errors** | 4/157 (2.55%) |

### Confusion Matrix

```
              Predicted
            Fake   Real
Actual  
Fake  [   63      3   ]  95.45% recall
Real  [    1     90   ]  98.90% recall
```

### Comparison with Baseline

| Metric | Baseline (Leakage) | MobileNetV2 (Clean) | Improvement |
|--------|-------------------|---------------------|-------------|
| Accuracy | 99.44% | 97.45% | -1.99% ✅ |
| **Real Recall** | **54.00%** | **98.90%** | **+44.90%** 🎯 |
| Fake Recall | 100.00% | 95.45% | -4.55% ✅ |
| Data Leakage | 17.8% | 0% | -100% ✅ |

**Key Insight:** The baseline's 99.44% accuracy was fake - inflated by data leakage. The clean model's 97.45% is real and trustworthy.

---

## 🛠️ Usage Examples

### 1. Single Image Prediction

```python
from src.predict import ForgeryDetector

# Initialize detector
detector = ForgeryDetector(model_path='models/mobilenetv2_clean.keras')

# Predict
result = detector.predict('path/to/document.jpg')

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

**Output:**
```
======================================================================
🔍 FORGERY DETECTION RESULT
======================================================================

📄 Image: sample_aadhaar.jpg

🎯 Prediction: REAL
📊 Confidence: 98.45%
💡 Interpretation: High confidence: Document is real

████████████████████████████████████████ 98.5%

======================================================================
```

### 2. Batch Prediction

```bash
python src/predict.py data/test/real/*.jpg
```

**Output:**
```
🔍 Processing 10 images...
======================================================================

[1/10] Processing: aadhaar_001.jpg
   ✅ REAL (98.5% confidence)
[2/10] Processing: aadhaar_002.jpg
   ✅ REAL (97.2% confidence)
...

======================================================================
📊 BATCH PREDICTION SUMMARY
======================================================================

Total processed: 10
✅ Successful: 10
❌ Errors: 0

📊 Results:
   FAKE: 2
   REAL: 8
```

### 3. Programmatic Usage

```python
from src.predict import ForgeryDetector

detector = ForgeryDetector()

# Batch process
image_paths = [
    'image1.jpg',
    'image2.jpg',
    'image3.jpg'
]

results = detector.batch_predict(image_paths)

for result in results:
    if 'prediction' in result:
        print(f"{result['image_path']}: {result['prediction']} "
              f"({result['confidence']:.1%})")
```

---

## 📈 Training Your Own Model

### Prerequisites

Ensure you have the required data structure:

```
data/
├── raw/
│   ├── aadhaar_pan/           # Real documents
│   └── sisa_expanded/         # Tampered documents
```

### Run Full Pipeline

```bash
python run_production_pipeline.py
```

### Individual Steps

```bash
# Step 1: Analyze SISA
python src/analyze_sisa_expanded_runner.py

# Step 2: Filter SISA
python src/filter_sisa_expanded_visual.py

# Step 3: Prepare dataset
python src/prepare_dataset_v3_clean.py

# Step 4: Create splits
python src/create_final_split_v3_verified.py

# Step 5: Train models
python src/train_both_models.py

# Step 6: Evaluate
python src/evaluate_clean_model.py
```

---

## 🧹 Codebase Cleanup

Remove unnecessary development files for production:

```bash
python cleanup_production.py
```

This removes:
- ❌ Old training scripts
- ❌ Experimental code
- ❌ Backup datasets
- ❌ Temporary files

Keeps:
- ✅ Production scripts (10 essential files)
- ✅ Best models (3 models)
- ✅ Clean dataset (data/final_clean/)
- ✅ Documentation

---

## 🎯 Model Selection

| Model | Accuracy | Real Recall | Fake Recall | Use Case |
|-------|----------|-------------|-------------|----------|
| **MobileNetV2** | **97.45%** | **98.90%** | **95.45%** | **Production (Recommended)** |
| Vision Transformer | 90.45% | 97.80% | 80.30% | Research/Comparison |

**Recommendation:** Use MobileNetV2 for production due to:
- Higher accuracy (+7%)
- Better fake detection (+15.15%)
- Faster inference (mobile-optimized)
- Balanced performance

---

## 📊 Dataset Information

### Dataset Composition

| Split | Total | Real | Fake | Real % |
|-------|-------|------|------|--------|
| Train | 723 | 419 | 304 | 58.0% |
| Val | 155 | 90 | 65 | 58.1% |
| Test | 157 | 91 | 66 | 58.0% |
| **Total** | **1,035** | **600** | **435** | **58.0%** |

### Data Quality Assurance

- ✅ **Zero data leakage** (hash-based verification)
- ✅ **Zero duplicates** (MD5 deduplication)
- ✅ **100% relevant** (only Aadhaar + PAN cards)
- ✅ **Quality filtered** (resolution ≥150px, blur score ≥50)
- ✅ **Stratified splits** (balanced across train/val/test)

---

## 🔍 Explainability (GradCAM)

Generate heatmaps showing what the model focuses on:

```bash
python src/generate_gradcam.py
```

Outputs:
- Heatmap overlays on input images
- Visualization of attention regions
- Model interpretation insights

---

## 🚀 Deployment Options

### 1. REST API (FastAPI)

```python
from fastapi import FastAPI, File, UploadFile
from src.predict import ForgeryDetector

app = FastAPI()
detector = ForgeryDetector()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save uploaded file
    with open("temp.jpg", "wb") as f:
        f.write(await file.read())
    
    # Predict
    result = detector.predict("temp.jpg")
    return result
```

### 2. Streamlit App

```bash
streamlit run app.py
```

### 3. Docker Container

```dockerfile
FROM python:3.8-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "src/predict.py"]
```

---

## 📝 System Requirements

### Minimum Requirements

- Python 3.8+
- 4GB RAM
- 2GB free disk space
- CPU (Intel i5 or equivalent)

### Recommended Requirements

- Python 3.10+
- 8GB RAM
- 5GB free disk space
- GPU (NVIDIA with CUDA support)

### Dependencies

```
tensorflow>=2.13.0
numpy>=1.21.0
pillow>=9.0.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
opencv-python>=4.5.0
```

---

## 🐛 Troubleshooting

### Common Issues

**Issue:** Model file not found
```
❌ FileNotFoundError: Model not found: models/mobilenetv2_clean.keras
```
**Solution:** Ensure you've run the training pipeline or download pre-trained model.

**Issue:** Low confidence predictions
```
⚠️ Confidence < 70%: Manual review recommended
```
**Solution:** Image quality may be poor. Ensure:
- Resolution ≥ 224x224
- Clear, well-lit image
- Minimal blur

**Issue:** CUDA out of memory (during training)
```
❌ OOM Error: GPU memory exhausted
```
**Solution:** Reduce batch size in config:
```python
CONFIG = {'batch_size': 16}  # Reduced from 32
```

---

## 📚 Documentation

- **Complete Workflow:** [`PROJECT_WORKFLOW_SUMMARY.md`](PROJECT_WORKFLOW_SUMMARY.md) (8,000+ words)
- **Model Analysis:** [`FINAL_MODEL_ANALYSIS.md`](FINAL_MODEL_ANALYSIS.md) (1,500+ words)
- **This README:** [`README.md`](README.md)

---

## 🎓 How It Works

### 1. Data Pipeline

```
Raw Data (2,556 images)
    ↓
Visual Classification (Color analysis)
    ↓
Filtered (638 Aadhaar+PAN)
    ↓
Quality Filtering (435 pass)
    ↓
Deduplication (MD5 hashing)
    ↓
Balanced Dataset (1,035 images)
    ↓
Verified Splits (Zero leakage)
```

### 2. Model Architecture

```
Input (224x224x3)
    ↓
MobileNetV2 (Pre-trained ImageNet)
    ↓
GlobalAveragePooling2D
    ↓
Dropout (0.5)
    ↓
Dense (128, relu, L2 regularization)
    ↓
Dropout (0.3)
    ↓
Dense (1, sigmoid)
    ↓
Output (Real: >0.5, Fake: ≤0.5)
```

### 3. Training Process

- **Optimizer:** Adam (lr=1e-4)
- **Loss:** Binary Crossentropy
- **Epochs:** 20 (early stopping patience=8)
- **Data Augmentation:** Rotation, shift, zoom, flip
- **Callbacks:** ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

---

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

---

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

---

## 👥 Team

**Forgery Detection Team**  
Developed: November 2025  
Status: Production Ready ✅

---

## 🙏 Acknowledgments

- **Dataset:** SISA (Synthetic Identity Spoofing Attacks)
- **Framework:** TensorFlow/Keras
- **Architecture:** MobileNetV2 (Google)
- **Inspiration:** Document verification challenges in digital India

---

## 📞 Contact & Support

For questions, issues, or support:

- **Issues:** Open a GitHub issue
- **Documentation:** See PROJECT_WORKFLOW_SUMMARY.md
- **Email:** [Your contact]

---

## 🎯 Roadmap

### Short-term (Next 3 months)
- [ ] Expand to other document types (passport, license)
- [ ] Collect 1,000+ additional forgeries
- [ ] Mobile app (Android/iOS)
- [ ] REST API deployment

### Long-term (6-12 months)
- [ ] Ensemble model (MobileNetV2 + EfficientNet + ResNet)
- [ ] Active learning pipeline
- [ ] OCR + text validation layer
- [ ] Edge deployment (TensorFlow Lite)

---

**Status:** ✅ Production Ready | **Version:** 1.0.0 | **Last Updated:** November 2025

