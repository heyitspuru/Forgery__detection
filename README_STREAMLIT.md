# 🔍 Forgery Detection Web Interface

Professional Streamlit web application for detecting forged/tampered identity documents (Aadhaar & PAN cards) using deep learning.

---

## ✨ Features

### 🎯 Core Functionality
- **Model Selection**: Choose between MobileNetV2 (fast) or Vision Transformer (advanced)
- **Single Image Analysis**: Upload and analyze individual documents
- **Batch Processing**: Process multiple documents simultaneously
- **Real-time Predictions**: Instant classification with confidence scores
- **GradCAM Visualization**: See which parts of the image influenced the model's decision

### 📊 Advanced Features
- **Detailed Metrics**: Precision, recall, accuracy, and confidence scores
- **Prediction History**: Track all analyzed documents in the session
- **CSV Export**: Download results for record-keeping
- **Model Performance Stats**: View test accuracy and metrics for each model
- **Professional UI**: Clean, intuitive interface with color-coded results

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Install Streamlit and dependencies
pip install -r requirements_streamlit.txt
```

### 2. Verify Model Files

Ensure trained models are in the `models/` directory:
```
models/
├── mobilenet_best.keras
└── vit_best.keras
```

If models are missing, train them first:
```bash
python src/train_models.py
```

### 3. Launch Web Interface

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

---

## 📖 How to Use

### Step 1: Load Model
1. Open the **sidebar** (left panel)
2. Select a model from the dropdown:
   - **MobileNetV2**: Fast inference (~100ms), 75% accuracy
   - **Vision Transformer**: Slower (~300ms), potentially more accurate
3. Click **"🔄 Load Model"** button
4. Wait for confirmation: "✅ Model loaded successfully!"

### Step 2: Upload Document

#### Single Image Mode:
1. Go to **"📷 Single Image"** tab
2. Click **"Browse files"** or drag-and-drop an image
3. Supported formats: JPG, PNG, JPEG
4. Click **"🔍 Analyze Document"**

#### Batch Processing Mode:
1. Go to **"📁 Batch Processing"** tab
2. Upload multiple images (hold Ctrl/Cmd for multi-select)
3. Click **"🚀 Process All Images"**
4. Download results as CSV

### Step 3: Interpret Results

#### Prediction Display:
- **✅ GENUINE**: Document appears authentic
- **🚨 FAKE**: Document appears forged/tampered
- **Confidence**: Model's certainty (0-100%)
- **Raw Score**: Sigmoid output (0=Real, 1=Fake)

#### GradCAM Visualization:
- **Original**: Uploaded image
- **GradCAM Overlay**: Red/yellow areas show model's focus
- **Attention Heatmap**: Pure heatmap visualization

#### Recommendations:
- For **FAKE** documents: Reject, verify with authority
- For **GENUINE** documents: Cross-verify with physical document

---

## 🎨 Interface Overview

### Main Sections:

#### 1. **Sidebar (Configuration)**
- Model selection dropdown
- Load model button
- Model performance metrics
- About section with system info

#### 2. **Single Image Tab**
- Upload single document
- View prediction with confidence
- GradCAM visualization
- Detailed recommendations

#### 3. **Batch Processing Tab**
- Upload multiple documents
- Process all at once
- Summary statistics (Genuine vs Fake count)
- Download results table as CSV

#### 4. **History Tab**
- View all predictions from current session
- Session statistics (total, genuine, fake, avg confidence)
- Export complete history
- Clear history button

---

## 🔧 Advanced Configuration

### Model Customization

To use your own trained models:

1. **Name your model file**: `your_model_name.keras`
2. **Place in**: `models/` directory
3. **Update app.py**:
```python
AVAILABLE_MODELS = {
    "Your Model Name": "your_model_name.keras"
}
```

### Custom Results Path

If model results are in a different location:

```python
# In app.py, update results_path:
results_path = f"path/to/your/results/{model_filename}/results.json"
```

### Adjust Image Size

If your models use different input size:

```python
# Change IMG_SIZE constant in app.py
IMG_SIZE = 256  # Default: 224
```

---

## 📊 Output Files

### Prediction CSV Format:
```csv
Filename,Prediction,Confidence (%),Raw Score,Model,Timestamp
image1.jpg,GENUINE,89.45,0.1055,MobileNetV2,2025-11-06 14:23:15
image2.jpg,FAKE,92.31,0.9231,MobileNetV2,2025-11-06 14:23:18
```

### History Export:
- Same format as batch results
- Includes all predictions from session
- Timestamped for record-keeping

---

## 🛠️ Troubleshooting

### Common Issues:

#### 1. **Model Not Loading**
```
Error: "Failed to load model"
```
**Solution:**
- Check model file exists: `models/mobilenet_best.keras`
- Verify file integrity (not corrupted)
- Check TensorFlow version compatibility
- Try re-training the model

#### 2. **Import Errors**
```
ModuleNotFoundError: No module named 'streamlit'
```
**Solution:**
```bash
pip install -r requirements_streamlit.txt
```

#### 3. **Image Upload Fails**
```
Error: "Cannot identify image file"
```
**Solution:**
- Verify image format (JPG, PNG only)
- Check file is not corrupted
- Try re-saving image in standard format

#### 4. **GradCAM Not Showing**
```
Warning: "Could not generate GradCAM"
```
**Solution:**
- This is normal for some model architectures
- Vision Transformer may not have compatible conv layers
- Predictions still work, just visualization missing

#### 5. **Slow Performance**
**Solution:**
- Use MobileNetV2 instead of ViT for faster inference
- Process images in smaller batches
- Close other resource-intensive applications

---

## 🔍 Understanding Results

### Confidence Score Interpretation:

| Confidence | Interpretation |
|------------|----------------|
| **90-100%** | Very high certainty - trust this prediction |
| **70-90%** | High certainty - likely correct |
| **50-70%** | Moderate certainty - consider manual review |
| **Below 50%** | Low certainty - MUST manually verify |

### Raw Score (Sigmoid Output):

- **0.0 - 0.3**: Strongly indicates **REAL/GENUINE**
- **0.3 - 0.5**: Leans towards **REAL**
- **0.5 - 0.7**: Leans towards **FAKE**
- **0.7 - 1.0**: Strongly indicates **FAKE/FORGED**

**Threshold:** 0.5 (above = Fake, below = Genuine)

### When to Trust Predictions:

✅ **Trust MORE when:**
- Confidence > 85%
- GradCAM highlights relevant areas (text, photo, hologram)
- Multiple similar images give same result
- Using MobileNetV2 (better tested)

⚠️ **Trust LESS when:**
- Confidence < 70%
- GradCAM highlights irrelevant areas
- Image quality is poor
- Document type is unusual

---

## 📈 Model Performance Reference

### MobileNetV2 (Current Best):
- **Test Accuracy**: 75.44%
- **Real Recall**: 54% (46% false positives)
- **Fake Recall**: 96% (good at catching forgeries)
- **Inference Time**: ~100ms per image
- **Best For**: Production use, real-time processing

### Vision Transformer:
- **Test Accuracy**: 56.14% (needs improvement)
- **Status**: Overfits on small dataset (728 images)
- **Inference Time**: ~300ms per image
- **Best For**: Experimental, may improve with more data

**Note:** Performance will improve after dataset cleaning and expansion (planned).

---

## 🎯 Use Cases

### 1. **Identity Verification**
- Banks, financial institutions
- KYC (Know Your Customer) processes
- Account opening procedures

### 2. **Document Authentication**
- Government agencies
- Educational institutions
- Background verification companies

### 3. **Fraud Prevention**
- E-commerce platforms
- Digital onboarding
- Remote verification services

### 4. **Forensic Analysis**
- Law enforcement
- Investigation agencies
- Cybercrime units

---

## 🔐 Security Considerations

### Data Privacy:
- ⚠️ **WARNING**: This is a local application
- Uploaded images are **NOT stored permanently**
- Images exist only in memory during session
- No data sent to external servers

### Best Practices:
1. **Don't share predictions publicly** - contains sensitive info
2. **Use HTTPS** if deploying remotely (not just localhost)
3. **Add authentication** for production deployment
4. **Comply with data protection laws** (GDPR, etc.)
5. **Regular model updates** - retrain with new forgery patterns

### Production Deployment:
If deploying to production:
```bash
# Use authentication
streamlit run app.py --server.enableCORS=false

# Or deploy with Docker + Nginx + SSL
```

---

## 🚀 Future Enhancements

### Planned Features:
- [ ] Multi-document type support (Passport, Driver's License)
- [ ] Real-time video stream analysis
- [ ] API endpoint for integration
- [ ] Database integration for audit trails
- [ ] User authentication & role-based access
- [ ] Confidence calibration dashboard
- [ ] Model comparison side-by-side
- [ ] Automated reporting (PDF generation)

---

## 📝 Technical Details

### Architecture:
```
User Interface (Streamlit)
    ↓
Image Upload & Preprocessing
    ↓
Model Inference (TensorFlow)
    ↓
Prediction + GradCAM Generation
    ↓
Results Display + Export
```

### Technologies Used:
- **Frontend**: Streamlit (Python web framework)
- **Backend**: TensorFlow/Keras (deep learning)
- **Image Processing**: OpenCV, PIL
- **Visualization**: GradCAM, Matplotlib
- **Data Export**: Pandas (CSV generation)

### System Requirements:
- **Python**: 3.8+
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 500MB for models
- **GPU**: Optional (CPU works fine)

---

## 📞 Support & Contribution

### Reporting Issues:
If you encounter problems:
1. Check troubleshooting section above
2. Verify all dependencies installed
3. Check model files integrity
4. Review console logs for errors

### Improving the App:
Suggestions for improvements:
- UI/UX enhancements
- Additional visualizations
- Performance optimizations
- New features

---

## 📄 License & Disclaimer

### Disclaimer:
⚠️ **IMPORTANT**: This system is for **assistance only**, not final decision-making.

- AI predictions are **not 100% accurate**
- Always verify with physical documents
- Consult authorities for critical decisions
- Not a replacement for human expertise

### Liability:
The creators are not liable for:
- Incorrect predictions
- Decisions based on system output
- Misuse of the application
- Data breaches due to improper deployment

---

## 🎓 Educational Purpose

This project demonstrates:
- Deep learning for image classification
- Transfer learning (MobileNetV2, ViT)
- Explainable AI (GradCAM visualization)
- Web interface development with Streamlit
- Production-ready ML deployment

**Perfect for:**
- Academic projects
- Research demonstrations
- Learning ML deployment
- Portfolio showcase

---

## 📚 Additional Resources

### Related Documentation:
- `README.md` - Main project documentation
- `COPILOT_INSTRUCTIONS.md` - Development workflow
- `MODEL_IMPROVEMENT_PLAN.md` - Future improvements
- `RECALL_ANALYSIS.md` - Model performance analysis

### Helpful Links:
- [Streamlit Documentation](https://docs.streamlit.io)
- [TensorFlow Guide](https://www.tensorflow.org/guide)
- [GradCAM Paper](https://arxiv.org/abs/1610.02391)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)

---

**Built with ❤️ using TensorFlow, Streamlit, and Python**

*Last Updated: November 6, 2025*
