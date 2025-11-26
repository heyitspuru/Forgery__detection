#!/usr/bin/env python3
"""Script to create the Streamlit app.py file"""

app_code = '''import streamlit as st
import sys
import os
from pathlib import Path
from PIL import Image
import tempfile
import pandas as pd
from datetime import datetime

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

# Import the production prediction module
from predict import ForgeryDetector

# Page configuration
st.set_page_config(
    page_title="Document Forgery Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .real-box {
        background-color: #E8F5E9;
        border: 3px solid #4CAF50;
        color: #2E7D32;
    }
    .fake-box {
        background-color: #FFEBEE;
        border: 3px solid #F44336;
        color: #C62828;
    }
    .confidence-high { color: #4CAF50; font-weight: bold; }
    .confidence-medium { color: #FF9800; font-weight: bold; }
    .confidence-low { color: #F44336; font-weight: bold; }
    .info-box {
        background-color: #E3F2FD;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 1rem 0;
    }
    .metric-box {
        background-color: #F5F5F5;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize model
@st.cache_resource
def load_production_model():
    model_path = Path(__file__).parent / "models" / "mobilenetv2_clean.keras"
    if not model_path.exists():
        st.error(f"❌ Model not found: {model_path}")
        st.stop()
    return ForgeryDetector(model_path=str(model_path))

# Session state
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

def get_confidence_class(confidence):
    if confidence >= 90: return "confidence-high"
    elif confidence >= 70: return "confidence-medium"
    else: return "confidence-low"

def display_prediction_result(result, image):
    prediction = result["prediction"]
    confidence = result["confidence"]
    interpretation = result["interpretation"]
    box_class = "real-box" if prediction == "REAL" else "fake-box"
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(image, caption="Uploaded Document", use_container_width=True)
    
    with col2:
        st.markdown(f'<div class="prediction-box {box_class}">🎯 {prediction}</div>', unsafe_allow_html=True)
        
        confidence_class = get_confidence_class(confidence)
        st.markdown(f"""<div class="metric-box"><h3>Confidence Score</h3>
            <p class="{confidence_class}" style="font-size: 2rem; margin: 0;">{confidence:.2f}%</p></div>""", unsafe_allow_html=True)
        
        st.progress(confidence / 100)
        st.markdown(f'<div class="info-box"><h4>💡 Interpretation</h4><p>{interpretation}</p></div>', unsafe_allow_html=True)
        st.markdown("""<div class="metric-box"><p style="font-size: 0.9rem; color: #666; margin: 0;">
            <strong>Model:</strong> MobileNetV2<br><strong>Accuracy:</strong> 97.45%</p></div>""", unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">🔍 Document Forgery Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Aadhaar & PAN Card Verification</p>', unsafe_allow_html=True)
    
    detector = load_production_model()
    st.success("✅ Production Model Loaded: **MobileNetV2** (97.45% accuracy)")
    
    with st.expander("ℹ️ How to Use", expanded=False):
        st.markdown("""
        ### Instructions:
        1. Upload an Aadhaar or PAN card image
        2. System analyzes using production model
        3. View prediction with confidence score
        
        ### Performance:
        - Test Accuracy: 97.45%
        - Real Recall: 98.90%
        - Fake Recall: 95.45%
        """)
    
    st.markdown("---")
    st.markdown("### 📤 Upload Document(s)")
    
    upload_mode = st.radio("Select mode:", ["Single Image", "Multiple Images (Batch)"], horizontal=True)
    
    if upload_mode == "Single Image":
        uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"], accept_multiple_files=False)
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.markdown("### 🔍 Analysis Result")
            
            with st.spinner("🤖 Analyzing..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                    image.save(tmp_file.name)
                    result = detector.predict(tmp_file.name, verbose=False)
                    os.unlink(tmp_file.name)
            
            display_prediction_result(result, image)
            st.session_state.prediction_history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "filename": uploaded_file.name,
                "prediction": result["prediction"],
                "confidence": f'{result["confidence"]:.2f}%'
            })
    
    else:
        uploaded_files = st.file_uploader("Choose images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        
        if uploaded_files:
            st.markdown(f"### 🔍 Analyzing {len(uploaded_files)} document(s)...")
            results_data = []
            
            for idx, uploaded_file in enumerate(uploaded_files):
                with st.spinner(f"Processing {idx+1}/{len(uploaded_files)}"):
                    image = Image.open(uploaded_file)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                        image.save(tmp_file.name)
                        result = detector.predict(tmp_file.name, verbose=False)
                        os.unlink(tmp_file.name)
                    
                    results_data.append({
                        "Filename": uploaded_file.name,
                        "Prediction": result["prediction"],
                        "Confidence": f'{result["confidence"]:.2f}%',
                        "Interpretation": result["interpretation"]
                    })
                    st.session_state.prediction_history.append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "filename": uploaded_file.name,
                        "prediction": result["prediction"],
                        "confidence": f'{result["confidence"]:.2f}%'
                    })
            
            st.success(f"✅ Processed {len(uploaded_files)} document(s)")
            results_df = pd.DataFrame(results_data)
            st.dataframe(results_df, use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                real_count = results_df[results_df["Prediction"] == "REAL"].shape[0]
                st.metric("✅ Real Documents", real_count)
            with col2:
                fake_count = results_df[results_df["Prediction"] == "FAKE"].shape[0]
                st.metric("❌ Fake Documents", fake_count)
            with col3:
                avg_conf = results_df["Confidence"].str.rstrip("%").astype(float).mean()
                st.metric("📊 Avg Confidence", f"{avg_conf:.1f}%")
            
            csv = results_df.to_csv(index=False)
            st.download_button("📥 Download Results (CSV)", csv,
                file_name=f'forgery_detection_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv', mime="text/csv")
    
    if st.session_state.prediction_history:
        st.markdown("---")
        st.markdown("### 📊 Prediction History")
        history_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history_df.tail(10), use_container_width=True)
        if st.button("🗑️ Clear History"):
            st.session_state.prediction_history = []
            st.rerun()
    
    st.markdown("---")
    st.markdown("""<div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p><strong>Document Forgery Detection System</strong></p>
        <p>MobileNetV2 | 97.45% Accuracy | Built with TensorFlow & Streamlit</p></div>""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
'''

# Write the app.py file
with open('app.py', 'w', encoding='utf-8') as f:
    f.write(app_code)

print("✅ Created app.py successfully!")
