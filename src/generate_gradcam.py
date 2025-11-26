"""
STEP 6: Generate GradCAM Visualizations

Visualize what the model "sees" during forgery detection using 
Gradient-weighted Class Activation Mapping (Grad-CAM).

This helps understand which regions of the document the model focuses on.
"""
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
import random

# Configuration
MODEL_PATH = 'models/mobilenet_best.keras'
TEST_DIR = 'data/final/test'
OUTPUT_DIR = 'outputs/gradcam'
NUM_SAMPLES = 5  # 5 random samples per class

def setup_output_dir():
    """Create output directory for GradCAM visualizations"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"✓ Output directory: {OUTPUT_DIR}/")

def load_and_preprocess_image(img_path, target_size=(224, 224)):
    """Load and preprocess image for model input"""
    img = keras.preprocessing.image.load_img(img_path, target_size=target_size)
    img_array = keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    return img_array

def find_last_conv_layer(model):
    """Find the last convolutional layer in the model"""
    # For Sequential models wrapping MobileNetV2, we need the MobileNet base
    # This returns the MobileNetV2 functional model itself
    for layer in model.layers:
        if 'mobilenet' in layer.name.lower():
            # Return the MobileNetV2 layer - we'll extract from it later
            return layer
    
    # Fallback: look for conv layers directly
    for layer in reversed(model.layers):
        if isinstance(layer, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D)):
            return layer
    
    raise ValueError("Could not find a suitable convolutional layer for GradCAM")

def make_gradcam_heatmap(img_array, model, mobilenet_layer, pred_index=None):
    """
    Generate GradCAM heatmap - Keras 3.x compatible version using GradientTape
    
    Args:
        img_array: Preprocessed image array
        model: Trained model
        mobilenet_layer: MobileNetV2 layer object
        pred_index: Target class index (None = use predicted class)
    
    Returns:
        numpy array: Heatmap
    """
    # Use GradientTape to track operations
    with tf.GradientTape() as tape:
        # Forward pass through the model, watching intermediate layer
        conv_outputs = mobilenet_layer(img_array, training=False)
        tape.watch(conv_outputs)
        
        # Continue forward pass through remaining layers
        x = conv_outputs
        for layer in model.layers[model.layers.index(mobilenet_layer) + 1:]:
            x = layer(x, training=False)
        predictions = x
        
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    
    # Get gradients of the predicted class with respect to conv layer output
    grads = tape.gradient(class_channel, conv_outputs)
    
    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight the channels by importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + keras.backend.epsilon())
    
    return heatmap.numpy()

def save_and_display_gradcam(img_path, heatmap, output_path, prediction, confidence, true_label):
    """
    Save GradCAM visualization with original image, heatmap, and overlay
    
    Args:
        img_path: Path to original image
        heatmap: Generated heatmap
        output_path: Path to save visualization
        prediction: Model prediction (0=real, 1=fake)
        confidence: Prediction confidence
        true_label: True label from folder name
    """
    # Load original image
    img = keras.preprocessing.image.load_img(img_path)
    img = keras.preprocessing.image.img_to_array(img)
    
    # Rescale heatmap to range [0, 255]
    heatmap = np.uint8(255 * heatmap)
    
    # Use jet colormap to colorize heatmap
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    
    # Resize heatmap to match original image
    jet_heatmap = keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = keras.preprocessing.image.img_to_array(jet_heatmap)
    
    # Superimpose heatmap on original image
    superimposed_img = jet_heatmap * 0.4 + img
    superimposed_img = keras.preprocessing.image.array_to_img(superimposed_img)
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(img.astype("uint8"))
    axes[0].set_title(f'Original\nTrue: {true_label.upper()}', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(jet_heatmap.astype("uint8"))
    axes[1].set_title('GradCAM Heatmap', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Overlay
    pred_label = 'FAKE' if prediction > 0.5 else 'REAL'
    correct = (pred_label.lower() == true_label.lower())
    color = 'green' if correct else 'red'
    
    axes[2].imshow(superimposed_img)
    axes[2].set_title(
        f'Overlay\nPredicted: {pred_label} ({confidence:.1%})',
        fontsize=12,
        fontweight='bold',
        color=color
    )
    axes[2].axis('off')
    
    # Overall title
    status = "✓ CORRECT" if correct else "✗ INCORRECT"
    fig.suptitle(
        f'{Path(img_path).name} - {status}',
        fontsize=14,
        fontweight='bold',
        color=color
    )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def get_sample_images(test_dir, num_samples=5):
    """
    Get random sample images from test set
    
    Returns:
        list: [(img_path, true_label), ...]
    """
    samples = []
    
    for label in ['real', 'fake']:
        label_dir = os.path.join(test_dir, label)
        
        if not os.path.exists(label_dir):
            print(f"⚠️  Warning: {label_dir} not found")
            continue
        
        # Get all image files
        image_files = [
            os.path.join(label_dir, f)
            for f in os.listdir(label_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        
        # Random sample
        random.seed(42)  # Reproducibility
        sampled = random.sample(image_files, min(num_samples, len(image_files)))
        samples.extend([(img_path, label) for img_path in sampled])
    
    return samples

def main():
    print("\n" + "=" * 70)
    print("STEP 6: GRADCAM VISUALIZATION")
    print("=" * 70)
    
    # Setup
    setup_output_dir()
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ Error: Model not found at {MODEL_PATH}")
        print("   Please run Step 5 (train_models.py) first to train the model.")
        sys.exit(1)
    
    # Load model
    print(f"\n📦 Loading model from {MODEL_PATH}...")
    try:
        model = keras.models.load_model(MODEL_PATH)
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)
    
    # Find last convolutional layer
    print("\n🔍 Finding last convolutional layer...")
    try:
        mobilenet_layer = find_last_conv_layer(model)
        print(f"✓ Using layer: '{mobilenet_layer.name}'")
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    
    # Get sample images
    print(f"\n📸 Selecting {NUM_SAMPLES} samples per class from test set...")
    samples = get_sample_images(TEST_DIR, NUM_SAMPLES)
    
    if not samples:
        print("❌ Error: No test images found")
        sys.exit(1)
    
    print(f"✓ Found {len(samples)} images to process")
    
    # Generate GradCAM for each sample
    print("\n" + "=" * 70)
    print("GENERATING GRADCAM VISUALIZATIONS")
    print("=" * 70)
    
    correct_predictions = 0
    
    for idx, (img_path, true_label) in enumerate(samples, 1):
        img_name = Path(img_path).name
        print(f"\n[{idx}/{len(samples)}] Processing: {img_name}")
        print(f"   True label: {true_label.upper()}")
        
        # Preprocess image
        img_array = load_and_preprocess_image(img_path)
        
        # Get prediction
        prediction = model.predict(img_array, verbose=0)[0][0]
        pred_label = 'fake' if prediction > 0.5 else 'real'
        confidence = prediction if prediction > 0.5 else 1 - prediction
        
        correct = (pred_label == true_label)
        if correct:
            correct_predictions += 1
        
        status = "✓" if correct else "✗"
        print(f"   Prediction: {pred_label.upper()} ({confidence:.1%}) {status}")
        
        # Generate GradCAM heatmap
        print("   Generating heatmap...")
        heatmap = make_gradcam_heatmap(img_array, model, mobilenet_layer)
        
        # Save visualization
        output_filename = f"gradcam_{idx:02d}_{true_label}_{Path(img_path).stem}.png"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        save_and_display_gradcam(
            img_path, heatmap, output_path,
            prediction, confidence, true_label
        )
        
        print(f"   Saved: {output_filename}")
    
    # Summary
    accuracy = (correct_predictions / len(samples)) * 100
    
    print("\n" + "=" * 70)
    print("GRADCAM GENERATION COMPLETE")
    print("=" * 70)
    print(f"\n📊 Summary:")
    print(f"   Total images processed: {len(samples)}")
    print(f"   Correct predictions: {correct_predictions}/{len(samples)} ({accuracy:.1f}%)")
    print(f"   Output directory: {OUTPUT_DIR}/")
    print("\n💡 GradCAM shows which regions the model focuses on:")
    print("   - Red/yellow areas: High importance (model pays attention)")
    print("   - Blue/purple areas: Low importance (model ignores)")
    print("\n✅ Visualizations saved successfully!")
    print("=" * 70)

if __name__ == '__main__':
    main()
