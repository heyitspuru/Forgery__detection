"""
Train both MobileNetV2 and Vision Transformer models on clean dataset
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import time

# Configuration
CONFIG = {
    'data_path': 'data/final_clean',
    'output_dir': 'outputs/model_comparison',
    'models_dir': 'models',
    'img_size': (224, 224),
    'batch_size': 32,
    'epochs': 20,
    'learning_rate': 1e-4,
    'random_seed': 42
}

def setup_directories():
    """Create output directories"""
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    os.makedirs(CONFIG['models_dir'], exist_ok=True)
    print("✅ Output directories ready")

def set_seed():
    """Set random seeds for reproducibility"""
    np.random.seed(CONFIG['random_seed'])
    tf.random.set_seed(CONFIG['random_seed'])
    print(f"✅ Random seed set to {CONFIG['random_seed']}")

def load_data():
    """Load and prepare datasets"""
    print("\n📂 Loading datasets...")
    
    # Data augmentation for training
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Validation and test data (no augmentation)
    val_test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255
    )
    
    # Load train data
    train_gen = train_datagen.flow_from_directory(
        os.path.join(CONFIG['data_path'], 'train'),
        target_size=CONFIG['img_size'],
        batch_size=CONFIG['batch_size'],
        class_mode='binary',
        shuffle=True,
        seed=CONFIG['random_seed']
    )
    
    # Load validation data
    val_gen = val_test_datagen.flow_from_directory(
        os.path.join(CONFIG['data_path'], 'val'),
        target_size=CONFIG['img_size'],
        batch_size=CONFIG['batch_size'],
        class_mode='binary',
        shuffle=False
    )
    
    # Load test data
    test_gen = val_test_datagen.flow_from_directory(
        os.path.join(CONFIG['data_path'], 'test'),
        target_size=CONFIG['img_size'],
        batch_size=CONFIG['batch_size'],
        class_mode='binary',
        shuffle=False
    )
    
    print(f"✅ Train samples: {train_gen.samples}")
    print(f"✅ Validation samples: {val_gen.samples}")
    print(f"✅ Test samples: {test_gen.samples}")
    print(f"   Classes: {train_gen.class_indices}")
    
    return train_gen, val_gen, test_gen

def create_mobilenet_model():
    """Create MobileNetV2-based model"""
    print("\n🔧 Building MobileNetV2 model...")
    
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        input_shape=(*CONFIG['img_size'], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Build model
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01)),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ], name='MobileNetV2_Forgery_Detector')
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG['learning_rate']),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')]
    )
    
    print("✅ MobileNetV2 model created")
    print(f"   Total parameters: {model.count_params():,}")
    print(f"   Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
    
    return model

def create_vit_model():
    """Create Vision Transformer model"""
    print("\n🔧 Building Vision Transformer model...")
    
    # ViT hyperparameters
    patch_size = 16
    num_patches = (CONFIG['img_size'][0] // patch_size) ** 2
    projection_dim = 128
    num_heads = 4
    transformer_layers = 4
    mlp_head_units = [256, 128]
    
    # Input layer
    inputs = layers.Input(shape=(*CONFIG['img_size'], 3))
    
    # Data augmentation (will be part of the model)
    x = inputs
    
    # Create patches
    patches = layers.Conv2D(
        filters=projection_dim,
        kernel_size=patch_size,
        strides=patch_size,
        padding='valid'
    )(x)
    patches = layers.Reshape((num_patches, projection_dim))(patches)
    
    # Position embeddings
    positions = tf.range(start=0, limit=num_patches, delta=1)
    position_embedding = layers.Embedding(
        input_dim=num_patches,
        output_dim=projection_dim
    )(positions)
    
    # Add position embeddings to patches
    encoded_patches = patches + position_embedding
    
    # Transformer blocks
    for _ in range(transformer_layers):
        # Layer normalization 1
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
        
        # Multi-head attention
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=projection_dim // num_heads,
            dropout=0.1
        )(x1, x1)
        
        # Skip connection 1
        x2 = layers.Add()([attention_output, encoded_patches])
        
        # Layer normalization 2
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        
        # MLP
        x3 = layers.Dense(projection_dim * 2, activation='gelu')(x3)
        x3 = layers.Dropout(0.1)(x3)
        x3 = layers.Dense(projection_dim)(x3)
        x3 = layers.Dropout(0.1)(x3)
        
        # Skip connection 2
        encoded_patches = layers.Add()([x3, x2])
    
    # Final representation
    representation = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    representation = layers.GlobalAveragePooling1D()(representation)
    representation = layers.Dropout(0.5)(representation)
    
    # MLP head
    features = representation
    for units in mlp_head_units:
        features = layers.Dense(units, activation='gelu')(features)
        features = layers.Dropout(0.3)(features)
    
    # Output layer
    outputs = layers.Dense(1, activation='sigmoid')(features)
    
    # Create model
    model = keras.Model(inputs=inputs, outputs=outputs, name='ViT_Forgery_Detector')
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG['learning_rate']),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')]
    )
    
    print("✅ Vision Transformer model created")
    print(f"   Total parameters: {model.count_params():,}")
    print(f"   Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
    
    return model

def get_callbacks(model_name):
    """Create training callbacks"""
    model_path = os.path.join(CONFIG['models_dir'], f'{model_name.lower()}_clean.keras')
    
    callbacks = [
        ModelCheckpoint(
            model_path,
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    return callbacks

def train_model(model, model_name, train_gen, val_gen):
    """Train a model"""
    print(f"\n{'='*60}")
    print(f"🚀 Training {model_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    # Get callbacks
    callbacks = get_callbacks(model_name)
    
    # Train
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=CONFIG['epochs'],
        callbacks=callbacks,
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    print(f"\n✅ Training completed in {training_time/60:.2f} minutes")
    
    return history, training_time

def plot_training_history(histories, model_names):
    """Plot training history comparison"""
    print("\n📊 Plotting training histories...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    metrics = ['accuracy', 'loss', 'precision', 'recall']
    metric_labels = ['Accuracy', 'Loss', 'Precision', 'Recall']
    
    colors = ['#FF6B6B', '#4ECDC4']
    
    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[idx // 2, idx % 2]
        
        for i, (history, name) in enumerate(zip(histories, model_names)):
            # Training metric
            ax.plot(history.history[metric], 
                   label=f'{name} (Train)', 
                   color=colors[i], 
                   linestyle='-', 
                   linewidth=2)
            
            # Validation metric
            ax.plot(history.history[f'val_{metric}'], 
                   label=f'{name} (Val)', 
                   color=colors[i], 
                   linestyle='--', 
                   linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f'{label} Comparison', fontsize=13, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(CONFIG['output_dir'], 'training_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Training comparison saved: {output_path}")
    plt.close()

def evaluate_model(model, model_name, test_gen):
    """Evaluate model on test set"""
    print(f"\n📊 Evaluating {model_name} on test set...")
    
    # Get predictions
    predictions = model.predict(test_gen, verbose=0)
    y_pred_binary = (predictions > 0.5).astype(int).flatten()
    y_true = test_gen.classes
    
    # Evaluate
    eval_results = model.evaluate(test_gen, verbose=0)
    
    results = {
        'test_loss': float(eval_results[0]),
        'test_accuracy': float(eval_results[1]),
        'test_precision': float(eval_results[2]),
        'test_recall': float(eval_results[3])
    }
    
    # Per-class metrics
    from sklearn.metrics import classification_report, confusion_matrix
    
    report = classification_report(
        y_true,
        y_pred_binary,
        target_names=['fake', 'real'],
        output_dict=True
    )
    
    cm = confusion_matrix(y_true, y_pred_binary)
    
    results['classification_report'] = report
    results['confusion_matrix'] = cm.tolist()
    results['fake_recall'] = report['fake']['recall']
    results['real_recall'] = report['real']['recall']
    results['fake_precision'] = report['fake']['precision']
    results['real_precision'] = report['real']['precision']
    
    print(f"   Accuracy: {results['test_accuracy']:.4f}")
    print(f"   Precision: {results['test_precision']:.4f}")
    print(f"   Recall: {results['test_recall']:.4f}")
    print(f"   Real Recall: {results['real_recall']:.4f}")
    print(f"   Fake Recall: {results['fake_recall']:.4f}")
    
    return results

def create_comparison_table(results_dict, training_times):
    """Create comparison table"""
    print(f"\n{'='*80}")
    print("📊 MODEL COMPARISON - FINAL RESULTS")
    print(f"{'='*80}")
    
    # Header
    print(f"\n{'Metric':<25} {'MobileNetV2':<20} {'Vision Transformer':<20}")
    print("-" * 80)
    
    # Test metrics
    metrics = [
        ('Test Accuracy', 'test_accuracy', '.2%'),
        ('Test Loss', 'test_loss', '.4f'),
        ('Test Precision', 'test_precision', '.2%'),
        ('Test Recall', 'test_recall', '.2%'),
        ('', '', ''),  # Spacer
        ('Real Precision', 'real_precision', '.2%'),
        ('Real Recall', 'real_recall', '.2%'),
        ('', '', ''),  # Spacer
        ('Fake Precision', 'fake_precision', '.2%'),
        ('Fake Recall', 'fake_recall', '.2%'),
    ]
    
    for metric_name, key, fmt in metrics:
        if not metric_name:
            print()
            continue
        
        mobilenet_val = results_dict['MobileNetV2'].get(key, 0)
        vit_val = results_dict['ViT'].get(key, 0)
        
        if fmt == '.2%':
            mobilenet_str = f"{mobilenet_val:.2%}"
            vit_str = f"{vit_val:.2%}"
        else:
            mobilenet_str = f"{mobilenet_val:{fmt}}"
            vit_str = f"{vit_val:{fmt}}"
        
        print(f"{metric_name:<25} {mobilenet_str:<20} {vit_str:<20}")
    
    print()
    print(f"{'Training Time':<25} {training_times['MobileNetV2']/60:.2f} min{'':<12} {training_times['ViT']/60:.2f} min")
    
    print(f"\n{'='*80}")

def plot_confusion_matrices(results_dict):
    """Plot confusion matrices side by side"""
    print("\n📊 Plotting confusion matrices...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    import seaborn as sns
    
    for idx, (model_name, results) in enumerate(results_dict.items()):
        cm = np.array(results['confusion_matrix'])
        ax = axes[idx]
        
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Fake', 'Real'],
            yticklabels=['Fake', 'Real'],
            ax=ax,
            cbar_kws={'label': 'Count'}
        )
        
        ax.set_title(f'{model_name}\nAccuracy: {results["test_accuracy"]:.2%}', 
                    fontsize=13, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=11)
        ax.set_ylabel('True Label', fontsize=11)
    
    plt.tight_layout()
    output_path = os.path.join(CONFIG['output_dir'], 'confusion_matrices_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrices saved: {output_path}")
    plt.close()

def save_results(results_dict, training_times):
    """Save all results to JSON"""
    output = {
        'models': results_dict,
        'training_times': training_times,
        'config': CONFIG
    }
    
    output_path = os.path.join(CONFIG['output_dir'], 'model_comparison_results.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=4)
    
    print(f"\n✅ Results saved: {output_path}")

def main():
    """Main training and evaluation pipeline"""
    print("="*80)
    print("🎯 TRAINING BOTH MODELS - MOBILENETV2 & VISION TRANSFORMER")
    print("="*80)
    
    # Setup
    setup_directories()
    set_seed()
    
    # Load data
    train_gen, val_gen, test_gen = load_data()
    
    # Train MobileNetV2
    mobilenet_model = create_mobilenet_model()
    mobilenet_history, mobilenet_time = train_model(
        mobilenet_model, 
        'MobileNetV2', 
        train_gen, 
        val_gen
    )
    
    # Train Vision Transformer
    vit_model = create_vit_model()
    vit_history, vit_time = train_model(
        vit_model,
        'ViT',
        train_gen,
        val_gen
    )
    
    # Plot training histories
    plot_training_history(
        [mobilenet_history, vit_history],
        ['MobileNetV2', 'ViT']
    )
    
    # Evaluate both models
    print(f"\n{'='*80}")
    print("📊 EVALUATING MODELS ON TEST SET")
    print(f"{'='*80}")
    
    mobilenet_results = evaluate_model(mobilenet_model, 'MobileNetV2', test_gen)
    vit_results = evaluate_model(vit_model, 'Vision Transformer', test_gen)
    
    # Create comparison
    results_dict = {
        'MobileNetV2': mobilenet_results,
        'ViT': vit_results
    }
    
    training_times = {
        'MobileNetV2': mobilenet_time,
        'ViT': vit_time
    }
    
    # Display comparison
    create_comparison_table(results_dict, training_times)
    
    # Plot confusion matrices
    plot_confusion_matrices(results_dict)
    
    # Save results
    save_results(results_dict, training_times)
    
    # Final summary
    print(f"\n{'='*80}")
    print("✅ TRAINING AND EVALUATION COMPLETE!")
    print(f"{'='*80}")
    print(f"\n📁 Models saved:")
    print(f"   - models/mobilenetv2_clean.keras")
    print(f"   - models/vit_clean.keras")
    print(f"\n📊 Results saved:")
    print(f"   - {CONFIG['output_dir']}/model_comparison_results.json")
    print(f"   - {CONFIG['output_dir']}/training_comparison.png")
    print(f"   - {CONFIG['output_dir']}/confusion_matrices_comparison.png")
    
    # Determine winner
    if mobilenet_results['test_accuracy'] > vit_results['test_accuracy']:
        winner = 'MobileNetV2'
        winner_acc = mobilenet_results['test_accuracy']
    else:
        winner = 'Vision Transformer'
        winner_acc = vit_results['test_accuracy']
    
    print(f"\n🏆 Best Model: {winner} (Accuracy: {winner_acc:.2%})")
    print("\n✅ All models ready for production use!")

if __name__ == "__main__":
    main()
