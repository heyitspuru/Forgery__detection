"""
Production Inference Script
Use trained model to predict if a document is real or fake
"""

import os
import sys
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import argparse

class ForgeryDetector:
    """Production-ready forgery detection model"""
    
    def __init__(self, model_path='models/mobilenetv2_clean.keras'):
        """Initialize detector with trained model"""
        # Get project root (parent of src directory)
        self.project_root = Path(__file__).parent.parent.absolute()
        self.model_path = self.project_root / model_path
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        print(f"Loading model from: {self.model_path}")
        self.model = keras.models.load_model(self.model_path)
        print("✅ Model loaded successfully")
        
        self.img_size = (224, 224)
        self.class_names = ['FAKE', 'REAL']
    
    def preprocess_image(self, image_path):
        """Preprocess image for model input"""
        # Load image
        img = Image.open(image_path)
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize
        img = img.resize(self.img_size)
        
        # Convert to array and normalize
        img_array = np.array(img) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image_path, verbose=True):
        """Predict if document is real or fake"""
        # Preprocess
        img_array = self.preprocess_image(image_path)
        
        # Predict
        prediction = self.model.predict(img_array, verbose=0)
        confidence = float(prediction[0][0])
        
        # Interpret
        if confidence > 0.5:
            predicted_class = 'REAL'
            class_confidence = confidence
        else:
            predicted_class = 'FAKE'
            class_confidence = 1 - confidence
        
        result = {
            'image_path': str(image_path),
            'prediction': predicted_class,
            'confidence': class_confidence,
            'raw_score': confidence,
            'interpretation': self._get_interpretation(predicted_class, class_confidence)
        }
        
        if verbose:
            self._print_result(result)
        
        return result
    
    def _get_interpretation(self, pred_class, confidence):
        """Get human-readable interpretation"""
        if confidence >= 0.90:
            return f"High confidence: Document is {pred_class.lower()}"
        elif confidence >= 0.70:
            return f"Medium confidence: Document appears {pred_class.lower()}"
        else:
            return f"Low confidence: Uncertain, manual review recommended"
    
    def _print_result(self, result):
        """Print formatted result"""
        print("\n" + "="*70)
        print("🔍 FORGERY DETECTION RESULT")
        print("="*70)
        print(f"\n📄 Image: {Path(result['image_path']).name}")
        print(f"\n🎯 Prediction: {result['prediction']}")
        print(f"📊 Confidence: {result['confidence']:.2%}")
        print(f"💡 Interpretation: {result['interpretation']}")
        
        # Visual confidence bar
        bar_length = int(result['confidence'] * 40)
        bar = '█' * bar_length + '░' * (40 - bar_length)
        print(f"\n{bar} {result['confidence']:.1%}")
        
        print("\n" + "="*70)
    
    def batch_predict(self, image_paths):
        """Predict for multiple images"""
        results = []
        
        print(f"\n🔍 Processing {len(image_paths)} images...")
        print("="*70)
        
        for i, image_path in enumerate(image_paths, 1):
            print(f"\n[{i}/{len(image_paths)}] Processing: {Path(image_path).name}")
            try:
                result = self.predict(image_path, verbose=False)
                results.append(result)
                print(f"   ✅ {result['prediction']} ({result['confidence']:.1%} confidence)")
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
                results.append({
                    'image_path': str(image_path),
                    'error': str(e)
                })
        
        # Summary
        print("\n" + "="*70)
        print("📊 BATCH PREDICTION SUMMARY")
        print("="*70)
        
        successful = [r for r in results if 'prediction' in r]
        fake_count = sum(1 for r in successful if r['prediction'] == 'FAKE')
        real_count = sum(1 for r in successful if r['prediction'] == 'REAL')
        
        print(f"\nTotal processed: {len(results)}")
        print(f"✅ Successful: {len(successful)}")
        print(f"❌ Errors: {len(results) - len(successful)}")
        print(f"\n📊 Results:")
        print(f"   FAKE: {fake_count}")
        print(f"   REAL: {real_count}")
        
        return results

def main():
    """Command-line interface"""
    parser = argparse.ArgumentParser(
        description='Forgery Detection - Predict if document is real or fake'
    )
    parser.add_argument(
        'image_path',
        type=str,
        nargs='+',
        help='Path to image file(s) to analyze'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='models/mobilenetv2_clean.keras',
        help='Path to model file (default: models/mobilenetv2_clean.keras)'
    )
    
    args = parser.parse_args()
    
    # Initialize detector
    try:
        detector = ForgeryDetector(model_path=args.model)
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return 1
    
    # Single or batch prediction
    if len(args.image_path) == 1:
        try:
            detector.predict(args.image_path[0])
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return 1
    else:
        detector.batch_predict(args.image_path)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
