"""
STEP 3: Generate Synthetic Tampered Images

Since we have very few Aadhaar fakes (13) compared to real (184),
we'll generate synthetic forgeries to balance the dataset.

Tampering techniques:
1. Text overlay with fake information
2. Image patches/blurring
3. Color/contrast modifications  
4. Noise injection
5. Rotation/perspective changes
6. Copy-paste regions

This creates realistic forgeries for training.
"""
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import glob

# Configuration
REFINED_ROOT = 'data/refined'
TARGET_BALANCE_RATIO = 1.0  # 1:1 real to fake

def apply_text_overlay(img):
    """Add fake text overlay to simulate tampering"""
    draw = ImageDraw.Draw(img)
    width, height = img.size
    
    # Generate fake text
    fake_texts = [
        "Name: Fake Person",
        "DOB: 01/01/1990",
        "ID: 1234 5678 9012",
        "TAMPERED",
        "Modified: 2024"
    ]
    
    text = random.choice(fake_texts)
    x = random.randint(50, width - 200)
    y = random.randint(50, height - 50)
    
    # Random color
    color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    draw.text((x, y), text, fill=color)
    
    return img

def apply_blur_patch(img):
    """Add blurred patches to simulate tampering"""
    width, height = img.size
    
    # Random patch
    patch_w = random.randint(50, 150)
    patch_h = random.randint(30, 80)
    x1 = random.randint(0, width - patch_w)
    y1 = random.randint(0, height - patch_h)
    x2 = x1 + patch_w
    y2 = y1 + patch_h
    
    # Extract and blur
    patch = img.crop((x1, y1, x2, y2))
    patch = patch.filter(ImageFilter.GaussianBlur(radius=10))
    img.paste(patch, (x1, y1))
    
    return img

def apply_color_shift(img):
    """Apply color/contrast changes"""
    # Random brightness
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.7, 1.3))
    
    # Random contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(random.uniform(0.7, 1.3))
    
    # Random color
    enhancer = ImageEnhance.Color(img)
    img = enhancer.enhance(random.uniform(0.8, 1.2))
    
    return img

def apply_noise(img):
    """Add random noise"""
    img_array = np.array(img)
    noise = np.random.randint(-30, 30, img_array.shape, dtype=np.int16)
    img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(img_array)

def apply_rotation(img):
    """Apply slight rotation"""
    angle = random.uniform(-5, 5)
    return img.rotate(angle, fillcolor=(255, 255, 255))

def generate_tampered_image(source_path, tampering_types=None):
    """
    Generate a tampered version of the source image.
    """
    if tampering_types is None:
        tampering_types = ['text', 'blur', 'color', 'noise', 'rotation']
    
    img = Image.open(source_path).convert('RGB')
    
    # Apply 1-3 random tampering techniques
    num_techniques = random.randint(1, 3)
    techniques = random.sample(tampering_types, num_techniques)
    
    for technique in techniques:
        if technique == 'text':
            img = apply_text_overlay(img)
        elif technique == 'blur':
            img = apply_blur_patch(img)
        elif technique == 'color':
            img = apply_color_shift(img)
        elif technique == 'noise':
            img = apply_noise(img)
        elif technique == 'rotation':
            img = apply_rotation(img)
    
    return img

def generate_synthetic_forgeries(doc_type='aadhaar', target_count=None):
    """
    Generate synthetic forgeries for a document type.
    """
    print(f"\n{'='*70}")
    print(f"Generating Synthetic Forgeries: {doc_type.upper()}")
    print(f"{'='*70}")
    
    real_dir = os.path.join(REFINED_ROOT, doc_type, 'real')
    fake_dir = os.path.join(REFINED_ROOT, doc_type, 'fake')
    
    # Get real images
    real_images = glob.glob(os.path.join(real_dir, '*.*'))
    existing_fakes = glob.glob(os.path.join(fake_dir, '*.*'))
    
    real_count = len(real_images)
    fake_count = len(existing_fakes)
    
    print(f"\n📊 Current state:")
    print(f"   Real: {real_count} images")
    print(f"   Fake: {fake_count} images (existing)")
    
    if target_count is None:
        target_count = int(real_count * TARGET_BALANCE_RATIO)
    
    needed = target_count - fake_count
    
    if needed <= 0:
        print(f"\n✅ Already balanced! No generation needed.")
        return fake_count
    
    print(f"\n🎯 Target: {target_count} fake images")
    print(f"   Need to generate: {needed} synthetic forgeries")
    
    # Generate synthetic forgeries
    generated = 0
    for i in range(needed):
        # Pick random real image as source
        source_img = random.choice(real_images)
        source_name = os.path.basename(source_img)
        
        # Generate tampered version
        tampered_img = generate_tampered_image(source_img)
        
        # Save with unique name
        output_name = f"synthetic_fake_{i+1:04d}_{source_name}"
        output_path = os.path.join(fake_dir, output_name)
        tampered_img.save(output_path)
        
        generated += 1
        
        if (generated % 50 == 0) or (generated == needed):
            print(f"   Generated: {generated}/{needed} images...")
    
    print(f"\n✅ Generated {generated} synthetic forgeries")
    print(f"   Total fakes now: {fake_count + generated}")
    
    return fake_count + generated

def main():
    print("\n" + "=" * 70)
    print("SYNTHETIC FORGERY GENERATION")
    print("=" * 70)
    
    results = {}
    
    # Generate for Aadhaar
    aadhaar_final = generate_synthetic_forgeries('aadhaar')
    results['aadhaar'] = aadhaar_final
    
    # Generate for PAN (if needed)
    pan_real = len(glob.glob(os.path.join(REFINED_ROOT, 'pan', 'real', '*.*')))
    pan_fake = len(glob.glob(os.path.join(REFINED_ROOT, 'pan', 'fake', '*.*')))
    
    if pan_fake < pan_real:
        pan_final = generate_synthetic_forgeries('pan')
        results['pan'] = pan_final
    else:
        print(f"\n✅ PAN already balanced ({pan_fake} fakes for {pan_real} real)")
        results['pan'] = pan_fake
    
    # Summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    
    for doc_type, fake_count in results.items():
        real_count = len(glob.glob(os.path.join(REFINED_ROOT, doc_type, 'real', '*.*')))
        print(f"\n{doc_type.upper()}:")
        print(f"  Real: {real_count:4d} images")
        print(f"  Fake: {fake_count:4d} images")
        ratio = real_count / fake_count if fake_count > 0 else 0
        print(f"  Ratio: 1:{ratio:.2f}")
    
    print("\n" + "=" * 70)
    print("✅ Synthetic forgery generation complete!")
    print("\n💡 Next step: Run create_final_split.py to create train/val/test splits")
    print("=" * 70)

if __name__ == '__main__':
    main()
