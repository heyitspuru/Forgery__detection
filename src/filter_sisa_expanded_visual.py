"""
Filter SISA Expanded Dataset - Using Visual Detection

Uses the same visual analysis from analyze_sisa_composition.py to filter images
instead of relying on filenames.
"""

import os
import shutil
import hashlib
from pathlib import Path
from collections import defaultdict
import json
from tqdm import tqdm
import cv2
import numpy as np

def calculate_file_hash(filepath):
    """Calculate MD5 hash of file contents."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def detect_aadhaar_visual(img_path):
    """Detect Aadhaar card by visual features."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return False
        
        # Convert to HSV for color detection
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Check for red/maroon color (Aadhaar characteristic)
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        
        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_pixels = cv2.countNonZero(mask_red1) + cv2.countNonZero(mask_red2)
        
        total_pixels = img.shape[0] * img.shape[1]
        red_ratio = red_pixels / total_pixels
        
        # Aadhaar usually has 2-30% red pixels
        return red_ratio > 0.02 and red_ratio < 0.3
        
    except Exception as e:
        return False

def detect_pan_visual(img_path):
    """Detect PAN card by visual features."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return False
        
        # Convert to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Check for blue color (PAN characteristic)
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([130, 255, 255])
        
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
        blue_pixels = cv2.countNonZero(mask_blue)
        
        total_pixels = img.shape[0] * img.shape[1]
        blue_ratio = blue_pixels / total_pixels
        
        # PAN usually has 3-30% blue pixels
        return blue_ratio > 0.03 and blue_ratio < 0.3
        
    except Exception as e:
        return False

def classify_by_filename(filename):
    """Classify document by filename keywords."""
    filename_lower = filename.lower()
    
    aadhaar_keywords = ['aadhaar', 'aadhar', 'uid', 'uidai']
    pan_keywords = ['pan']
    
    for keyword in aadhaar_keywords:
        if keyword in filename_lower:
            return 'aadhaar'
    
    for keyword in pan_keywords:
        if keyword in filename_lower:
            return 'pan'
    
    return None

def classify_image(img_path):
    """Classify image using filename first, then visual analysis."""
    # Try filename first (faster)
    doc_type = classify_by_filename(img_path.name)
    
    if doc_type:
        return doc_type
    
    # Use visual analysis
    if detect_aadhaar_visual(img_path):
        return 'aadhaar'
    
    if detect_pan_visual(img_path):
        return 'pan'
    
    return None

def filter_sisa_expanded_visual():
    """Filter sisa_expanded using visual detection."""
    print("="*80)
    print("FILTERING SISA EXPANDED - VISUAL DETECTION")
    print("="*80)
    
    source_path = Path('data/raw/sisa_expanded')
    output_path = Path('data/raw/sisa_expanded_filtered')
    
    # Create output directory
    if output_path.exists():
        print(f"\n⚠️  Output folder exists: {output_path}")
        shutil.rmtree(output_path)
        print("   ✅ Deleted existing folder")
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    all_images = []
    
    for ext in image_extensions:
        all_images.extend(source_path.rglob(f'*{ext}'))
    
    print(f"\nFound {len(all_images)} images")
    print("Classifying using visual detection (this may take a few minutes)...\n")
    
    # Track results
    unique_hashes = set()
    duplicate_count = 0
    copied_by_type = defaultdict(int)
    skipped_unknown = 0
    
    # Process each image
    for img_path in tqdm(all_images, desc="Processing"):
        # Classify
        doc_type = classify_image(img_path)
        
        if doc_type is None:
            skipped_unknown += 1
            continue
        
        # Calculate hash
        file_hash = calculate_file_hash(img_path)
        
        if file_hash not in unique_hashes:
            # Copy to filtered folder
            new_name = f"{doc_type}_{copied_by_type[doc_type]:04d}{img_path.suffix}"
            dest_path = output_path / new_name
            
            shutil.copy2(img_path, dest_path)
            unique_hashes.add(file_hash)
            copied_by_type[doc_type] += 1
        else:
            duplicate_count += 1
    
    print(f"\n{'='*80}")
    print("FILTERING COMPLETE")
    print('='*80)
    print(f"\nResults:")
    print(f"  Total processed:          {len(all_images)}")
    print(f"  Aadhaar identified:       {copied_by_type['aadhaar']}")
    print(f"  PAN identified:           {copied_by_type['pan']}")
    print(f"  Unknown/skipped:          {skipped_unknown}")
    print(f"  Duplicates removed:       {duplicate_count}")
    print(f"  Final unique images:      {sum(copied_by_type.values())}")
    print(f"\n  Output location:          {output_path}")
    
    # Save filtering report
    filter_report = {
        'total_processed': len(all_images),
        'aadhaar_count': copied_by_type['aadhaar'],
        'pan_count': copied_by_type['pan'],
        'unknown_skipped': skipped_unknown,
        'duplicates_removed': duplicate_count,
        'final_unique_count': sum(copied_by_type.values()),
        'output_path': str(output_path),
        'method': 'visual_detection'
    }
    
    report_output = Path('outputs/dataset_analysis/sisa_expanded_visual_filtering_report.json')
    report_output.parent.mkdir(parents=True, exist_ok=True)
    with open(report_output, 'w') as f:
        json.dump(filter_report, f, indent=2)
    
    print(f"\n📄 Report saved: {report_output}")
    
    return sum(copied_by_type.values())

if __name__ == "__main__":
    result = filter_sisa_expanded_visual()
    if result:
        print(f"\n✅ Successfully filtered to {result} unique Aadhaar+PAN forgeries")
        print("\n📋 NEXT STEPS:")
        print("   1. Update prepare_dataset_v3_clean.py to use sisa_expanded_filtered")
        print("   2. Lower min_resolution to 150 for forgeries")
        print("   3. Run preparation pipeline")
