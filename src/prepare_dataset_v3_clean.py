"""
Dataset Preparation Pipeline V3 - CLEAN VERSION

Major improvements:
1. Uses filtered SISA (data/raw/sisa_filtered/) - only Aadhaar and PAN forgeries
2. Deduplicates images using file hashes before sampling
3. Quality filtering with proper thresholds
4. Balanced sampling (600 real, 600 fake)
5. Verification reports with hash tracking

Output: data/prepared_clean/
"""

import os
import shutil
import hashlib
from pathlib import Path
import cv2
import numpy as np
from collections import defaultdict
import json
from tqdm import tqdm
import random

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

# Configuration
CONFIG = {
    'target_per_class': 600,  # 600 real + 600 fake = 1200 total
    
    # Quality thresholds
    'min_resolution': 150,  # Lowered from 200 to 150 for forgeries (often lower quality)
    'min_blur_score': 50,  # Minimum blur score (Laplacian variance)
    'min_contrast': 25,  # Minimum std dev
    'min_brightness': 30,  # Minimum mean pixel value
    'max_brightness': 230,  # Maximum mean pixel value
    
    # Paths - UPDATED TO USE EXPANDED FILTERED SISA
    'raw_real_path': 'data/raw/aadhaar_pan',
    'raw_fake_path': 'data/raw/sisa_expanded_filtered',  # ← USING EXPANDED FILTERED VERSION (638 images)
    'output_path': 'data/prepared_clean',
    'backup_path': 'data/backup_prepared_clean'
}

def calculate_file_hash(filepath):
    """Calculate MD5 hash of file contents for duplicate detection."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

class ImageQualityFilter:
    """Filter images based on quality metrics."""
    
    def __init__(self, config):
        self.config = config
        
    def calculate_metrics(self, image_path):
        """Calculate quality metrics for an image."""
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return None
            
            h, w = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            metrics = {
                'width': w,
                'height': h,
                'min_dimension': min(w, h),
                'blur_score': cv2.Laplacian(gray, cv2.CV_64F).var(),
                'contrast': gray.std(),
                'brightness': gray.mean()
            }
            
            return metrics
            
        except Exception as e:
            return None
    
    def passes_quality_check(self, metrics):
        """Check if image passes quality thresholds."""
        if metrics is None:
            return False, {}
        
        checks = {
            'resolution': metrics['min_dimension'] >= self.config['min_resolution'],
            'blur': metrics['blur_score'] >= self.config['min_blur_score'],
            'contrast': metrics['contrast'] >= self.config['min_contrast'],
            'brightness': (self.config['min_brightness'] <= metrics['brightness'] <= 
                          self.config['max_brightness'])
        }
        
        return all(checks.values()), checks

def deduplicate_images(image_paths, desc="Deduplicating"):
    """Remove duplicate images using file hashes."""
    print(f"\n{desc}...")
    print(f"  Input: {len(image_paths)} images")
    
    unique_images = {}  # hash -> path
    duplicates = defaultdict(list)  # hash -> [paths]
    
    for img_path in tqdm(image_paths, desc="  Calculating hashes"):
        file_hash = calculate_file_hash(img_path)
        
        if file_hash not in unique_images:
            unique_images[file_hash] = img_path
        else:
            duplicates[file_hash].append(img_path)
    
    print(f"  Output: {len(unique_images)} unique images")
    print(f"  Removed: {len(image_paths) - len(unique_images)} duplicates")
    
    if duplicates:
        print(f"  Duplicate sets: {len(duplicates)}")
        # Show a few examples
        for i, (hash_val, paths) in enumerate(list(duplicates.items())[:3]):
            original = unique_images[hash_val]
            print(f"    - {original.name} == {paths[0].name}")
    
    return list(unique_images.values()), list(unique_images.keys())

def scan_and_filter_images(source_path, class_name, quality_filter):
    """Scan directory, deduplicate, and filter by quality."""
    print(f"\n{'='*70}")
    print(f"Processing {class_name.upper()} images from: {source_path}")
    print('='*70)
    
    source_dir = Path(source_path)
    
    if not source_dir.exists():
        print(f"❌ ERROR: {source_path} does not exist!")
        return []
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    all_images = []
    
    for ext in image_extensions:
        all_images.extend(source_dir.rglob(f'*{ext}'))
    
    print(f"\nFound {len(all_images)} total images")
    
    # Step 1: Deduplicate
    unique_images, unique_hashes = deduplicate_images(all_images, "Deduplicating")
    
    # Step 2: Quality filtering
    print(f"\nQuality filtering...")
    passed_images = []
    quality_stats = defaultdict(int)
    
    for img_path in tqdm(unique_images, desc="  Checking quality"):
        metrics = quality_filter.calculate_metrics(img_path)
        passes, checks = quality_filter.passes_quality_check(metrics)
        
        if passes:
            passed_images.append({
                'path': img_path,
                'metrics': metrics,
                'hash': calculate_file_hash(img_path)
            })
            quality_stats['passed'] += 1
        else:
            quality_stats['failed'] += 1
            # Track which check failed
            for check_name, check_result in checks.items():
                if not check_result:
                    quality_stats[f'failed_{check_name}'] += 1
    
    print(f"\nQuality Results:")
    print(f"  Passed:  {quality_stats['passed']} ({quality_stats['passed']/len(unique_images)*100:.1f}%)")
    print(f"  Failed:  {quality_stats['failed']} ({quality_stats['failed']/len(unique_images)*100:.1f}%)")
    
    if quality_stats['failed'] > 0:
        print(f"\n  Failure reasons:")
        for key, count in quality_stats.items():
            if key.startswith('failed_') and key != 'failed':
                reason = key.replace('failed_', '')
                print(f"    - {reason}: {count}")
    
    return passed_images

def create_balanced_dataset(real_images, fake_images, config):
    """Create balanced dataset with target size."""
    print(f"\n{'='*70}")
    print("Creating Balanced Dataset")
    print('='*70)
    
    target_per_class = config['target_per_class']
    
    print(f"\nTarget:")
    print(f"  Real images: {target_per_class}")
    print(f"  Fake images: {target_per_class}")
    print(f"  Total:       {target_per_class * 2}")
    print()
    
    print(f"Available:")
    print(f"  Real images: {len(real_images)}")
    print(f"  Fake images: {len(fake_images)}")
    print()
    
    # Sample real images
    if len(real_images) >= target_per_class:
        selected_real = random.sample(real_images, target_per_class)
        print(f"✅ Real: Selected {target_per_class} from {len(real_images)} available")
    else:
        selected_real = real_images
        print(f"⚠️  Real: Only {len(real_images)} available (less than target {target_per_class})")
    
    # Sample fake images
    if len(fake_images) >= target_per_class:
        selected_fake = random.sample(fake_images, target_per_class)
        print(f"✅ Fake: Selected {target_per_class} from {len(fake_images)} available")
    else:
        selected_fake = fake_images
        print(f"⚠️  Fake: Only {len(fake_images)} available (less than target {target_per_class})")
    
    return selected_real, selected_fake

def copy_to_output(selected_real, selected_fake, output_path):
    """Copy selected images to output directory with neutral naming."""
    print(f"\n{'='*70}")
    print("Copying Images to Output")
    print('='*70)
    
    output_dir = Path(output_path)
    
    # Backup existing if present
    if output_dir.exists():
        backup_dir = Path(CONFIG['backup_path'])
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.move(str(output_dir), str(backup_dir))
        print(f"✅ Backed up existing dataset to: {backup_dir}")
    
    # Create output structure
    real_dir = output_dir / 'real'
    fake_dir = output_dir / 'fake'
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy real images with neutral names
    print(f"\nCopying {len(selected_real)} real images...")
    for i, img_data in enumerate(tqdm(selected_real, desc="  Real")):
        src = img_data['path']
        dst = real_dir / f"img_{i:04d}{src.suffix}"
        shutil.copy2(src, dst)
    
    # Copy fake images with neutral names
    print(f"\nCopying {len(selected_fake)} fake images...")
    for i, img_data in enumerate(tqdm(selected_fake, desc="  Fake")):
        src = img_data['path']
        dst = fake_dir / f"img_{i:04d}{src.suffix}"
        shutil.copy2(src, dst)
    
    print(f"\n✅ Output saved to: {output_path}")
    print(f"   Real: {len(selected_real)} images")
    print(f"   Fake: {len(selected_fake)} images")
    print(f"   Total: {len(selected_real) + len(selected_fake)} images")
    
    return output_dir

def generate_verification_report(real_images, fake_images, output_dir):
    """Generate detailed verification report with hashes."""
    print(f"\n{'='*70}")
    print("Generating Verification Report")
    print('='*70)
    
    report = {
        'timestamp': str(np.datetime64('now')),
        'config': CONFIG,
        'summary': {
            'total_images': len(real_images) + len(fake_images),
            'real_count': len(real_images),
            'fake_count': len(fake_images),
            'balance': len(real_images) / (len(real_images) + len(fake_images)),
        },
        'real_hashes': [img['hash'] for img in real_images],
        'fake_hashes': [img['hash'] for img in fake_images],
        'quality_thresholds': {
            'min_resolution': CONFIG['min_resolution'],
            'min_blur_score': CONFIG['min_blur_score'],
            'min_contrast': CONFIG['min_contrast'],
            'brightness_range': [CONFIG['min_brightness'], CONFIG['max_brightness']]
        }
    }
    
    # Check for duplicates in final selection (should be 0)
    all_hashes = report['real_hashes'] + report['fake_hashes']
    unique_hashes = set(all_hashes)
    
    if len(all_hashes) != len(unique_hashes):
        print(f"⚠️  WARNING: Found {len(all_hashes) - len(unique_hashes)} duplicates in final selection!")
    else:
        print(f"✅ No duplicates in final selection")
    
    # Check for cross-contamination (real hash appearing in fake, or vice versa)
    real_hash_set = set(report['real_hashes'])
    fake_hash_set = set(report['fake_hashes'])
    overlap = real_hash_set & fake_hash_set
    
    if overlap:
        print(f"❌ CRITICAL: {len(overlap)} images appear in BOTH real and fake!")
    else:
        print(f"✅ No cross-contamination between real and fake")
    
    # Save report
    report_path = Path('outputs/dataset_analysis/preparation_report_clean.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 Verification report saved: {report_path}")
    
    return report

def main():
    print("\n" + "="*80)
    print("DATASET PREPARATION V3 - CLEAN PIPELINE")
    print("="*80)
    print("\nKey Improvements:")
    print("  ✅ Uses filtered SISA (only Aadhaar+PAN forgeries)")
    print("  ✅ Deduplicates using file hashes")
    print("  ✅ Quality filtering with proper thresholds")
    print("  ✅ Neutral filenames (no class labels)")
    print("  ✅ Verification reports with hash tracking")
    print()
    
    # Initialize quality filter
    quality_filter = ImageQualityFilter(CONFIG)
    
    # Process real images
    real_images = scan_and_filter_images(
        CONFIG['raw_real_path'],
        'real',
        quality_filter
    )
    
    # Process fake images
    fake_images = scan_and_filter_images(
        CONFIG['raw_fake_path'],
        'fake',
        quality_filter
    )
    
    if not real_images or not fake_images:
        print("\n❌ ERROR: Insufficient images to proceed!")
        return
    
    # Create balanced dataset
    selected_real, selected_fake = create_balanced_dataset(
        real_images,
        fake_images,
        CONFIG
    )
    
    # Copy to output
    output_dir = copy_to_output(
        selected_real,
        selected_fake,
        CONFIG['output_path']
    )
    
    # Generate verification report
    report = generate_verification_report(
        selected_real,
        selected_fake,
        output_dir
    )
    
    print("\n" + "="*80)
    print("PREPARATION COMPLETE!")
    print("="*80)
    print(f"\n✅ Clean dataset created:")
    print(f"   Location: {CONFIG['output_path']}")
    print(f"   Real: {len(selected_real)} unique images")
    print(f"   Fake: {len(selected_fake)} unique images")
    print(f"   Total: {len(selected_real) + len(selected_fake)} images")
    print(f"   Balance: {len(selected_real)/(len(selected_real)+len(selected_fake))*100:.1f}% real")
    print()
    print("📋 NEXT STEP:")
    print("   python src/create_final_split_v3_verified.py")

if __name__ == "__main__":
    main()
