"""
Dataset Integrity Verification Script
Checks for data leakage, duplicates, and other issues that could cause inflated accuracy
"""

import os
import hashlib
from pathlib import Path
from collections import defaultdict
import json
from PIL import Image
import imagehash

def calculate_file_hash(filepath):
    """Calculate MD5 hash of file contents"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def calculate_perceptual_hash(filepath):
    """Calculate perceptual hash to detect similar images"""
    try:
        img = Image.open(filepath)
        return str(imagehash.average_hash(img))
    except Exception as e:
        print(f"Error hashing {filepath}: {e}")
        return None

def check_data_leakage():
    """Check if same images appear in train/val/test splits"""
    print("=" * 80)
    print("DATASET INTEGRITY CHECK - DATA LEAKAGE DETECTION")
    print("=" * 80)
    
    splits = ['train', 'val', 'test']
    classes = ['real', 'fake']
    
    # Store hashes for each split
    split_hashes = defaultdict(lambda: defaultdict(set))
    split_perceptual = defaultdict(lambda: defaultdict(set))
    split_files = defaultdict(lambda: defaultdict(list))
    
    base_path = Path('data/final')
    
    # Calculate hashes for all files
    print("\n1️⃣ Calculating file hashes...")
    for split in splits:
        for cls in classes:
            folder = base_path / split / cls
            if not folder.exists():
                print(f"⚠️  WARNING: {folder} does not exist!")
                continue
            
            files = list(folder.glob('*.png')) + list(folder.glob('*.jpg')) + list(folder.glob('*.jpeg'))
            print(f"   {split}/{cls}: {len(files)} files")
            
            for filepath in files:
                # Exact file hash
                file_hash = calculate_file_hash(filepath)
                split_hashes[split][cls].add(file_hash)
                
                # Perceptual hash (detects similar images)
                perceptual = calculate_perceptual_hash(filepath)
                if perceptual:
                    split_perceptual[split][cls].add(perceptual)
                
                split_files[split][cls].append({
                    'filename': filepath.name,
                    'hash': file_hash,
                    'perceptual': perceptual
                })
    
    # Check for exact duplicates within each split
    print("\n2️⃣ Checking for duplicates within splits...")
    duplicates_within = {}
    for split in splits:
        for cls in classes:
            files_info = split_files[split][cls]
            hash_to_files = defaultdict(list)
            for info in files_info:
                hash_to_files[info['hash']].append(info['filename'])
            
            duplicates = {h: files for h, files in hash_to_files.items() if len(files) > 1}
            if duplicates:
                duplicates_within[f"{split}/{cls}"] = duplicates
                print(f"   ❌ {split}/{cls}: Found {len(duplicates)} duplicate sets")
                for hash_val, filenames in list(duplicates.items())[:3]:  # Show first 3
                    print(f"      - {filenames}")
            else:
                print(f"   ✅ {split}/{cls}: No duplicates")
    
    # Check for leakage between splits (exact matches)
    print("\n3️⃣ Checking for data leakage (exact file matches)...")
    leakage_found = False
    
    for cls in classes:
        train_hashes = set(info['hash'] for info in split_files['train'][cls])
        val_hashes = set(info['hash'] for info in split_files['val'][cls])
        test_hashes = set(info['hash'] for info in split_files['test'][cls])
        
        # Train-Val overlap
        train_val_overlap = train_hashes & val_hashes
        if train_val_overlap:
            print(f"   ❌ {cls}: {len(train_val_overlap)} images in BOTH train and val!")
            leakage_found = True
            # Find filenames
            for info in split_files['train'][cls]:
                if info['hash'] in train_val_overlap:
                    print(f"      - {info['filename']}")
                    break
        else:
            print(f"   ✅ {cls}: No train-val overlap")
        
        # Train-Test overlap
        train_test_overlap = train_hashes & test_hashes
        if train_test_overlap:
            print(f"   ❌ {cls}: {len(train_test_overlap)} images in BOTH train and test!")
            leakage_found = True
            for info in split_files['train'][cls]:
                if info['hash'] in train_test_overlap:
                    print(f"      - {info['filename']}")
                    break
        else:
            print(f"   ✅ {cls}: No train-test overlap")
        
        # Val-Test overlap
        val_test_overlap = val_hashes & test_hashes
        if val_test_overlap:
            print(f"   ❌ {cls}: {len(val_test_overlap)} images in BOTH val and test!")
            leakage_found = True
            for info in split_files['val'][cls]:
                if info['hash'] in val_test_overlap:
                    print(f"      - {info['filename']}")
                    break
        else:
            print(f"   ✅ {cls}: No val-test overlap")
    
    # Check for perceptual similarity (near-duplicates)
    print("\n4️⃣ Checking for perceptual similarity (near-duplicates)...")
    
    for cls in classes:
        train_perceptual = set(info['perceptual'] for info in split_files['train'][cls] if info['perceptual'])
        val_perceptual = set(info['perceptual'] for info in split_files['val'][cls] if info['perceptual'])
        test_perceptual = set(info['perceptual'] for info in split_files['test'][cls] if info['perceptual'])
        
        train_val_similar = train_perceptual & val_perceptual
        train_test_similar = train_perceptual & test_perceptual
        val_test_similar = val_perceptual & test_perceptual
        
        if train_val_similar:
            print(f"   ⚠️  {cls}: {len(train_val_similar)} perceptually similar images in train-val")
        if train_test_similar:
            print(f"   ⚠️  {cls}: {len(train_test_similar)} perceptually similar images in train-test")
        if val_test_similar:
            print(f"   ⚠️  {cls}: {len(val_test_similar)} perceptually similar images in val-test")
        
        if not (train_val_similar or train_test_similar or val_test_similar):
            print(f"   ✅ {cls}: No perceptually similar images between splits")
    
    # Generate report
    report = {
        'total_images': {
            split: {cls: len(split_files[split][cls]) for cls in classes}
            for split in splits
        },
        'duplicates_within_splits': duplicates_within,
        'data_leakage': leakage_found,
        'summary': {
            'train_total': sum(len(split_files['train'][cls]) for cls in classes),
            'val_total': sum(len(split_files['val'][cls]) for cls in classes),
            'test_total': sum(len(split_files['test'][cls]) for cls in classes),
        }
    }
    
    # Save report
    output_path = Path('outputs/dataset_analysis/integrity_check.json')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 Report saved to: {output_path}")
    
    return leakage_found, duplicates_within

def check_image_properties():
    """Check if images have suspicious properties (all same size, too simple, etc.)"""
    print("\n" + "=" * 80)
    print("IMAGE PROPERTIES ANALYSIS")
    print("=" * 80)
    
    base_path = Path('data/final')
    splits = ['train', 'val', 'test']
    classes = ['real', 'fake']
    
    properties = defaultdict(lambda: defaultdict(list))
    
    print("\n1️⃣ Analyzing image properties...")
    for split in splits:
        for cls in classes:
            folder = base_path / split / cls
            if not folder.exists():
                continue
            
            files = list(folder.glob('*.png')) + list(folder.glob('*.jpg')) + list(folder.glob('*.jpeg'))
            
            for filepath in files[:50]:  # Sample first 50 to save time
                try:
                    img = Image.open(filepath)
                    properties[split][cls].append({
                        'size': img.size,
                        'mode': img.mode,
                        'format': img.format,
                    })
                except Exception as e:
                    print(f"   Error reading {filepath}: {e}")
    
    # Analyze patterns
    print("\n2️⃣ Looking for suspicious patterns...")
    for split in splits:
        for cls in classes:
            if not properties[split][cls]:
                continue
            
            sizes = [p['size'] for p in properties[split][cls]]
            modes = [p['mode'] for p in properties[split][cls]]
            
            # Check if all images are same size
            unique_sizes = set(sizes)
            if len(unique_sizes) == 1:
                print(f"   ⚠️  {split}/{cls}: ALL images are same size {list(unique_sizes)[0]}")
            else:
                print(f"   ✅ {split}/{cls}: {len(unique_sizes)} different sizes")
            
            # Check color modes
            unique_modes = set(modes)
            if len(unique_modes) == 1 and 'RGB' not in unique_modes:
                print(f"   ⚠️  {split}/{cls}: All images are {list(unique_modes)[0]} mode")
            else:
                print(f"   ✅ {split}/{cls}: Modes: {unique_modes}")

def check_filenames_for_patterns():
    """Check if filenames contain revealing patterns (e.g., 'fake_001.jpg')"""
    print("\n" + "=" * 80)
    print("FILENAME PATTERN ANALYSIS")
    print("=" * 80)
    
    base_path = Path('data/final')
    splits = ['train', 'val', 'test']
    classes = ['real', 'fake']
    
    suspicious_patterns = ['fake', 'real', 'tamper', 'forged', 'synthetic', 'augmented']
    
    print("\n1️⃣ Checking for revealing filename patterns...")
    for split in splits:
        for cls in classes:
            folder = base_path / split / cls
            if not folder.exists():
                continue
            
            files = list(folder.glob('*.png')) + list(folder.glob('*.jpg')) + list(folder.glob('*.jpeg'))
            
            suspicious_files = []
            for filepath in files:
                filename_lower = filepath.name.lower()
                for pattern in suspicious_patterns:
                    if pattern in filename_lower:
                        suspicious_files.append((filepath.name, pattern))
                        break
            
            if suspicious_files:
                print(f"   ⚠️  {split}/{cls}: {len(suspicious_files)} files with suspicious names")
                for fname, pattern in suspicious_files[:5]:  # Show first 5
                    print(f"      - {fname} (contains '{pattern}')")
            else:
                print(f"   ✅ {split}/{cls}: No suspicious filenames")

def main():
    print("\n🔍 COMPREHENSIVE DATASET INTEGRITY VERIFICATION")
    print("This will help identify why we got 99% accuracy\n")
    
    # Check 1: Data leakage
    leakage_found, duplicates = check_data_leakage()
    
    # Check 2: Image properties
    check_image_properties()
    
    # Check 3: Filename patterns
    check_filenames_for_patterns()
    
    # Final summary
    print("\n" + "=" * 80)
    print("SUMMARY & RECOMMENDATIONS")
    print("=" * 80)
    
    if leakage_found:
        print("\n❌ CRITICAL ISSUE: Data leakage detected!")
        print("   → Same images appear in train and test sets")
        print("   → This explains the 99% accuracy (model memorized test images)")
        print("   → SOLUTION: Re-run data splitting with proper isolation")
    
    if duplicates:
        print("\n⚠️  WARNING: Duplicate images found within splits")
        print("   → This reduces effective dataset size")
        print("   → SOLUTION: Remove duplicates before training")
    
    print("\n📋 NEXT STEPS:")
    print("   1. Review outputs/dataset_analysis/integrity_check.json")
    print("   2. If leakage found, re-run prepare_dataset.py and create_final_split_v2.py")
    print("   3. Test model on completely new images (not from dataset)")
    print("   4. Check if model is learning features or memorizing patterns")

if __name__ == "__main__":
    main()
