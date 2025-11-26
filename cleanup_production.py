"""
Production Pipeline Cleanup Script
Removes unnecessary files and organizes codebase for production deployment
"""

import os
import shutil
from pathlib import Path

# Files and directories to remove
CLEANUP_CONFIG = {
    'root_files_to_remove': [
        'analyze_current_dataset.py',
        'analyze_raw_additions.py',
        'check_training_status.py',
        'CLEAN_PIPELINE_SUMMARY.md',
        'DATASET_ANALYSIS_REPORT.md',
        'DATASET_ISSUES_REPORT.md',
        'FINAL_RESULTS_ANALYSIS.md',
        'RAW_ADDITIONS_IMPACT_REPORT.md',
        'TRAINING_IN_PROGRESS.md',
        'TRAINING_PROGRESS_EPOCH8.md',
    ],
    
    'src_files_to_remove': [
        'analyze_dataset_quality.py',
        'analyze_sisa_content.py',
        'analyze_training_results.py',
        'check_prepared_duplicates.py',
        'clean_dataset.py',
        'compare_models.py',
        'compare_models_simple.py',
        'create_final_split.py',
        'create_final_split_v2.py',
        'expand_sisa_dataset.py',
        'filter_sisa_expanded.py',
        'filter_sisa_relevant.py',
        'find_optimal_threshold.py',
        'hyperparameter_search.py',
        'organize_filtered_dataset.py',
        'prepare_dataset.py',
        'run_hyperparameter_experiments.py',
        'train_clean_model.py',
        'train_expanded_model.py',
        'train_mobilenet_improved.py',
        'train_models.py',
        'train_vit_model.py',
    ],
    
    'src_files_to_keep': [
        'analyze_sisa_composition.py',  # Visual document classification
        'analyze_sisa_expanded_runner.py',  # SISA analysis
        'filter_sisa_expanded_visual.py',  # Visual filtering
        'prepare_dataset_v3_clean.py',  # Dataset preparation
        'create_final_split_v3_verified.py',  # Verified splitting
        'train_both_models.py',  # Model training
        'evaluate_clean_model.py',  # Model evaluation
        'verify_dataset_integrity.py',  # Integrity checks
        'generate_gradcam.py',  # Explainability
        'generate_synthetic_forgeries.py',  # Data augmentation
    ],
    
    'data_dirs_to_remove': [
        'backup_final',
        'backup_original',
        'backup_prepared',
        'backup_prepared_clean',
        'final',
        'prepared',
        'prepared_clean',
    ],
    
    'data_dirs_to_keep': [
        'final_clean',  # Production dataset
        'raw',  # Source data
    ],
    
    'models_to_remove': [
        'document_auth_mobilenet.keras',
        'mobilenet_best.keras',
        'mobilenet_expanded.keras',
        'vit_best.keras',
        'vit_final.keras',
        'experiments',
    ],
    
    'models_to_keep': [
        'mobilenetv2_clean.keras',  # Production model (best)
        'mobilenet_clean.keras',  # Backup
        'vit_clean.keras',  # Alternative model
    ],
}

def remove_file(filepath):
    """Remove a file if it exists"""
    if os.path.exists(filepath):
        os.remove(filepath)
        print(f"  ✅ Removed: {filepath}")
        return True
    return False

def remove_directory(dirpath):
    """Remove a directory if it exists"""
    if os.path.exists(dirpath):
        shutil.rmtree(dirpath)
        print(f"  ✅ Removed: {dirpath}")
        return True
    return False

def cleanup_codebase():
    """Main cleanup function"""
    project_root = Path(__file__).parent.absolute()
    
    print("="*70)
    print("🧹 CODEBASE CLEANUP - PRODUCTION READY")
    print("="*70)
    
    # Track statistics
    stats = {
        'files_removed': 0,
        'dirs_removed': 0,
        'space_saved_mb': 0
    }
    
    # 1. Clean root directory
    print("\n📁 Cleaning root directory...")
    for filename in CLEANUP_CONFIG['root_files_to_remove']:
        filepath = project_root / filename
        if remove_file(filepath):
            stats['files_removed'] += 1
    
    # 2. Clean src directory
    print("\n📁 Cleaning src directory...")
    src_dir = project_root / 'src'
    for filename in CLEANUP_CONFIG['src_files_to_remove']:
        filepath = src_dir / filename
        if remove_file(filepath):
            stats['files_removed'] += 1
    
    # Remove __pycache__
    pycache_dir = src_dir / '__pycache__'
    if remove_directory(pycache_dir):
        stats['dirs_removed'] += 1
    
    # 3. Clean data directory
    print("\n📁 Cleaning data directory...")
    data_dir = project_root / 'data'
    for dirname in CLEANUP_CONFIG['data_dirs_to_remove']:
        dirpath = data_dir / dirname
        if remove_directory(dirpath):
            stats['dirs_removed'] += 1
    
    # 4. Clean models directory
    print("\n📁 Cleaning models directory...")
    models_dir = project_root / 'models'
    for item in CLEANUP_CONFIG['models_to_remove']:
        item_path = models_dir / item
        if os.path.isdir(item_path):
            if remove_directory(item_path):
                stats['dirs_removed'] += 1
        elif os.path.isfile(item_path):
            if remove_file(item_path):
                stats['files_removed'] += 1
    
    # 5. Summary
    print("\n" + "="*70)
    print("📊 CLEANUP SUMMARY")
    print("="*70)
    print(f"  Files removed: {stats['files_removed']}")
    print(f"  Directories removed: {stats['dirs_removed']}")
    
    print("\n✅ REMAINING PRODUCTION FILES:")
    print("\n📝 Root Documentation:")
    print("  - README.md")
    print("  - PROJECT_WORKFLOW_SUMMARY.md")
    print("  - FINAL_MODEL_ANALYSIS.md")
    print("  - requirements.txt")
    
    print("\n🐍 Source Code (src/):")
    for filename in CLEANUP_CONFIG['src_files_to_keep']:
        print(f"  - {filename}")
    
    print("\n📊 Data (data/):")
    for dirname in CLEANUP_CONFIG['data_dirs_to_keep']:
        print(f"  - {dirname}/")
    
    print("\n🤖 Models (models/):")
    for filename in CLEANUP_CONFIG['models_to_keep']:
        print(f"  - {filename}")
    
    print("\n" + "="*70)
    print("✅ CLEANUP COMPLETE - CODEBASE IS PRODUCTION READY!")
    print("="*70)

if __name__ == "__main__":
    response = input("\n⚠️  This will permanently delete files. Continue? (yes/no): ")
    if response.lower() == 'yes':
        cleanup_codebase()
    else:
        print("❌ Cleanup cancelled.")
