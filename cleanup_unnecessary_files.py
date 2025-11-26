"""
Cleanup Unnecessary Files
Remove temporary and development files not needed for production
"""

import os
import shutil
from pathlib import Path

# Files/directories to remove
CLEANUP_CONFIG = {
    'root_files_to_remove': [
        'create_app.py',  # Temporary script used to create app.py
        'app_old_backup.py',  # Old backup if exists
        'cleanup_production.py',  # Already executed, no longer needed
    ],
    
    'output_subdirs_to_remove': [
        'experiments',  # Experimental outputs
        'threshold_analysis',  # Analysis artifacts
        'model_comparison',  # Comparison artifacts (we have the PNG)
    ],
    
    'keep_essential': [
        # Root files to keep
        'app.py',
        'run_production_pipeline.py',
        'requirements.txt',
        'requirements_streamlit.txt',
        'README.md',
        'README_PRODUCTION.md',
        'README_STREAMLIT.md',
        
        # Documentation to keep
        'FINAL_MODEL_ANALYSIS.md',
        'PROJECT_WORKFLOW_SUMMARY.md',
        'PRODUCTION_DEPLOYMENT_SUMMARY.md',
        'PRODUCTION_READY_CHECKLIST.md',
        
        # Essential directories
        'src',
        'models',
        'data',
        'outputs',
        '.venv',
        '.github',
    ]
}

def remove_file(file_path):
    """Remove a file if it exists"""
    try:
        if file_path.exists():
            file_path.unlink()
            print(f"  ✅ Removed: {file_path.name}")
            return True
        else:
            print(f"  ⚠️  Not found: {file_path.name}")
            return False
    except Exception as e:
        print(f"  ❌ Error removing {file_path.name}: {e}")
        return False

def remove_directory(dir_path):
    """Remove a directory if it exists"""
    try:
        if dir_path.exists() and dir_path.is_dir():
            shutil.rmtree(dir_path)
            print(f"  ✅ Removed directory: {dir_path.name}")
            return True
        else:
            print(f"  ⚠️  Not found: {dir_path.name}")
            return False
    except Exception as e:
        print(f"  ❌ Error removing {dir_path.name}: {e}")
        return False

def main():
    project_root = Path(__file__).parent
    
    print("=" * 80)
    print("🧹 CLEANUP UNNECESSARY FILES")
    print("=" * 80)
    print()
    
    files_removed = 0
    dirs_removed = 0
    
    # Remove root files
    print("📁 Cleaning root directory...")
    for filename in CLEANUP_CONFIG['root_files_to_remove']:
        file_path = project_root / filename
        if remove_file(file_path):
            files_removed += 1
    
    # Remove output subdirectories
    print("\n📁 Cleaning outputs directory...")
    outputs_dir = project_root / 'outputs'
    if outputs_dir.exists():
        for dirname in CLEANUP_CONFIG['output_subdirs_to_remove']:
            dir_path = outputs_dir / dirname
            if remove_directory(dir_path):
                dirs_removed += 1
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 CLEANUP SUMMARY")
    print("=" * 80)
    print(f"Files removed: {files_removed}")
    print(f"Directories removed: {dirs_removed}")
    print()
    
    # Show what remains
    print("✅ ESSENTIAL FILES RETAINED:")
    print()
    print("Root files:")
    for item in sorted(project_root.iterdir()):
        if item.is_file() and not item.name.startswith('.'):
            print(f"  - {item.name}")
    
    print("\nEssential directories:")
    for item in sorted(project_root.iterdir()):
        if item.is_dir() and not item.name.startswith('.') and item.name != '__pycache__':
            print(f"  - {item.name}/")
    
    print("\n✅ Cleanup completed successfully!")
    print("=" * 80)

if __name__ == "__main__":
    # Confirm before proceeding
    print("\n⚠️  This script will remove temporary and development files.")
    print("The following will be removed:")
    print("\nRoot files:")
    for f in CLEANUP_CONFIG['root_files_to_remove']:
        print(f"  - {f}")
    print("\nOutput subdirectories:")
    for d in CLEANUP_CONFIG['output_subdirs_to_remove']:
        print(f"  - outputs/{d}/")
    
    response = input("\nProceed with cleanup? (yes/no): ").strip().lower()
    if response == 'yes':
        main()
    else:
        print("\n❌ Cleanup cancelled.")
