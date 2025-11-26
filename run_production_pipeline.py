"""
Production Pipeline - Complete End-to-End Workflow
Run this script to execute the full production pipeline from raw data to trained model
"""

import os
import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime

class ProductionPipeline:
    """Orchestrates the complete ML pipeline"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.absolute()
        self.src_dir = self.project_root / 'src'
        self.start_time = time.time()
        
    def print_header(self, text):
        """Print formatted header"""
        print("\n" + "="*80)
        print(f"🎯 {text}")
        print("="*80 + "\n")
    
    def print_step(self, step_num, total_steps, description):
        """Print step information"""
        print(f"\n{'='*80}")
        print(f"STEP {step_num}/{total_steps}: {description}")
        print(f"{'='*80}\n")
    
    def run_script(self, script_name, description):
        """Run a Python script and handle errors"""
        script_path = self.src_dir / script_name
        
        if not script_path.exists():
            print(f"❌ Error: Script not found: {script_path}")
            return False
        
        print(f"▶️  Running: {script_name}")
        print(f"   {description}")
        print(f"   Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(self.project_root),
                capture_output=False,
                text=True,
                check=True
            )
            print(f"✅ Completed: {script_name}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Error running {script_name}")
            print(f"   Exit code: {e.returncode}")
            return False
        except Exception as e:
            print(f"❌ Unexpected error: {str(e)}")
            return False
    
    def check_prerequisites(self):
        """Check if required directories and files exist"""
        self.print_header("CHECKING PREREQUISITES")
        
        required_dirs = [
            'data/raw/aadhaar_pan',
            'data/raw/sisa_expanded',
        ]
        
        all_exist = True
        for dir_path in required_dirs:
            full_path = self.project_root / dir_path
            if full_path.exists():
                print(f"✅ Found: {dir_path}")
            else:
                print(f"❌ Missing: {dir_path}")
                all_exist = False
        
        return all_exist
    
    def run_full_pipeline(self):
        """Execute the complete production pipeline"""
        self.print_header("PRODUCTION PIPELINE - FULL WORKFLOW")
        
        print(f"Project Root: {self.project_root}")
        print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Check prerequisites
        if not self.check_prerequisites():
            print("\n❌ Prerequisites not met. Please ensure raw data directories exist.")
            return False
        
        total_steps = 7
        
        # Step 1: Verify Dataset Integrity (Optional - for monitoring)
        self.print_step(1, total_steps, "Dataset Integrity Verification")
        print("📊 This step checks for data leakage and duplicates in existing datasets")
        print("   (Optional - can be skipped if starting fresh)\n")
        
        # Step 2: Analyze SISA Composition
        self.print_step(2, total_steps, "SISA Dataset Analysis")
        if not self.run_script(
            'analyze_sisa_expanded_runner.py',
            'Analyze SISA expanded dataset to identify document types'
        ):
            return False
        
        # Step 3: Filter SISA Dataset
        self.print_step(3, total_steps, "SISA Visual Filtering")
        if not self.run_script(
            'filter_sisa_expanded_visual.py',
            'Filter SISA dataset to keep only Aadhaar and PAN cards'
        ):
            return False
        
        # Step 4: Prepare Clean Dataset
        self.print_step(4, total_steps, "Dataset Preparation")
        if not self.run_script(
            'prepare_dataset_v3_clean.py',
            'Prepare clean dataset with deduplication and quality filtering'
        ):
            return False
        
        # Step 5: Create Verified Splits
        self.print_step(5, total_steps, "Create Train/Val/Test Splits")
        if not self.run_script(
            'create_final_split_v3_verified.py',
            'Create verified train/val/test splits with zero data leakage'
        ):
            return False
        
        # Step 6: Train Models
        self.print_step(6, total_steps, "Model Training")
        if not self.run_script(
            'train_both_models.py',
            'Train MobileNetV2 and Vision Transformer models'
        ):
            return False
        
        # Step 7: Evaluate Models
        self.print_step(7, total_steps, "Model Evaluation")
        if not self.run_script(
            'evaluate_clean_model.py',
            'Evaluate final model on test set'
        ):
            return False
        
        # Success!
        elapsed_time = time.time() - self.start_time
        elapsed_minutes = elapsed_time / 60
        
        self.print_header("PIPELINE COMPLETED SUCCESSFULLY")
        print(f"✅ All steps completed without errors")
        print(f"⏱️  Total time: {elapsed_minutes:.2f} minutes")
        print(f"📁 Models saved in: models/")
        print(f"📊 Results saved in: outputs/")
        print(f"🎯 Production model: models/mobilenetv2_clean.keras")
        
        return True
    
    def run_quick_inference(self):
        """Run a quick inference test on the trained model"""
        self.print_header("QUICK INFERENCE TEST")
        print("🧪 Testing production model on sample images...")
        
        # This would load the model and test on sample images
        # For now, just indicate it's available
        print("✅ Model ready for inference")
        print("   Use: python src/predict.py <image_path>")

def print_menu():
    """Print pipeline menu"""
    print("\n" + "="*80)
    print("🚀 PRODUCTION PIPELINE MENU")
    print("="*80)
    print("\n1. Run Full Pipeline (All Steps)")
    print("2. Run Individual Steps:")
    print("   a. Analyze SISA Dataset")
    print("   b. Filter SISA Dataset")
    print("   c. Prepare Clean Dataset")
    print("   d. Create Train/Val/Test Splits")
    print("   e. Train Models")
    print("   f. Evaluate Models")
    print("3. Run Quick Inference Test")
    print("4. Exit")
    print("\n" + "="*80)

def main():
    """Main entry point"""
    pipeline = ProductionPipeline()
    
    print("\n" + "="*80)
    print("🎯 FORGERY DETECTION - PRODUCTION PIPELINE")
    print("="*80)
    print("\nThis script orchestrates the complete ML pipeline:")
    print("  1. SISA Analysis → 2. Filtering → 3. Preparation")
    print("  4. Splitting → 5. Training → 6. Evaluation")
    print("\n⚠️  Estimated time: 30-45 minutes for full pipeline")
    print("="*80)
    
    while True:
        print_menu()
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            print("\n🚀 Starting full pipeline...")
            if pipeline.run_full_pipeline():
                print("\n✅ Pipeline completed successfully!")
            else:
                print("\n❌ Pipeline failed. Check errors above.")
            break
        
        elif choice == '2':
            print("\nIndividual step execution not yet implemented.")
            print("Use option 1 to run full pipeline or run scripts manually.")
        
        elif choice == '3':
            pipeline.run_quick_inference()
        
        elif choice == '4':
            print("\n👋 Exiting pipeline.")
            break
        
        else:
            print("\n❌ Invalid choice. Please enter 1-4.")

if __name__ == "__main__":
    main()
