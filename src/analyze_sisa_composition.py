"""
Analyze SISA Dataset Composition

Scan the SISA dataset (tampered/fake documents) to identify:
- What types of documents are present (Aadhaar, PAN, fingerprints, etc.)
- How many of each type
- Which ones are relevant for our forgery detection task

This will help us clean the dataset before processing.
"""

import os
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from PIL import Image
import json

class SISADocumentAnalyzer:
    """Analyze SISA dataset to identify document types."""
    
    def __init__(self):
        # Keywords to identify document types
        self.document_keywords = {
            'aadhaar': ['aadhaar', 'aadhar', 'uid', 'uidai'],
            'pan': ['pan', 'income tax', 'permanent account'],
            'fingerprint': ['fingerprint', 'finger', 'thumb', 'biometric'],
            'driving_license': ['driving', 'license', 'licence', 'dl'],
            'passport': ['passport', 'travel', 'republic of india'],
            'voter_id': ['voter', 'election', 'epic'],
            'other': []
        }
        
        self.stats = defaultdict(lambda: {
            'count': 0,
            'samples': [],
            'paths': []
        })
    
    def detect_aadhaar_visual(self, img_path):
        """Detect Aadhaar card by visual features."""
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                return False
            
            # Convert to HSV for color detection
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            
            # Aadhaar cards typically have:
            # - Red/maroon color bands
            # - Government of India emblem (gold/yellow)
            
            # Check for red/maroon color
            lower_red1 = np.array([0, 50, 50])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 50, 50])
            upper_red2 = np.array([180, 255, 255])
            
            mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
            red_pixels = cv2.countNonZero(mask_red1) + cv2.countNonZero(mask_red2)
            
            total_pixels = img.shape[0] * img.shape[1]
            red_ratio = red_pixels / total_pixels
            
            # Aadhaar usually has 5-15% red pixels
            return red_ratio > 0.02 and red_ratio < 0.3
            
        except Exception as e:
            return False
    
    def detect_pan_visual(self, img_path):
        """Detect PAN card by visual features."""
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                return False
            
            # Convert to HSV
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            
            # PAN cards typically have:
            # - Blue color scheme
            # - Income Tax Department logo
            
            # Check for blue color
            lower_blue = np.array([100, 50, 50])
            upper_blue = np.array([130, 255, 255])
            
            mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
            blue_pixels = cv2.countNonZero(mask_blue)
            
            total_pixels = img.shape[0] * img.shape[1]
            blue_ratio = blue_pixels / total_pixels
            
            # PAN usually has 5-20% blue pixels
            return blue_ratio > 0.03 and blue_ratio < 0.3
            
        except Exception as e:
            return False
    
    def detect_fingerprint_visual(self, img_path):
        """Detect fingerprint images by pattern."""
        try:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return False
            
            # Fingerprints have high frequency patterns
            # Check image entropy and edge density
            
            # Calculate edge density
            edges = cv2.Canny(img, 50, 150)
            edge_density = np.count_nonzero(edges) / (img.shape[0] * img.shape[1])
            
            # Fingerprints typically have very high edge density (>10%)
            # and are usually grayscale with specific patterns
            
            # Check if mostly grayscale (little color variation)
            return edge_density > 0.08
            
        except Exception as e:
            return False
    
    def classify_by_filename(self, filename):
        """Classify document by filename keywords."""
        filename_lower = filename.lower()
        
        for doc_type, keywords in self.document_keywords.items():
            for keyword in keywords:
                if keyword in filename_lower:
                    return doc_type
        
        return None
    
    def classify_by_visual(self, img_path):
        """Classify document by visual analysis."""
        # Check in priority order
        if self.detect_aadhaar_visual(img_path):
            return 'aadhaar'
        
        if self.detect_pan_visual(img_path):
            return 'pan'
        
        if self.detect_fingerprint_visual(img_path):
            return 'fingerprint'
        
        return 'unknown'
    
    def analyze_image(self, img_path):
        """Analyze a single image to determine document type."""
        filename = img_path.name
        
        # Try filename first (faster)
        doc_type = self.classify_by_filename(filename)
        
        # If not found by filename, try visual analysis
        if doc_type is None:
            doc_type = self.classify_by_visual(img_path)
        else:
            doc_type = doc_type
        
        return doc_type if doc_type else 'unknown'
    
    def scan_sisa_dataset(self, sisa_path):
        """Scan entire SISA dataset and categorize images."""
        print("="*80)
        print("ANALYZING SISA DATASET COMPOSITION")
        print("="*80)
        
        sisa_dir = Path(sisa_path)
        
        if not sisa_dir.exists():
            print(f"❌ ERROR: {sisa_path} does not exist!")
            return
        
        # Find all image files recursively
        print(f"\nScanning: {sisa_path}")
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        all_images = []
        
        for ext in image_extensions:
            all_images.extend(sisa_dir.rglob(f'*{ext}'))
        
        print(f"Found {len(all_images)} images")
        print("\nAnalyzing document types (this may take a few minutes)...\n")
        
        # Analyze each image
        for i, img_path in enumerate(all_images):
            if i % 100 == 0:
                print(f"Progress: {i}/{len(all_images)} ({i/len(all_images)*100:.1f}%)")
            
            doc_type = self.analyze_image(img_path)
            
            self.stats[doc_type]['count'] += 1
            self.stats[doc_type]['paths'].append(str(img_path))
            
            # Store a few samples for each type
            if len(self.stats[doc_type]['samples']) < 5:
                self.stats[doc_type]['samples'].append(img_path.name)
        
        print(f"Progress: {len(all_images)}/{len(all_images)} (100.0%)")
        
        return self.stats
    
    def print_report(self):
        """Print analysis report."""
        print("\n" + "="*80)
        print("ANALYSIS REPORT")
        print("="*80)
        
        total_images = sum(data['count'] for data in self.stats.values())
        
        print(f"\nTotal Images: {total_images}\n")
        print(f"{'Document Type':<20} {'Count':<10} {'Percentage':<12} {'Relevant?':<10}")
        print("-" * 60)
        
        # Sort by count (descending)
        sorted_types = sorted(self.stats.items(), key=lambda x: x[1]['count'], reverse=True)
        
        relevant_count = 0
        irrelevant_count = 0
        
        for doc_type, data in sorted_types:
            count = data['count']
            percentage = (count / total_images * 100) if total_images > 0 else 0
            
            # Mark Aadhaar and PAN as relevant
            is_relevant = doc_type in ['aadhaar', 'pan']
            relevant_mark = "✅ YES" if is_relevant else "❌ NO"
            
            if is_relevant:
                relevant_count += count
            else:
                irrelevant_count += count
            
            print(f"{doc_type:<20} {count:<10} {percentage:>6.2f}%      {relevant_mark:<10}")
            
            # Show sample filenames
            if data['samples']:
                print(f"  Samples: {', '.join(data['samples'][:3])}")
            print()
        
        print("-" * 60)
        print(f"{'RELEVANT (Aadhaar+PAN)':<20} {relevant_count:<10} {relevant_count/total_images*100:>6.2f}%      ✅")
        print(f"{'IRRELEVANT (Others)':<20} {irrelevant_count:<10} {irrelevant_count/total_images*100:>6.2f}%      ❌")
        print()
        
        print("\n📋 RECOMMENDATIONS:")
        if irrelevant_count > 0:
            print(f"  ⚠️  Found {irrelevant_count} irrelevant images ({irrelevant_count/total_images*100:.1f}%)")
            print(f"  ✅ Filter out: fingerprints, driving licenses, passports, voter IDs")
            print(f"  ✅ Keep only: Aadhaar and PAN cards")
            print(f"  📊 This will reduce SISA from {total_images} → {relevant_count} images")
        else:
            print(f"  ✅ All images appear to be relevant (Aadhaar/PAN)")
    
    def save_report(self, output_path):
        """Save detailed report to JSON."""
        report = {
            'total_images': sum(data['count'] for data in self.stats.values()),
            'document_types': {}
        }
        
        for doc_type, data in self.stats.items():
            report['document_types'][doc_type] = {
                'count': data['count'],
                'percentage': (data['count'] / report['total_images'] * 100) if report['total_images'] > 0 else 0,
                'samples': data['samples'],
                'relevant': doc_type in ['aadhaar', 'pan']
            }
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n📄 Detailed report saved to: {output_path}")

def main():
    sisa_path = 'data/raw/sisa'
    output_report = 'outputs/dataset_analysis/sisa_composition_report.json'
    
    analyzer = SISADocumentAnalyzer()
    
    # Scan and analyze
    stats = analyzer.scan_sisa_dataset(sisa_path)
    
    if stats:
        # Print report
        analyzer.print_report()
        
        # Save detailed report
        analyzer.save_report(output_report)
        
        print("\n" + "="*80)
        print("NEXT STEPS:")
        print("="*80)
        print("\n1. Review the report above")
        print("2. If irrelevant documents found, run filtering script:")
        print("   python src/filter_sisa_relevant.py")
        print("3. This will create data/raw/sisa_filtered/ with only Aadhaar and PAN")
        print("4. Then proceed with preparation pipeline on clean data")

if __name__ == "__main__":
    main()
