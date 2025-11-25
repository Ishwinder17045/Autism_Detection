#!/usr/bin/env python3
"""
Improved Dataset Consolidation Script for ASD Detection Project
More accurate classification of autism vs non-autism images
"""

import os
import shutil
import pandas as pd
from pathlib import Path
from collections import defaultdict
import logging
from typing import Dict, List, Tuple
from tqdm import tqdm

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ImprovedAutismDatasetConsolidator:
    """Improved consolidator with better classification logic"""
    
    def __init__(self, source_path: str = "D:/Autism dataset", 
                 target_path: str = "D:/warp autism/data/raw"):
        """Initialize consolidator"""
        self.source_path = Path(source_path)
        self.target_path = Path(target_path)
        
        # Create target directories
        self.asd_dir = self.target_path / "ASD"
        self.td_dir = self.target_path / "TD"
        
        self.asd_dir.mkdir(parents=True, exist_ok=True)
        self.td_dir.mkdir(parents=True, exist_ok=True)
        
        # Statistics
        self.stats = {
            'total_found': 0,
            'asd_copied': 0,
            'td_copied': 0,
            'errors': 0,
            'skipped': 0
        }
        
        # Valid image extensions
        self.valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # IMPROVED Keywords for classification
        # ASD-related keywords (indicating autism)
        self.asd_keywords = [
            'autistic', 'autism', 'asd'
        ]
        
        # TD-related keywords (indicating typically developing/normal)
        self.td_keywords = [
            'non_autistic', 'non-autistic', 'non autistic',
            'normal', 'td', 'typical', 'neurotypical', 
            'control', 'non-autism', 'non_autism'
        ]
        
        # Special case mappings for tricky folder names
        self.special_mappings = {
            'tipical': 'TD',  # misspelled "typical"
            'non_autistic': 'TD',
            'autistic': 'ASD'
        }
        
    def is_valid_image(self, file_path: Path) -> bool:
        """Check if file is a valid image"""
        return file_path.suffix.lower() in self.valid_extensions
    
    def classify_folder_name(self, folder_path: Path) -> str:
        """
        Improved classification based on folder name
        """
        folder_name = folder_path.name.lower().strip()
        
        # Check special mappings first
        if folder_name in self.special_mappings:
            return self.special_mappings[folder_name]
        
        # Check for TD keywords first (more specific)
        for keyword in self.td_keywords:
            if keyword in folder_name:
                return 'TD'
        
        # Then check for ASD keywords
        for keyword in self.asd_keywords:
            if keyword in folder_name:
                return 'ASD'
        
        return 'UNKNOWN'
    
    def classify_by_filename(self, file_path: Path) -> str:
        """Classify based on filename"""
        filename = file_path.name.lower()
        
        # Check for TD keywords in filename first
        for keyword in self.td_keywords:
            if keyword in filename:
                return 'TD'
        
        # Then check for ASD keywords
        for keyword in self.asd_keywords:
            if keyword in filename:
                return 'ASD'
        
        return 'UNKNOWN'
    
    def analyze_structure(self) -> Dict:
        """Analyze the dataset structure in detail"""
        logger.info(f"Analyzing dataset structure at {self.source_path}")
        
        analysis = {}
        
        for main_folder in self.source_path.iterdir():
            if not main_folder.is_dir():
                continue
            
            logger.info(f"Analyzing: {main_folder.name}")
            analysis[main_folder.name] = {'folders': {}, 'total_images': 0}
            
            for root, dirs, files in os.walk(main_folder):
                root_path = Path(root)
                
                # Count image files
                image_files = [f for f in files if Path(f).suffix.lower() in self.valid_extensions]
                
                if image_files:
                    classification = self.classify_folder_name(root_path)
                    relative_path = root_path.relative_to(main_folder)
                    
                    analysis[main_folder.name]['folders'][str(relative_path)] = {
                        'classification': classification,
                        'image_count': len(image_files),
                        'sample_files': image_files[:3]
                    }
                    analysis[main_folder.name]['total_images'] += len(image_files)
        
        return analysis
    
    def consolidate_with_verification(self, dry_run: bool = False) -> Dict:
        """Consolidate images with detailed verification"""
        logger.info(f"Starting consolidation {'(DRY RUN)' if dry_run else '(ACTUAL)'}")
        
        self.stats = {'total_found': 0, 'asd_copied': 0, 'td_copied': 0, 'errors': 0, 'skipped': 0}
        
        for main_folder in tqdm(list(self.source_path.iterdir()), desc="Processing main folders"):
            if not main_folder.is_dir():
                continue
            
            logger.info(f"Processing: {main_folder.name}")
            
            for root, dirs, files in os.walk(main_folder):
                root_path = Path(root)
                
                # Get image files
                image_files = [f for f in files if Path(f).suffix.lower() in self.valid_extensions]
                if not image_files:
                    continue
                
                # Classify directory
                folder_classification = self.classify_folder_name(root_path)
                relative_path = root_path.relative_to(main_folder)
                
                logger.info(f"  {relative_path} -> {folder_classification} ({len(image_files)} images)")
                
                for image_file in tqdm(image_files, desc=f"Processing {root_path.name}", leave=False):
                    self.stats['total_found'] += 1
                    source_file = root_path / image_file
                    
                    # Determine final classification
                    final_classification = folder_classification
                    
                    # If folder classification is unknown, try filename
                    if final_classification == 'UNKNOWN':
                        final_classification = self.classify_by_filename(source_file)
                    
                    # Still unknown? Check parent folders
                    if final_classification == 'UNKNOWN':
                        for parent in root_path.parents:
                            if parent == main_folder:
                                break
                            parent_class = self.classify_folder_name(parent)
                            if parent_class != 'UNKNOWN':
                                final_classification = parent_class
                                break
                    
                    # Handle unknown classifications
                    if final_classification == 'UNKNOWN':
                        logger.warning(f"Cannot classify: {source_file}")
                        self.stats['skipped'] += 1
                        continue
                    
                    # Determine target
                    if final_classification == 'ASD':
                        target_dir = self.asd_dir
                        self.stats['asd_copied'] += 1
                    else:  # TD
                        target_dir = self.td_dir
                        self.stats['td_copied'] += 1
                    
                    # Create unique filename
                    target_filename = f"{main_folder.name}_{root_path.name}_{image_file}"
                    target_file = target_dir / target_filename
                    
                    # Handle conflicts
                    counter = 1
                    while target_file.exists():
                        name_parts = target_filename.rsplit('.', 1)
                        new_name = f"{name_parts[0]}_{counter}.{name_parts[1]}"
                        target_file = target_dir / new_name
                        counter += 1
                    
                    # Copy file
                    if not dry_run:
                        try:
                            shutil.copy2(source_file, target_file)
                        except Exception as e:
                            logger.error(f"Error copying {source_file}: {e}")
                            self.stats['errors'] += 1
                            # Adjust counters
                            if final_classification == 'ASD':
                                self.stats['asd_copied'] -= 1
                            else:
                                self.stats['td_copied'] -= 1
        
        return self.stats
    
    def print_analysis(self, analysis: Dict):
        """Print detailed analysis"""
        print("\n" + "="*60)
        print("DATASET STRUCTURE ANALYSIS")
        print("="*60)
        
        total_images = 0
        total_asd = 0
        total_td = 0
        total_unknown = 0
        
        for folder_name, folder_info in analysis.items():
            print(f"\n📁 {folder_name} ({folder_info['total_images']} total images):")
            print("-" * 50)
            
            for subfolder, details in folder_info['folders'].items():
                classification = details['classification']
                count = details['image_count']
                sample = details['sample_files']
                
                print(f"  📂 {subfolder}: {count} images → {classification}")
                print(f"     Sample files: {', '.join(sample[:2])}")
                
                total_images += count
                if classification == 'ASD':
                    total_asd += count
                elif classification == 'TD':
                    total_td += count
                else:
                    total_unknown += count
        
        print(f"\n📊 SUMMARY:")
        print(f"Total images: {total_images}")
        print(f"ASD classified: {total_asd} ({total_asd/total_images*100:.1f}%)")
        print(f"TD classified: {total_td} ({total_td/total_images*100:.1f}%)")
        print(f"Unknown: {total_unknown} ({total_unknown/total_images*100:.1f}%)")
    
    def run_improved_consolidation(self):
        """Run the improved consolidation process"""
        logger.info("Starting improved dataset consolidation")
        
        # Step 1: Analyze structure
        print("🔍 Analyzing dataset structure...")
        analysis = self.analyze_structure()
        self.print_analysis(analysis)
        
        # Step 2: Dry run
        print("\n🧪 Running dry run...")
        dry_stats = self.consolidate_with_verification(dry_run=True)
        
        print("\n" + "="*50)
        print("DRY RUN RESULTS:")
        print("="*50)
        print(f"Total images found: {dry_stats['total_found']}")
        print(f"Would copy to ASD: {dry_stats['asd_copied']}")
        print(f"Would copy to TD: {dry_stats['td_copied']}")
        print(f"Would skip (unknown): {dry_stats['skipped']}")
        
        if dry_stats['total_found'] > 0:
            asd_percent = dry_stats['asd_copied'] / dry_stats['total_found'] * 100
            td_percent = dry_stats['td_copied'] / dry_stats['total_found'] * 100
            print(f"ASD percentage: {asd_percent:.1f}%")
            print(f"TD percentage: {td_percent:.1f}%")
        
        # Step 3: Confirm and proceed
        proceed = input("\nProceed with actual consolidation? (yes/no): ").strip().lower()
        if proceed not in ['yes', 'y']:
            logger.info("Consolidation cancelled")
            return
        
        # Step 4: Actual consolidation
        print("\n📋 Running actual consolidation...")
        final_stats = self.consolidate_with_verification(dry_run=False)
        
        print("\n🎉 CONSOLIDATION COMPLETE!")
        print("="*50)
        print(f"Total processed: {final_stats['total_found']}")
        print(f"ASD images: {final_stats['asd_copied']}")
        print(f"TD images: {final_stats['td_copied']}")
        print(f"Errors: {final_stats['errors']}")
        print(f"Skipped: {final_stats['skipped']}")
        
        return final_stats


def main():
    """Main function"""
    print("🔄 Improved Autism Dataset Consolidation Tool")
    print("="*60)
    
    # Check source path
    source_path = "D:/Autism dataset"
    if not Path(source_path).exists():
        print(f"❌ Source path not found: {source_path}")
        return
    
    consolidator = ImprovedAutismDatasetConsolidator()
    
    try:
        consolidator.run_improved_consolidation()
        
        print(f"\n📁 Results:")
        print(f"  ASD images: D:/warp autism/data/raw/ASD/")
        print(f"  TD images: D:/warp autism/data/raw/TD/")
        
    except Exception as e:
        logger.error(f"Consolidation failed: {e}")
        raise


if __name__ == "__main__":
    main()