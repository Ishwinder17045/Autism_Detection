#!/usr/bin/env python3
"""
Dataset Consolidation Script for ASD Detection Project
Consolidates images from multiple autism dataset folders into ASD and TD categories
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

class AutismDatasetConsolidator:
    """Consolidates autism dataset from multiple sources into ASD/TD structure"""
    
    def __init__(self, source_path: str = "D:/Autism dataset", 
                 target_path: str = "D:/warp autism/data/raw"):
        """
        Initialize consolidator
        
        Args:
            source_path: Path to the main autism dataset folder
            target_path: Path to the target raw data folder (should contain ASD and TD subfolders)
        """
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
        
        # Keywords to identify autism vs non-autism
        self.autism_keywords = [
            'autistic', 'autism', 'asd'
        ]
        
        self.non_autism_keywords = [
            'non_autistic', 'non-autistic', 'normal', 'td', 'typical', 
            'neurotypical', 'control', 'non-autism'
        ]
        
    def is_valid_image(self, file_path: Path) -> bool:
        """Check if file is a valid image"""
        return file_path.suffix.lower() in self.valid_extensions
    
    def classify_by_folder_name(self, folder_path: Path) -> str:
        """
        Classify folder as 'ASD' or 'TD' based on folder name
        
        Args:
            folder_path: Path to the folder
            
        Returns:
            'ASD', 'TD', or 'UNKNOWN'
        """
        folder_name = folder_path.name.lower()
        
        # Check for autism keywords
        for keyword in self.autism_keywords:
            if keyword in folder_name:
                return 'ASD'
        
        # Check for non-autism keywords
        for keyword in self.non_autism_keywords:
            if keyword in folder_name:
                return 'TD'
        
        return 'UNKNOWN'
    
    def classify_by_filename(self, file_path: Path) -> str:
        """
        Classify file as 'ASD' or 'TD' based on filename
        
        Args:
            file_path: Path to the file
            
        Returns:
            'ASD', 'TD', or 'UNKNOWN'
        """
        filename = file_path.name.lower()
        
        # Check for autism keywords in filename
        for keyword in self.autism_keywords:
            if keyword in filename:
                return 'ASD'
        
        # Check for non-autism keywords in filename
        for keyword in self.non_autism_keywords:
            if keyword in filename:
                return 'TD'
        
        return 'UNKNOWN'
    
    def scan_directory_structure(self) -> Dict:
        """Scan the entire directory structure to understand the organization"""
        logger.info(f"Scanning directory structure at {self.source_path}")
        
        structure = defaultdict(lambda: defaultdict(list))
        
        for main_folder in self.source_path.iterdir():
            if main_folder.is_dir():
                logger.info(f"Scanning: {main_folder.name}")
                
                # Recursively find all image files
                for root, dirs, files in os.walk(main_folder):
                    root_path = Path(root)
                    
                    # Count images in this directory
                    images = [f for f in files if Path(f).suffix.lower() in self.valid_extensions]
                    
                    if images:
                        # Classify this directory
                        classification = self.classify_by_folder_name(root_path)
                        
                        structure[main_folder.name][root_path.name] = {
                            'path': str(root_path),
                            'classification': classification,
                            'image_count': len(images),
                            'sample_images': images[:5]  # First 5 for inspection
                        }
        
        return structure
    
    def consolidate_images(self, dry_run: bool = False) -> Dict:
        """
        Consolidate all images into ASD and TD folders
        
        Args:
            dry_run: If True, only simulate the process without copying files
        """
        logger.info(f"Starting consolidation {'(DRY RUN)' if dry_run else '(ACTUAL)'}")
        
        # Reset statistics
        self.stats = {'total_found': 0, 'asd_copied': 0, 'td_copied': 0, 'errors': 0, 'skipped': 0}
        
        # Scan all folders
        for main_folder in tqdm(list(self.source_path.iterdir()), desc="Processing main folders"):
            if not main_folder.is_dir():
                continue
                
            logger.info(f"Processing folder: {main_folder.name}")
            
            # Walk through all subdirectories
            for root, dirs, files in os.walk(main_folder):
                root_path = Path(root)
                
                # Find all image files in this directory
                image_files = [f for f in files if Path(f).suffix.lower() in self.valid_extensions]
                
                if not image_files:
                    continue
                
                # Classify this directory first
                dir_classification = self.classify_by_folder_name(root_path)
                
                logger.info(f"  Directory: {root_path.relative_to(main_folder)} -> {dir_classification} ({len(image_files)} images)")
                
                # Process each image
                for image_file in tqdm(image_files, desc=f"Processing images in {root_path.name}", leave=False):
                    self.stats['total_found'] += 1
                    
                    source_file = root_path / image_file
                    
                    # Determine classification
                    final_classification = dir_classification
                    
                    # If directory classification is unknown, try filename
                    if final_classification == 'UNKNOWN':
                        final_classification = self.classify_by_filename(source_file)
                    
                    # Still unknown? Skip or make educated guess based on parent folder structure
                    if final_classification == 'UNKNOWN':
                        # Check parent folders for clues
                        for parent in root_path.parents:
                            parent_class = self.classify_by_folder_name(parent)
                            if parent_class != 'UNKNOWN':
                                final_classification = parent_class
                                break
                    
                    if final_classification == 'UNKNOWN':
                        logger.warning(f"  Could not classify: {source_file}")
                        self.stats['skipped'] += 1
                        continue
                    
                    # Determine target directory
                    if final_classification == 'ASD':
                        target_dir = self.asd_dir
                        self.stats['asd_copied'] += 1
                    else:  # TD
                        target_dir = self.td_dir
                        self.stats['td_copied'] += 1
                    
                    # Create unique filename to avoid conflicts
                    target_filename = f"{main_folder.name}_{root_path.name}_{image_file}"
                    target_file = target_dir / target_filename
                    
                    # Handle filename conflicts
                    counter = 1
                    while target_file.exists():
                        name_parts = target_filename.split('.')
                        new_name = f"{'.'.join(name_parts[:-1])}_{counter}.{name_parts[-1]}"
                        target_file = target_dir / new_name
                        counter += 1
                    
                    # Copy file (if not dry run)
                    if not dry_run:
                        try:
                            shutil.copy2(source_file, target_file)
                        except Exception as e:
                            logger.error(f"  Error copying {source_file}: {e}")
                            self.stats['errors'] += 1
        
        return self.stats
    
    def generate_report(self, structure: Dict = None) -> str:
        """Generate a comprehensive report of the consolidation"""
        report = []
        report.append("="*60)
        report.append("AUTISM DATASET CONSOLIDATION REPORT")
        report.append("="*60)
        
        if structure:
            report.append("\nDIRECTORY STRUCTURE ANALYSIS:")
            report.append("-"*40)
            
            for main_folder, subdirs in structure.items():
                report.append(f"\n📁 {main_folder}:")
                
                total_images = 0
                asd_images = 0
                td_images = 0
                unknown_images = 0
                
                for subdir_name, info in subdirs.items():
                    count = info['image_count']
                    classification = info['classification']
                    
                    total_images += count
                    if classification == 'ASD':
                        asd_images += count
                    elif classification == 'TD':
                        td_images += count
                    else:
                        unknown_images += count
                    
                    report.append(f"  📂 {subdir_name}: {count} images → {classification}")
                
                report.append(f"  📊 Subtotal - Total: {total_images}, ASD: {asd_images}, TD: {td_images}, Unknown: {unknown_images}")
        
        report.append(f"\nCONSOLIDATION STATISTICS:")
        report.append("-"*40)
        report.append(f"Total images found: {self.stats['total_found']}")
        report.append(f"ASD images copied: {self.stats['asd_copied']}")
        report.append(f"TD images copied: {self.stats['td_copied']}")
        report.append(f"Images skipped: {self.stats['skipped']}")
        report.append(f"Errors encountered: {self.stats['errors']}")
        
        success_rate = ((self.stats['asd_copied'] + self.stats['td_copied']) / self.stats['total_found'] * 100) if self.stats['total_found'] > 0 else 0
        report.append(f"Success rate: {success_rate:.1f}%")
        
        report.append(f"\nFINAL DATASET COMPOSITION:")
        report.append("-"*40)
        total_consolidated = self.stats['asd_copied'] + self.stats['td_copied']
        if total_consolidated > 0:
            asd_percentage = self.stats['asd_copied'] / total_consolidated * 100
            td_percentage = self.stats['td_copied'] / total_consolidated * 100
            report.append(f"ASD: {self.stats['asd_copied']} images ({asd_percentage:.1f}%)")
            report.append(f"TD: {self.stats['td_copied']} images ({td_percentage:.1f}%)")
            report.append(f"Total: {total_consolidated} images")
        
        return "\n".join(report)
    
    def run_full_consolidation(self, dry_run_first: bool = True):
        """Run the complete consolidation process"""
        logger.info("Starting full dataset consolidation process")
        
        # Step 1: Analyze directory structure
        logger.info("Step 1: Analyzing directory structure...")
        structure = self.scan_directory_structure()
        
        # Step 2: Dry run (optional)
        if dry_run_first:
            logger.info("Step 2: Running dry run simulation...")
            dry_stats = self.consolidate_images(dry_run=True)
            
            print("\n" + "="*50)
            print("DRY RUN RESULTS:")
            print("="*50)
            print(f"Would process: {dry_stats['total_found']} images")
            print(f"Would copy to ASD: {dry_stats['asd_copied']} images")
            print(f"Would copy to TD: {dry_stats['td_copied']} images")
            print(f"Would skip: {dry_stats['skipped']} images")
            
            proceed = input("\nProceed with actual consolidation? (yes/no): ").strip().lower()
            if proceed not in ['yes', 'y']:
                logger.info("Consolidation cancelled by user")
                return structure
        
        # Step 3: Actual consolidation
        logger.info("Step 3: Running actual consolidation...")
        final_stats = self.consolidate_images(dry_run=False)
        
        # Step 4: Generate and save report
        report = self.generate_report(structure)
        
        report_path = Path("D:/warp autism/results") / "dataset_consolidation_report.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(report)
        logger.info(f"Report saved to: {report_path}")
        
        return structure


def main():
    """Main function"""
    print("🔄 Autism Dataset Consolidation Tool")
    print("="*50)
    
    # Check if source exists
    source_path = "D:/Autism dataset"
    if not Path(source_path).exists():
        print(f"❌ Source path not found: {source_path}")
        print("Please verify the path and try again.")
        return
    
    # Create consolidator
    consolidator = AutismDatasetConsolidator()
    
    try:
        # Run full consolidation
        structure = consolidator.run_full_consolidation(dry_run_first=True)
        
        print("\n🎉 Dataset consolidation completed!")
        print(f"📁 ASD images: D:/warp autism/data/raw/ASD/")
        print(f"📁 TD images: D:/warp autism/data/raw/TD/")
        print(f"📄 Report: D:/warp autism/results/dataset_consolidation_report.txt")
        
    except Exception as e:
        logger.error(f"Consolidation failed: {e}")
        raise


if __name__ == "__main__":
    main()