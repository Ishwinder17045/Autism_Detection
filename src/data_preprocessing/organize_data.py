#!/usr/bin/env python3
"""
Data Organization Script for ASD Detection Project
Handles dataset loading, organization, and train/validation/test splitting
"""

import os
import shutil
import random
import yaml
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
from typing import List, Tuple, Dict

class DataOrganizer:
    """Handles dataset organization and splitting for ASD detection project"""
    
    def __init__(self, config_path: str = "D:/warp autism/config/config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.raw_path = Path(self.config['data']['raw_path'])
        self.processed_path = Path(self.config['data']['processed_path'])
        self.classes = self.config['data']['classes']
        
        # Split ratios
        self.train_ratio = self.config['data']['train_ratio']
        self.val_ratio = self.config['data']['validation_ratio']
        self.test_ratio = self.config['data']['test_ratio']
        
        # Set random seed for reproducibility
        random.seed(self.config['random_seed'])
        
    def copy_dataset_from_source(self, source_path: str):
        """
        Copy dataset from source directory to raw data directory
        Assumes source has ASD and TD folders
        """
        source = Path(source_path)
        if not source.exists():
            raise ValueError(f"Source path {source_path} does not exist")
        
        print(f"📂 Copying dataset from {source_path}")
        
        for class_name in self.classes:
            source_class_path = source / class_name
            dest_class_path = self.raw_path / class_name
            
            if source_class_path.exists():
                if dest_class_path.exists():
                    shutil.rmtree(dest_class_path)
                
                shutil.copytree(source_class_path, dest_class_path)
                
                # Count images
                image_count = len([f for f in dest_class_path.iterdir() 
                                 if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
                print(f"✓ Copied {image_count} {class_name} images")
            else:
                print(f"⚠️  Warning: {class_name} folder not found in source")
    
    def get_image_files(self, directory: Path) -> List[Path]:
        """Get all image files from a directory"""
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        return [f for f in directory.iterdir() 
                if f.suffix.lower() in valid_extensions]
    
    def create_data_splits(self):
        """Create train/validation/test splits"""
        print("📊 Creating data splits...")
        
        # Collect all image files for each class
        all_files = {}
        for class_name in self.classes:
            class_path = self.raw_path / class_name
            if class_path.exists():
                all_files[class_name] = self.get_image_files(class_path)
                print(f"Found {len(all_files[class_name])} {class_name} images")
            else:
                print(f"⚠️  Warning: {class_name} directory not found")
                all_files[class_name] = []
        
        # Create splits for each class
        splits = {'train': {}, 'validation': {}, 'test': {}}
        
        for class_name, files in all_files.items():
            if len(files) == 0:
                continue
            
            # First split: separate test set
            train_val_files, test_files = train_test_split(
                files, 
                test_size=self.test_ratio, 
                random_state=self.config['random_seed']
            )
            
            # Second split: separate train and validation
            val_size = self.val_ratio / (self.train_ratio + self.val_ratio)
            train_files, val_files = train_test_split(
                train_val_files,
                test_size=val_size,
                random_state=self.config['random_seed']
            )
            
            splits['train'][class_name] = train_files
            splits['validation'][class_name] = val_files
            splits['test'][class_name] = test_files
            
            print(f"📋 {class_name} split:")
            print(f"   Train: {len(train_files)} images")
            print(f"   Validation: {len(val_files)} images")
            print(f"   Test: {len(test_files)} images")
        
        return splits
    
    def copy_splits_to_folders(self, splits: Dict):
        """Copy split files to organized folder structure"""
        print("📁 Organizing files into train/val/test folders...")
        
        for split_name, split_data in splits.items():
            for class_name, files in split_data.items():
                # Create destination directory
                dest_dir = self.processed_path / split_name / class_name
                dest_dir.mkdir(parents=True, exist_ok=True)
                
                # Copy files
                copied_count = 0
                for file_path in files:
                    dest_file = dest_dir / file_path.name
                    shutil.copy2(file_path, dest_file)
                    copied_count += 1
                
                print(f"✓ Copied {copied_count} {class_name} images to {split_name}")
    
    def create_dataset_summary(self, splits: Dict):
        """Create a summary CSV of the dataset organization"""
        summary_data = []
        
        for split_name, split_data in splits.items():
            for class_name, files in split_data.items():
                summary_data.append({
                    'split': split_name,
                    'class': class_name,
                    'count': len(files),
                    'percentage': len(files) / sum(len(f) for f in split_data.values()) * 100
                })
        
        df = pd.DataFrame(summary_data)
        summary_path = self.processed_path / "dataset_summary.csv"
        df.to_csv(summary_path, index=False)
        
        print(f"📊 Dataset summary saved to {summary_path}")
        print(df.pivot(index='split', columns='class', values='count'))
        
        return df
    
    def validate_organization(self):
        """Validate the data organization"""
        print("🔍 Validating data organization...")
        
        issues = []
        
        for split in ['train', 'validation', 'test']:
            for class_name in self.classes:
                path = self.processed_path / split / class_name
                if not path.exists():
                    issues.append(f"Missing directory: {path}")
                else:
                    count = len(self.get_image_files(path))
                    if count == 0:
                        issues.append(f"Empty directory: {path}")
        
        if issues:
            print("❌ Issues found:")
            for issue in issues:
                print(f"   {issue}")
        else:
            print("✅ All directories are properly organized!")
        
        return len(issues) == 0
    
    def organize_complete_dataset(self, source_path: str = None):
        """Complete dataset organization workflow"""
        print("🚀 Starting complete dataset organization...")
        
        if source_path:
            self.copy_dataset_from_source(source_path)
        
        splits = self.create_data_splits()
        self.copy_splits_to_folders(splits)
        self.create_dataset_summary(splits)
        
        if self.validate_organization():
            print("🎉 Dataset organization completed successfully!")
        else:
            print("❌ Dataset organization completed with issues!")


def main():
    """Main function for standalone execution"""
    print("ASD Detection Dataset Organizer")
    print("="*40)
    
    organizer = DataOrganizer()
    
    # Interactive mode - ask user for source path
    source_path = input("Enter the path to your source dataset (or press Enter to skip copying): ").strip()
    
    if source_path and Path(source_path).exists():
        organizer.organize_complete_dataset(source_path)
    else:
        if source_path:
            print(f"⚠️  Source path '{source_path}' not found. Proceeding with existing raw data.")
        
        # Try to organize existing raw data
        raw_asd = organizer.raw_path / "ASD"
        raw_td = organizer.raw_path / "TD"
        
        if raw_asd.exists() or raw_td.exists():
            organizer.organize_complete_dataset()
        else:
            print("❌ No source data found. Please:")
            print("   1. Copy your ASD images to: D:/warp autism/data/raw/ASD/")
            print("   2. Copy your TD images to: D:/warp autism/data/raw/TD/")
            print("   3. Run this script again")


if __name__ == "__main__":
    main()