#!/usr/bin/env python3
"""
Simple script to organize consolidated raw data into train/validation/test splits
"""

import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

def organize_data_splits():
    """Organize raw ASD and TD data into train/val/test splits"""
    
    # Paths
    raw_dir = Path("D:/warp autism/data/raw")
    processed_dir = Path("D:/warp autism/data/processed")
    
    # Split ratios (from config)
    train_ratio = 0.7
    val_ratio = 0.15
    test_ratio = 0.15
    
    random.seed(42)  # For reproducibility
    
    print("🔄 Organizing data into train/validation/test splits...")
    print(f"Split ratios: Train {train_ratio}, Val {val_ratio}, Test {test_ratio}")
    
    for class_name in ["ASD", "TD"]:
        print(f"\n📂 Processing {class_name} class...")
        
        # Get all image files
        raw_class_dir = raw_dir / class_name
        image_files = list(raw_class_dir.glob("*.jpg")) + list(raw_class_dir.glob("*.png")) + list(raw_class_dir.glob("*.jpeg"))
        
        print(f"Found {len(image_files)} images")
        
        # Create splits
        # First split: separate test set
        train_val_files, test_files = train_test_split(
            image_files, 
            test_size=test_ratio, 
            random_state=42
        )
        
        # Second split: separate train and validation
        val_size = val_ratio / (train_ratio + val_ratio)
        train_files, val_files = train_test_split(
            train_val_files,
            test_size=val_size,
            random_state=42
        )
        
        print(f"  Train: {len(train_files)} images")
        print(f"  Validation: {len(val_files)} images") 
        print(f"  Test: {len(test_files)} images")
        
        # Copy files to appropriate directories
        splits = {
            'train': train_files,
            'validation': val_files,
            'test': test_files
        }
        
        for split_name, files in splits.items():
            dest_dir = processed_dir / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            # Clear existing files
            for existing_file in dest_dir.glob("*"):
                existing_file.unlink()
            
            # Copy new files
            for file_path in files:
                shutil.copy2(file_path, dest_dir / file_path.name)
            
            print(f"  ✓ Copied {len(files)} images to {split_name}/{class_name}")
    
    # Print final summary
    print("\n📊 Final Dataset Summary:")
    print("="*40)
    
    total_train = 0
    total_val = 0
    total_test = 0
    
    for split in ['train', 'validation', 'test']:
        print(f"\n{split.upper()}:")
        for class_name in ["ASD", "TD"]:
            split_dir = processed_dir / split / class_name
            count = len(list(split_dir.glob("*")))
            print(f"  {class_name}: {count} images")
            
            if split == 'train':
                total_train += count
            elif split == 'validation':
                total_val += count
            else:
                total_test += count
    
    total = total_train + total_val + total_test
    print(f"\nTotal: {total} images")
    print(f"Train: {total_train} ({total_train/total*100:.1f}%)")
    print(f"Validation: {total_val} ({total_val/total*100:.1f}%)")
    print(f"Test: {total_test} ({total_test/total*100:.1f}%)")
    
    print("\n🎉 Data organization complete!")
    return True

if __name__ == "__main__":
    organize_data_splits()