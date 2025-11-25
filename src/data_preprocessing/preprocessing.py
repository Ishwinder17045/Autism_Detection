#!/usr/bin/env python3
"""
Data Preprocessing Pipeline for ASD Detection Project
Handles image preprocessing, augmentation, and data generators
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import cv2
import numpy as np
import yaml
from pathlib import Path
import albumentations as A
from typing import Tuple, Generator
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Handles all data preprocessing operations for ASD detection"""
    
    def __init__(self, config_path: str = "D:/warp autism/config/config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.image_size = tuple(self.config['data']['image_size'])
        self.channels = self.config['data']['channels']
        self.classes = self.config['data']['classes']
        self.num_classes = self.config['data']['num_classes']
        self.batch_size = self.config['training']['batch_size']
        
        # Setup augmentation
        self.setup_augmentation()
        
    def setup_augmentation(self):
        """Setup Albumentations augmentation pipeline"""
        aug_config = self.config['augmentation']
        
        if aug_config['enabled']:
            self.train_transforms = A.Compose([
                # Geometric transformations
                A.Rotate(limit=aug_config['rotation_range'], p=0.5),
                A.HorizontalFlip(p=0.5 if aug_config['horizontal_flip'] else 0.0),
                A.ShiftScaleRotate(
                    shift_limit=max(aug_config['width_shift_range'], aug_config['height_shift_range']),
                    scale_limit=0.0,
                    rotate_limit=0,
                    p=0.5
                ),
                A.Affine(shear=aug_config['shear_range'], p=0.3),
                
                # Photometric transformations
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=int(aug_config['hue_range'][1] * 360),
                    sat_shift_limit=int((aug_config['saturation_range'][1] - 1) * 100),
                    val_shift_limit=0,
                    p=0.3
                ),
                
                # Noise and blur
                A.GaussianBlur(blur_limit=(3, 7), p=0.2),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
                
                # Normalization
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])
        else:
            self.train_transforms = A.Compose([
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])
        
        # Validation transforms (only normalization)
        self.val_transforms = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    
    def preprocess_image(self, image_path: str, is_training: bool = True) -> np.ndarray:
        """Preprocess a single image"""
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image
        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_AREA)
        
        # Apply transformations
        if is_training:
            transformed = self.train_transforms(image=image)
        else:
            transformed = self.val_transforms(image=image)
        
        image = transformed['image']
        
        return image.astype(np.float32)
    
    def create_tensorflow_generators(self, data_path: str):
        """Create TensorFlow data generators for training"""
        data_dir = Path(data_path)
        
        # Setup ImageDataGenerator with basic preprocessing
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=self.config['augmentation']['rotation_range'] if self.config['augmentation']['enabled'] else 0,
            width_shift_range=self.config['augmentation']['width_shift_range'] if self.config['augmentation']['enabled'] else 0,
            height_shift_range=self.config['augmentation']['height_shift_range'] if self.config['augmentation']['enabled'] else 0,
            shear_range=self.config['augmentation']['shear_range'] if self.config['augmentation']['enabled'] else 0,
            zoom_range=self.config['augmentation']['zoom_range'] if self.config['augmentation']['enabled'] else 0,
            horizontal_flip=self.config['augmentation']['horizontal_flip'] if self.config['augmentation']['enabled'] else False,
            fill_mode='nearest'
        )
        
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_directory(
            data_dir / 'train',
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            classes=self.classes
        )
        
        validation_generator = val_datagen.flow_from_directory(
            data_dir / 'validation',
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            classes=self.classes
        )
        
        test_generator = val_datagen.flow_from_directory(
            data_dir / 'test',
            target_size=self.image_size,
            batch_size=1,  # For evaluation
            class_mode='categorical',
            shuffle=False,
            classes=self.classes
        )
        
        return train_generator, validation_generator, test_generator
    
    def create_tf_dataset(self, data_path: str):
        """Create tf.data.Dataset for more efficient training"""
        data_dir = Path(data_path)
        
        def load_and_preprocess_image(path, label):
            image = tf.io.read_file(path)
            image = tf.image.decode_image(image, channels=3)
            image = tf.cast(image, tf.float32)
            image = tf.image.resize(image, self.image_size)
            image = image / 255.0  # Normalize to [0,1]
            return image, label
        
        # Get file paths and labels for each split
        splits_data = {}
        
        for split in ['train', 'validation', 'test']:
            split_dir = data_dir / split
            file_paths = []
            labels = []
            
            for class_idx, class_name in enumerate(self.classes):
                class_dir = split_dir / class_name
                if class_dir.exists():
                    class_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpeg'))
                    file_paths.extend([str(f) for f in class_files])
                    labels.extend([class_idx] * len(class_files))
            
            # Create dataset
            dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
            dataset = dataset.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
            
            if split == 'train':
                dataset = dataset.shuffle(buffer_size=1000)
                dataset = dataset.batch(self.batch_size)
                dataset = dataset.repeat()
            else:
                dataset = dataset.batch(self.batch_size)
            
            dataset = dataset.prefetch(tf.data.AUTOTUNE)
            splits_data[split] = dataset
        
        return splits_data['train'], splits_data['validation'], splits_data['test']
    
    def get_dataset_info(self, data_path: str):
        """Get information about the dataset"""
        data_dir = Path(data_path)
        info = {}
        
        for split in ['train', 'validation', 'test']:
            split_info = {}
            split_dir = data_dir / split
            
            for class_name in self.classes:
                class_dir = split_dir / class_name
                if class_dir.exists():
                    count = len(list(class_dir.glob('*.jpg')) + 
                               list(class_dir.glob('*.png')) + 
                               list(class_dir.glob('*.jpeg')))
                    split_info[class_name] = count
                else:
                    split_info[class_name] = 0
            
            info[split] = split_info
        
        return info
    
    def calculate_class_weights(self, data_path: str):
        """Calculate class weights for handling class imbalance"""
        data_dir = Path(data_path) / 'train'
        class_counts = {}
        
        for class_name in self.classes:
            class_dir = data_dir / class_name
            if class_dir.exists():
                count = len(list(class_dir.glob('*.jpg')) + 
                           list(class_dir.glob('*.png')) + 
                           list(class_dir.glob('*.jpeg')))
                class_counts[class_name] = count
            else:
                class_counts[class_name] = 0
        
        total_samples = sum(class_counts.values())
        class_weights = {}
        
        for idx, class_name in enumerate(self.classes):
            if class_counts[class_name] > 0:
                weight = total_samples / (len(self.classes) * class_counts[class_name])
                class_weights[idx] = weight
            else:
                class_weights[idx] = 1.0
        
        logger.info(f"Class weights: {class_weights}")
        return class_weights
    
    def preview_augmentation(self, image_path: str, num_samples: int = 4):
        """Preview augmentation effects on a sample image"""
        import matplotlib.pyplot as plt
        
        # Load original image
        original = cv2.imread(image_path)
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        original = cv2.resize(original, self.image_size)
        
        fig, axes = plt.subplots(1, num_samples + 1, figsize=(15, 3))
        
        # Show original
        axes[0].imshow(original)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        # Show augmented versions
        for i in range(num_samples):
            augmented = self.train_transforms(image=original)['image']
            # Denormalize for display
            augmented = (augmented * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
            augmented = np.clip(augmented, 0, 1)
            
            axes[i + 1].imshow(augmented)
            axes[i + 1].set_title(f'Augmented {i + 1}')
            axes[i + 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('D:/warp autism/results/augmentation_preview.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info("Augmentation preview saved to results/augmentation_preview.png")


def main():
    """Main function for testing preprocessing"""
    print("ASD Detection Data Preprocessing")
    print("="*40)
    
    preprocessor = DataPreprocessor()
    
    # Get dataset info
    data_path = "D:/warp autism/data/processed"
    
    try:
        info = preprocessor.get_dataset_info(data_path)
        print("Dataset Information:")
        for split, split_info in info.items():
            print(f"\n{split.capitalize()}:")
            total = sum(split_info.values())
            for class_name, count in split_info.items():
                percentage = (count / total * 100) if total > 0 else 0
                print(f"  {class_name}: {count} images ({percentage:.1f}%)")
        
        # Calculate class weights
        class_weights = preprocessor.calculate_class_weights(data_path)
        print(f"\nRecommended class weights: {class_weights}")
        
    except Exception as e:
        print(f"Error analyzing dataset: {e}")
        print("Please ensure your dataset is organized first using organize_data.py")


if __name__ == "__main__":
    main()