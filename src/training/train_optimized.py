#!/usr/bin/env python3
"""
Optimized Training Pipeline for ASD Detection Project
Works efficiently on both CPU and GPU with automatic detection
"""

import os
import yaml
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    CSVLogger
)
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from datetime import datetime
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OptimizedASDTrainer:
    """Optimized trainer for ASD detection"""
    
    def __init__(self, config_path: str = "D:/warp autism/config/config.yaml"):
        """Initialize trainer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_path = self.config['data']['processed_path']
        self.checkpoints_path = self.config['paths']['checkpoints']
        self.logs_path = self.config['paths']['logs']
        self.results_path = self.config['paths']['results']
        
        # Training parameters
        self.batch_size = 8  # Smaller batch size for CPU
        self.epochs = 50     # Fewer epochs for faster testing
        
        # Create directories
        Path(self.checkpoints_path).mkdir(parents=True, exist_ok=True)
        Path(self.logs_path).mkdir(parents=True, exist_ok=True)
        Path(self.results_path).mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.history = None
        
        # Setup computing device
        self.setup_device()
        
    def setup_device(self):
        """Setup computing device (CPU/GPU)"""
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                # Enable memory growth
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                self.device = '/GPU:0'
                logger.info(f"GPU detected and configured: {gpus}")
                
                # Use smaller batch size for GPU
                self.batch_size = 16
                
            except RuntimeError as e:
                logger.error(f"GPU configuration error: {e}")
                self.device = '/CPU:0'
        else:
            self.device = '/CPU:0'
            logger.info("No GPU found. Using CPU with optimizations.")
            
            # CPU optimizations
            tf.config.threading.set_inter_op_parallelism_threads(0)  # Use all CPU cores
            tf.config.threading.set_intra_op_parallelism_threads(0)  # Use all CPU cores
        
        logger.info(f"Training device: {self.device}")
        logger.info(f"Batch size: {self.batch_size}")
    
    def create_model(self):
        """Create optimized EfficientNet model"""
        logger.info("Creating EfficientNet model...")
        
        # Disable mixed precision to avoid weight shape issues
        tf.keras.mixed_precision.set_global_policy('float32')
        
        with tf.device(self.device):
            # Base model
            try:
                base_model = EfficientNetB4(
                    weights='imagenet',
                    include_top=False,
                    input_shape=(224, 224, 3),
                    pooling=None
                )
            except Exception as e:
                logger.warning(f"Failed to load EfficientNetB4 with ImageNet weights: {e}")
                logger.info("Creating EfficientNetB4 without pre-trained weights...")
                base_model = EfficientNetB4(
                    weights=None,
                    include_top=False,
                    input_shape=(224, 224, 3),
                    pooling=None
                )
            
            # Freeze base model initially
            base_model.trainable = False
            
            # Custom classification head
            x = base_model.output
            x = GlobalAveragePooling2D()(x)
            x = Dense(256, activation='relu')(x)
            x = Dropout(0.3)(x)
            x = Dense(128, activation='relu')(x)
            x = Dropout(0.2)(x)
            predictions = Dense(2, activation='softmax')(x)
            
            # Create model
            model = Model(inputs=base_model.input, outputs=predictions)
            
            # Compile
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            logger.info(f"Model created with {model.count_params():,} parameters")
            logger.info(f"Trainable parameters: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}")
            
            return model
    
    def create_data_generators(self):
        """Create optimized data generators"""
        logger.info("Creating data generators...")
        
        # Training data generator with augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # Validation data generator (no augmentation)
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_directory(
            os.path.join(self.data_path, 'train'),
            target_size=(224, 224),
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            classes=['ASD', 'TD']
        )
        
        validation_generator = val_datagen.flow_from_directory(
            os.path.join(self.data_path, 'validation'),
            target_size=(224, 224),
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            classes=['ASD', 'TD']
        )
        
        logger.info(f"Training samples: {train_generator.samples}")
        logger.info(f"Validation samples: {validation_generator.samples}")
        logger.info(f"Classes: {train_generator.class_indices}")
        
        return train_generator, validation_generator
    
    def create_callbacks(self, experiment_name: str):
        """Create training callbacks"""
        callbacks = []
        
        # Model checkpoint
        checkpoint_path = os.path.join(self.checkpoints_path, f"{experiment_name}_best.keras")
        checkpoint = ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            verbose=1,
            save_best_only=True,
            mode='max'
        )
        callbacks.append(checkpoint)
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            verbose=1,
            restore_best_weights=True,
            mode='max'
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # CSV Logger
        csv_path = os.path.join(self.logs_path, f"{experiment_name}_training.csv")
        csv_logger = CSVLogger(csv_path, append=True)
        callbacks.append(csv_logger)
        
        logger.info(f"Setup {len(callbacks)} callbacks")
        return callbacks
    
    def train(self, experiment_name: Optional[str] = None):
        """Train the model"""
        if experiment_name is None:
            experiment_name = f"asd_efficientnet_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Starting training: {experiment_name}")
        
        # Create model
        self.model = self.create_model()
        
        # Create data generators
        train_gen, val_gen = self.create_data_generators()
        
        # Create callbacks
        callbacks = self.create_callbacks(experiment_name)
        
        # Calculate steps
        steps_per_epoch = train_gen.samples // self.batch_size
        validation_steps = val_gen.samples // self.batch_size
        
        logger.info(f"Steps per epoch: {steps_per_epoch}")
        logger.info(f"Validation steps: {validation_steps}")
        
        # Train model
        logger.info("Starting training...")
        
        with tf.device(self.device):
            history = self.model.fit(
                train_gen,
                steps_per_epoch=steps_per_epoch,
                validation_data=val_gen,
                validation_steps=validation_steps,
                epochs=self.epochs,
                callbacks=callbacks,
                verbose=1
            )
        
        self.history = history
        
        # Save final model
        final_model_path = os.path.join(self.results_path, f"{experiment_name}_final.keras")
        self.model.save(final_model_path)
        logger.info(f"Final model saved to {final_model_path}")
        
        # Plot training history
        self.plot_training_history(experiment_name)
        
        logger.info("Training completed!")
        return history
    
    def plot_training_history(self, experiment_name: str):
        """Plot training history"""
        if self.history is None:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy plot
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss plot
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plot_path = os.path.join(self.results_path, f"{experiment_name}_training_history.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training plots saved to {plot_path}")
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        if self.model is None:
            logger.error("No trained model found")
            return
        
        # Create test generator
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_generator = test_datagen.flow_from_directory(
            os.path.join(self.data_path, 'test'),
            target_size=(224, 224),
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            classes=['ASD', 'TD']
        )
        
        logger.info("Evaluating model on test set...")
        
        # Evaluate
        test_loss, test_accuracy = self.model.evaluate(test_generator, verbose=1)
        
        logger.info(f"Test Results:")
        logger.info(f"  Test Loss: {test_loss:.4f}")
        logger.info(f"  Test Accuracy: {test_accuracy:.4f}")
        
        return test_loss, test_accuracy


def main():
    """Main training function"""
    print("🚀 ASD Detection Model Training (Optimized)")
    print("="*50)
    
    trainer = OptimizedASDTrainer()
    
    try:
        # Get experiment name
        experiment_name = input("Enter experiment name (or press Enter for auto-generated): ").strip()
        if not experiment_name:
            experiment_name = None
        
        # Train model
        history = trainer.train(experiment_name)
        
        # Evaluate model
        trainer.evaluate_model()
        
        # Show final results
        final_val_acc = max(history.history['val_accuracy'])
        final_train_acc = max(history.history['accuracy'])
        
        print(f"\n✅ Training Completed Successfully!")
        print(f"Best Training Accuracy: {final_train_acc:.4f}")
        print(f"Best Validation Accuracy: {final_val_acc:.4f}")
        print(f"Total Epochs: {len(history.history['accuracy'])}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
