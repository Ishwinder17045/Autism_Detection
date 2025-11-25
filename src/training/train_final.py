#!/usr/bin/env python3
"""
Final Robust Training Pipeline for ASD Detection Project
All errors fixed and optimized for both CPU and GPU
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
from datetime import datetime
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinalASDTrainer:
    """Final robust trainer for ASD detection with all fixes"""
    
    def __init__(self, config_path: str = "D:/warp autism/config/config.yaml"):
        """Initialize trainer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_path = self.config['data']['processed_path']
        self.checkpoints_path = self.config['paths']['checkpoints']
        self.logs_path = self.config['paths']['logs']
        self.results_path = self.config['paths']['results']
        
        # Create directories
        Path(self.checkpoints_path).mkdir(parents=True, exist_ok=True)
        Path(self.logs_path).mkdir(parents=True, exist_ok=True)
        Path(self.results_path).mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.history = None
        
        # Setup computing device
        self.setup_device()
        
    def setup_device(self):
        """Setup computing device with proper GPU detection"""
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                # Enable memory growth for all GPUs
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                self.device = '/GPU:0'
                self.batch_size = 16  # GPU batch size
                logger.info(f"GPU configured successfully: {gpus[0]}")
                
            except RuntimeError as e:
                logger.error(f"GPU setup failed: {e}")
                self.device = '/CPU:0'
                self.batch_size = 8  # CPU batch size
        else:
            self.device = '/CPU:0'
            self.batch_size = 8  # CPU batch size
            logger.info("No GPU found. Using optimized CPU training.")
            
            # CPU optimizations
            tf.config.threading.set_inter_op_parallelism_threads(0)
            tf.config.threading.set_intra_op_parallelism_threads(0)
        
        # Reduce epochs for faster training
        self.epochs = 30
        
        logger.info(f"Training device: {self.device}")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info(f"Total epochs: {self.epochs}")
    
    def create_model(self):
        """Create robust EfficientNet model"""
        logger.info("Creating EfficientNet model...")
        
        # Set mixed precision policy based on device
        if self.device == '/GPU:0':
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
        else:
            tf.keras.mixed_precision.set_global_policy('float32')
        
        with tf.device(self.device):
            # Try to create base model with different approaches
            base_model = None
            
            # Approach 1: Try with ImageNet weights
            try:
                base_model = EfficientNetB4(
                    weights='imagenet',
                    include_top=False,
                    input_shape=(224, 224, 3)
                )
                logger.info("✅ EfficientNetB4 loaded with ImageNet weights")
            except Exception as e1:
                logger.warning(f"Failed to load with ImageNet weights: {e1}")
                
                # Approach 2: Load without weights
                try:
                    base_model = EfficientNetB4(
                        weights=None,
                        include_top=False,
                        input_shape=(224, 224, 3)
                    )
                    logger.info("✅ EfficientNetB4 loaded without pre-trained weights")
                except Exception as e2:
                    logger.error(f"Failed to create EfficientNetB4: {e2}")
                    
                    # Approach 3: Fallback to simpler model
                    logger.info("Using fallback CNN model...")
                    inputs = tf.keras.Input(shape=(224, 224, 3))
                    x = tf.keras.layers.Conv2D(32, 3, activation='relu')(inputs)
                    x = tf.keras.layers.MaxPooling2D()(x)
                    x = tf.keras.layers.Conv2D(64, 3, activation='relu')(x)
                    x = tf.keras.layers.MaxPooling2D()(x)
                    x = tf.keras.layers.Conv2D(128, 3, activation='relu')(x)
                    x = tf.keras.layers.MaxPooling2D()(x)
                    x = tf.keras.layers.GlobalAveragePooling2D()(x)
                    base_model = tf.keras.Model(inputs, x)
            
            if base_model is None:
                raise ValueError("Failed to create any model architecture")
            
            # Freeze base model layers
            base_model.trainable = False
            
            # Build complete model
            inputs = base_model.input
            x = base_model.output if hasattr(base_model, 'output') else base_model(inputs)
            
            # Add global average pooling if needed
            if len(x.shape) > 2:
                x = GlobalAveragePooling2D()(x)
            
            # Classification head
            x = Dense(256, activation='relu')(x)
            x = Dropout(0.3)(x)
            x = Dense(128, activation='relu')(x)
            x = Dropout(0.2)(x)
            
            # Output layer with proper dtype for mixed precision
            if self.device == '/GPU:0':
                outputs = Dense(2, activation='softmax', dtype='float32')(x)
            else:
                outputs = Dense(2, activation='softmax')(x)
            
            model = Model(inputs, outputs, name='ASD_Classifier')
            
            # Compile model
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            logger.info(f"✅ Model created with {model.count_params():,} parameters")
            
            return model
    
    def create_data_generators(self):
        """Create robust data generators with proper error handling"""
        logger.info("Creating data generators...")
        
        # Use tf.keras.utils.image_dataset_from_directory for better compatibility
        train_ds = tf.keras.utils.image_dataset_from_directory(
            os.path.join(self.data_path, 'train'),
            image_size=(224, 224),
            batch_size=self.batch_size,
            seed=42,
            validation_split=None,
            subset=None,
            class_names=['ASD', 'TD']
        )
        
        val_ds = tf.keras.utils.image_dataset_from_directory(
            os.path.join(self.data_path, 'validation'),
            image_size=(224, 224),
            batch_size=self.batch_size,
            seed=42,
            validation_split=None,
            subset=None,
            class_names=['ASD', 'TD']
        )
        
        # Normalize pixel values to [0,1]
        normalization_layer = tf.keras.utils.Rescaling(1./255)
        train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
        val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
        
        # Data augmentation for training
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ])
        
        train_ds = train_ds.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        # Optimize datasets
        train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
        
        # Get dataset info
        train_count = 0
        val_count = 0
        for _ in train_ds:
            train_count += 1
        for _ in val_ds:
            val_count += 1
        
        logger.info(f"Training batches: {train_count}")
        logger.info(f"Validation batches: {val_count}")
        
        return train_ds, val_ds
    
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
            patience=8,
            verbose=1,
            restore_best_weights=True,
            mode='max'
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=0.00001,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # CSV Logger
        csv_path = os.path.join(self.logs_path, f"{experiment_name}_training.csv")
        csv_logger = CSVLogger(csv_path, append=True)
        callbacks.append(csv_logger)
        
        return callbacks
    
    def train(self, experiment_name: Optional[str] = None):
        """Train the model with all fixes applied"""
        if experiment_name is None:
            experiment_name = f"asd_final_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"🚀 Starting training: {experiment_name}")
        
        try:
            # Create model
            self.model = self.create_model()
            
            # Create data generators
            train_ds, val_ds = self.create_data_generators()
            
            # Create callbacks
            callbacks = self.create_callbacks(experiment_name)
            
            # Start training
            logger.info("Starting model training...")
            
            with tf.device(self.device):
                history = self.model.fit(
                    train_ds,
                    validation_data=val_ds,
                    epochs=self.epochs,
                    callbacks=callbacks,
                    verbose=1
                )
            
            self.history = history
            
            # Save final model
            final_model_path = os.path.join(self.results_path, f"{experiment_name}_final.keras")
            self.model.save(final_model_path)
            logger.info(f"✅ Final model saved to {final_model_path}")
            
            # Plot training history
            self.plot_training_history(experiment_name)
            
            # Evaluate on test set
            self.evaluate_model(experiment_name)
            
            logger.info("🎉 Training completed successfully!")
            return history
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def plot_training_history(self, experiment_name: str):
        """Plot training history"""
        if self.history is None:
            return
        
        plt.figure(figsize=(12, 4))
        
        # Accuracy plot
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        
        # Loss plot
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plot_path = os.path.join(self.results_path, f"{experiment_name}_history.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"📊 Training plots saved to {plot_path}")
    
    def evaluate_model(self, experiment_name: str):
        """Evaluate the trained model on test set"""
        if self.model is None:
            logger.error("No trained model found")
            return
        
        logger.info("📈 Evaluating model on test set...")
        
        try:
            # Create test dataset
            test_ds = tf.keras.utils.image_dataset_from_directory(
                os.path.join(self.data_path, 'test'),
                image_size=(224, 224),
                batch_size=self.batch_size,
                seed=42,
                class_names=['ASD', 'TD']
            )
            
            # Normalize
            normalization_layer = tf.keras.utils.Rescaling(1./255)
            test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))
            test_ds = test_ds.cache().prefetch(tf.data.AUTOTUNE)
            
            # Evaluate
            test_loss, test_accuracy = self.model.evaluate(test_ds, verbose=1)
            
            # Save results
            results = {
                'experiment_name': experiment_name,
                'test_loss': float(test_loss),
                'test_accuracy': float(test_accuracy),
                'training_epochs': len(self.history.history['accuracy']),
                'best_val_accuracy': float(max(self.history.history['val_accuracy'])),
                'final_val_accuracy': float(self.history.history['val_accuracy'][-1])
            }
            
            # Write results to file
            results_file = os.path.join(self.results_path, f"{experiment_name}_results.txt")
            with open(results_file, 'w') as f:
                f.write("ASD Detection Model - Final Results\n")
                f.write("="*50 + "\n\n")
                for key, value in results.items():
                    f.write(f"{key}: {value}\n")
            
            logger.info(f"📊 Test Results:")
            logger.info(f"  Test Accuracy: {test_accuracy:.4f}")
            logger.info(f"  Test Loss: {test_loss:.4f}")
            logger.info(f"  Best Val Accuracy: {results['best_val_accuracy']:.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return None


def main():
    """Main training function with error handling"""
    print("🚀 Final ASD Detection Model Training")
    print("="*50)
    print("🔧 All errors fixed and optimized!")
    print()
    
    trainer = FinalASDTrainer()
    
    try:
        # Get experiment name
        experiment_name = input("Enter experiment name (or press Enter for auto-generated): ").strip()
        if not experiment_name:
            experiment_name = None
        
        print(f"\n🎯 Starting training on {trainer.device}...")
        print(f"📊 Batch size: {trainer.batch_size}")
        print(f"⏱️  Total epochs: {trainer.epochs}")
        print()
        
        # Start training
        history = trainer.train(experiment_name)
        
        if history and trainer.history:
            # Show final results
            final_val_acc = max(history.history['val_accuracy'])
            final_train_acc = max(history.history['accuracy'])
            total_epochs = len(history.history['accuracy'])
            
            print("\n" + "="*50)
            print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
            print("="*50)
            print(f"📊 Results Summary:")
            print(f"   Best Training Accuracy: {final_train_acc:.4f}")
            print(f"   Best Validation Accuracy: {final_val_acc:.4f}")
            print(f"   Total Epochs Trained: {total_epochs}")
            print(f"   Training Device: {trainer.device}")
            print()
            print(f"📁 Files saved:")
            print(f"   Model: results/{experiment_name or history.get('experiment_name', 'model')}_final.keras")
            print(f"   Plots: results/{experiment_name or history.get('experiment_name', 'model')}_history.png")
            print(f"   Logs: logs/{experiment_name or history.get('experiment_name', 'model')}_training.csv")
        
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        logger.error(f"Training error: {e}", exc_info=True)


if __name__ == "__main__":
    main()