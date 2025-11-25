#!/usr/bin/env python3
"""
Training Pipeline for ASD Detection Project
Handles complete training process with callbacks, monitoring, and fine-tuning
"""

import os
import yaml
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    CSVLogger, TensorBoard
)
from datetime import datetime
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional

# Import our custom modules
import sys
sys.path.append('D:/warp autism/src')

from model.efficientnet_model import ASDEfficientNetModel
from data_preprocessing.preprocessing import DataPreprocessor

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ASDTrainer:
    """Complete training pipeline for ASD detection model"""
    
    def __init__(self, config_path: str = "D:/warp autism/config/config.yaml"):
        """Initialize trainer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_path = self.config['data']['processed_path']
        self.model_path = self.config['paths']['models']
        self.checkpoints_path = self.config['paths']['checkpoints']
        self.logs_path = self.config['paths']['logs']
        self.results_path = self.config['paths']['results']
        
        # Training parameters
        self.batch_size = self.config['training']['batch_size']
        self.epochs = self.config['training']['epochs']
        
        # Create directories
        Path(self.checkpoints_path).mkdir(parents=True, exist_ok=True)
        Path(self.logs_path).mkdir(parents=True, exist_ok=True)
        Path(self.results_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.model_builder = None
        self.model = None
        self.preprocessor = None
        self.history = None
        
        # Setup GPU memory growth
        self.setup_gpu()
        
    def setup_gpu(self):
        """Configure GPU settings for optimal training"""
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                # Enable memory growth
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                # Set memory limit if specified in config
                if 'gpu_memory_limit' in self.config['hardware']:
                    tf.config.set_logical_device_configuration(
                        gpus[0],
                        [tf.config.LogicalDeviceConfiguration(
                            memory_limit=self.config['hardware']['gpu_memory_limit'])]
                    )
                
                logger.info(f"GPU configured: {len(gpus)} GPU(s) available")
            except RuntimeError as e:
                logger.error(f"GPU configuration error: {e}")
        else:
            logger.warning("No GPUs found. Training on CPU.")
    
    def setup_callbacks(self, experiment_name: str) -> List[tf.keras.callbacks.Callback]:
        """Setup training callbacks"""
        callbacks = []
        
        # Model checkpoint
        checkpoint_path = os.path.join(
            self.checkpoints_path, 
            f"{experiment_name}_best.h5"
        )
        checkpoint = ModelCheckpoint(
            checkpoint_path,
            monitor=self.config['training']['checkpoint_monitor'],
            verbose=1,
            save_best_only=self.config['training']['save_best_only'],
            save_weights_only=self.config['training']['save_weights_only'],
            mode='max'
        )
        callbacks.append(checkpoint)
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor=self.config['training']['early_stopping_monitor'],
            patience=self.config['training']['early_stopping_patience'],
            verbose=1,
            restore_best_weights=True,
            mode='max'
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=self.config['training']['reduce_lr_factor'],
            patience=self.config['training']['reduce_lr_patience'],
            min_lr=self.config['training']['min_learning_rate'],
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # CSV Logger
        csv_path = os.path.join(self.logs_path, f"{experiment_name}_training.csv")
        csv_logger = CSVLogger(csv_path, append=True)
        callbacks.append(csv_logger)
        
        # TensorBoard
        tb_path = os.path.join(self.logs_path, f"tensorboard/{experiment_name}")
        tensorboard = TensorBoard(
            log_dir=tb_path,
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch'
        )
        callbacks.append(tensorboard)
        
        logger.info(f"Setup {len(callbacks)} callbacks for training")
        return callbacks
    
    def train_initial_phase(self, experiment_name: str) -> tf.keras.callbacks.History:
        """Train the model with frozen base layers (transfer learning)"""
        logger.info("Starting initial training phase (frozen base model)...")
        
        # Initialize model and preprocessor
        self.model_builder = ASDEfficientNetModel()
        self.model = self.model_builder.build_model()
        self.preprocessor = DataPreprocessor()
        
        # Create data generators
        train_gen, val_gen, test_gen = self.preprocessor.create_tensorflow_generators(self.data_path)
        
        # Calculate class weights
        class_weights = self.preprocessor.calculate_class_weights(self.data_path)
        
        # Setup callbacks
        callbacks = self.setup_callbacks(f"{experiment_name}_initial")
        
        # Calculate steps per epoch
        steps_per_epoch = train_gen.samples // self.batch_size
        validation_steps = val_gen.samples // self.batch_size
        
        logger.info(f"Training steps per epoch: {steps_per_epoch}")
        logger.info(f"Validation steps: {validation_steps}")
        
        # Train model
        initial_epochs = min(20, self.epochs // 4)  # First quarter or 20 epochs max
        
        history = self.model.fit(
            train_gen,
            steps_per_epoch=steps_per_epoch,
            validation_data=val_gen,
            validation_steps=validation_steps,
            epochs=initial_epochs,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        logger.info("Initial training phase completed")
        return history
    
    def train_complete(self, experiment_name: Optional[str] = None) -> Dict:
        """Complete training pipeline"""
        if experiment_name is None:
            experiment_name = f"asd_efficientnet_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Starting complete training pipeline: {experiment_name}")
        
        try:
            # Phase 1: Initial training with frozen base
            initial_history = self.train_initial_phase(experiment_name)
            
            # Save model
            final_model_path = os.path.join(
                self.config['paths']['final_model'], 
                f"{experiment_name}_final.h5"
            )
            self.model.save(final_model_path)
            logger.info(f"Model saved to {final_model_path}")
            
            # Store history
            self.history = {
                'initial': initial_history.history,
                'experiment_name': experiment_name
            }
            
            logger.info("Training pipeline finished successfully!")
            return self.history
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise


def main():
    """Main function for standalone training"""
    print("ASD Detection Model Training")
    print("="*40)
    
    # Create trainer
    trainer = ASDTrainer()
    
    try:
        # Start training
        experiment_name = input("Enter experiment name (or press Enter for auto-generated): ").strip()
        if not experiment_name:
            experiment_name = None
        
        history = trainer.train_complete(experiment_name)
        
        print("\n✅ Training completed successfully!")
        print(f"Experiment: {history['experiment_name']}")
        
        if 'initial' in history:
            print(f"Training epochs: {len(history['initial']['accuracy'])}")
            best_val_acc = max(history['initial']['val_accuracy'])
            print(f"Best validation accuracy: {best_val_acc:.4f}")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    main()