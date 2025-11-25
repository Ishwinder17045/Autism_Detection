#!/usr/bin/env python3
"""
EfficientNet Model Implementation for ASD Detection Project
Implements EfficientNet-B4 with custom classification head
"""

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB4, EfficientNetB5
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, 
    BatchNormalization, Activation
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
import yaml
from typing import Tuple, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ASDEfficientNetModel:
    """EfficientNet model for ASD detection"""
    
    def __init__(self, config_path: str = "D:/warp autism/config/config.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.input_shape = tuple(self.config['model']['input_shape'])
        self.num_classes = self.config['data']['num_classes']
        self.model_name = self.config['model']['architecture']
        
        # Model configuration
        self.dropout_rate = self.config['model']['dropout_rate']
        self.dense_units = self.config['model']['dense_units']
        self.activation = self.config['model']['activation']
        self.final_activation = self.config['model']['final_activation']
        
        # Training configuration
        self.learning_rate = self.config['training']['initial_learning_rate']
        self.optimizer_name = self.config['training']['optimizer']
        
        # Hardware configuration
        self.mixed_precision = self.config['hardware']['mixed_precision']
        
        if self.mixed_precision:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
            logger.info("Mixed precision training enabled")
        
        self.model = None
        
    def create_base_model(self) -> tf.keras.Model:
        """Create the base EfficientNet model"""
        logger.info(f"Creating base model: {self.model_name}")
        
        if self.model_name == "efficientnet-b4":
            base_model = EfficientNetB4(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape,
                pooling=None
            )
        elif self.model_name == "efficientnet-b5":
            base_model = EfficientNetB5(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape,
                pooling=None
            )
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
        
        # Freeze base model initially for transfer learning
        base_model.trainable = False
        logger.info(f"Base model created with {len(base_model.layers)} layers (frozen)")
        
        return base_model
    
    def create_classification_head(self, base_model: tf.keras.Model) -> tf.keras.Model:
        """Create custom classification head"""
        logger.info("Creating custom classification head...")
        
        # Global Average Pooling
        x = GlobalAveragePooling2D(name='global_avg_pool')(base_model.output)
        
        # First dense layer with batch normalization and dropout
        x = Dense(
            self.dense_units,
            kernel_regularizer=l2(0.01),
            name='dense_1'
        )(x)
        x = BatchNormalization(name='bn_1')(x)
        x = Activation(self.activation, name='activation_1')(x)
        x = Dropout(self.dropout_rate, name='dropout_1')(x)
        
        # Second dense layer (optional, for more complexity)
        x = Dense(
            self.dense_units // 2,
            kernel_regularizer=l2(0.01),
            name='dense_2'
        )(x)
        x = BatchNormalization(name='bn_2')(x)
        x = Activation(self.activation, name='activation_2')(x)
        x = Dropout(self.dropout_rate / 2, name='dropout_2')(x)
        
        # Final classification layer
        if self.mixed_precision:
            # For mixed precision, ensure output is float32
            predictions = Dense(
                self.num_classes,
                activation=self.final_activation,
                name='predictions',
                dtype='float32'
            )(x)
        else:
            predictions = Dense(
                self.num_classes,
                activation=self.final_activation,
                name='predictions'
            )(x)
        
        # Create the complete model
        model = Model(inputs=base_model.input, outputs=predictions, name='ASD_EfficientNet')
        
        logger.info(f"Classification head created. Total parameters: {model.count_params():,}")
        
        return model
    
    def build_model(self) -> tf.keras.Model:
        """Build the complete model"""
        logger.info("Building ASD detection model...")
        
        # Create base model
        base_model = self.create_base_model()
        
        # Create complete model with classification head
        self.model = self.create_classification_head(base_model)
        
        # Compile model
        self.compile_model()
        
        # Print model summary
        logger.info("Model architecture:")
        self.model.summary()
        
        return self.model
    
    def compile_model(self):
        """Compile the model with optimizer, loss, and metrics"""
        logger.info("Compiling model...")
        
        # Setup optimizer
        if self.optimizer_name.lower() == 'adam':
            optimizer = Adam(learning_rate=self.learning_rate)
        else:
            optimizer = self.optimizer_name
        
        # Setup loss function
        loss = self.config['training']['loss_function']
        
        # Setup metrics
        metrics = ['accuracy']
        
        # Add additional metrics if specified
        if 'precision' in self.config['training']['metrics']:
            metrics.append(tf.keras.metrics.Precision(name='precision'))
        if 'recall' in self.config['training']['metrics']:
            metrics.append(tf.keras.metrics.Recall(name='recall'))
        if 'f1_score' in self.config['training']['metrics']:
            metrics.append(self.f1_score)
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        logger.info(f"Model compiled with {self.optimizer_name} optimizer")
    
    def f1_score(self, y_true, y_pred):
        """Calculate F1 score"""
        def recall(y_true, y_pred):
            true_positives = tf.keras.backend.sum(tf.keras.backend.round(tf.keras.backend.clip(y_true * y_pred, 0, 1)))
            possible_positives = tf.keras.backend.sum(tf.keras.backend.round(tf.keras.backend.clip(y_true, 0, 1)))
            recall = true_positives / (possible_positives + tf.keras.backend.epsilon())
            return recall
        
        def precision(y_true, y_pred):
            true_positives = tf.keras.backend.sum(tf.keras.backend.round(tf.keras.backend.clip(y_true * y_pred, 0, 1)))
            predicted_positives = tf.keras.backend.sum(tf.keras.backend.round(tf.keras.backend.clip(y_pred, 0, 1)))
            precision = true_positives / (predicted_positives + tf.keras.backend.epsilon())
            return precision
        
        precision = precision(y_true, y_pred)
        recall = recall(y_true, y_pred)
        
        return 2 * ((precision * recall) / (precision + recall + tf.keras.backend.epsilon()))
    
    def unfreeze_base_model(self, layers_to_unfreeze: Optional[int] = None):
        """Unfreeze base model layers for fine-tuning"""
        if self.model is None:
            raise ValueError("Model must be built first")
        
        base_model = self.model.layers[0]
        
        if layers_to_unfreeze is None:
            # Unfreeze all layers
            base_model.trainable = True
            logger.info("All base model layers unfrozen for fine-tuning")
        else:
            # Unfreeze only the top layers
            base_model.trainable = True
            for layer in base_model.layers[:-layers_to_unfreeze]:
                layer.trainable = False
            
            logger.info(f"Unfroze top {layers_to_unfreeze} layers for fine-tuning")
        
        # Recompile with lower learning rate for fine-tuning
        fine_tune_lr = self.learning_rate / 10
        self.model.compile(
            optimizer=Adam(learning_rate=fine_tune_lr),
            loss=self.config['training']['loss_function'],
            metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), 
                    tf.keras.metrics.Recall(name='recall')]
        )
        
        logger.info(f"Model recompiled with learning rate: {fine_tune_lr}")
    
    def get_model_summary(self) -> str:
        """Get detailed model summary"""
        if self.model is None:
            return "Model not built yet"
        
        summary_lines = []
        self.model.summary(print_fn=lambda x: summary_lines.append(x))
        return '\n'.join(summary_lines)
    
    def save_model_architecture(self, filepath: str):
        """Save model architecture to JSON"""
        if self.model is None:
            raise ValueError("Model must be built first")
        
        model_json = self.model.to_json()
        with open(filepath, 'w') as f:
            f.write(model_json)
        
        logger.info(f"Model architecture saved to {filepath}")
    
    def load_weights(self, weights_path: str):
        """Load pre-trained weights"""
        if self.model is None:
            raise ValueError("Model must be built first")
        
        self.model.load_weights(weights_path)
        logger.info(f"Weights loaded from {weights_path}")
    
    def get_feature_extractor(self) -> tf.keras.Model:
        """Get feature extractor (model without classification head)"""
        if self.model is None:
            raise ValueError("Model must be built first")
        
        # Get the layer before the final dense layers
        feature_layer = self.model.get_layer('global_avg_pool')
        feature_extractor = Model(
            inputs=self.model.input,
            outputs=feature_layer.output,
            name='feature_extractor'
        )
        
        return feature_extractor


def main():
    """Main function for testing model creation"""
    print("ASD Detection EfficientNet Model")
    print("="*40)
    
    # Create model
    model_builder = ASDEfficientNetModel()
    
    try:
        # Build model
        model = model_builder.build_model()
        
        # Print summary
        print("\nModel Summary:")
        print(model_builder.get_model_summary())
        
        # Save architecture
        architecture_path = "D:/warp autism/models/model_architecture.json"
        model_builder.save_model_architecture(architecture_path)
        
        # Test feature extractor
        feature_extractor = model_builder.get_feature_extractor()
        print(f"\nFeature extractor output shape: {feature_extractor.output_shape}")
        
        print("\n✅ Model created successfully!")
        
    except Exception as e:
        print(f"❌ Error creating model: {e}")


if __name__ == "__main__":
    main()