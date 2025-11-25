#!/usr/bin/env python3
"""
Complete PyTorch EfficientNet Training Pipeline for ASD Detection
Optimized for RTX 4050 GPU with 6GB VRAM
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import timm
import os
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import time
from tqdm import tqdm
import yaml
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ASDDataset(Dataset):
    """Custom Dataset for ASD Detection"""
    
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_to_idx = {'ASD': 0, 'TD': 1}
        
        # Load all images and labels
        for class_name in ['ASD', 'TD']:
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob('*.jpg'):
                    self.images.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
                for img_path in class_dir.glob('*.png'):
                    self.images.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
        
        logger.info(f"Loaded {len(self.images)} images from {data_dir}")
        logger.info(f"ASD: {self.labels.count(0)}, TD: {self.labels.count(1)}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class EfficientNetASD(nn.Module):
    """EfficientNet-B4 for ASD Detection"""
    
    def __init__(self, num_classes=2, pretrained=True):
        super(EfficientNetASD, self).__init__()
        
        # Load EfficientNet-B4
        self.backbone = timm.create_model('efficientnet_b4', pretrained=pretrained)
        
        # Get the number of features from the classifier
        num_features = self.backbone.classifier.in_features
        
        # Replace classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class ASDTrainer:
    """Complete training pipeline for ASD detection"""
    
    def __init__(self, data_path="D:/warp autism/data/processed"):
        self.data_path = Path(data_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results_dir = Path("D:/warp autism/pytorch_results")
        self.results_dir.mkdir(exist_ok=True)
        
        # Training parameters optimized for RTX 4050 (6GB VRAM)
        self.batch_size = 32 if self.device.type == 'cuda' else 8
        self.num_epochs = 50
        self.learning_rate = 0.001
        self.weight_decay = 1e-4
        
        logger.info(f"Training device: {self.device}")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info(f"Results directory: {self.results_dir}")
        
        self.setup_transforms()
    
    def setup_transforms(self):
        """Setup data transforms"""
        # Training transforms with augmentation
        self.train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Validation transforms (no augmentation)
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def create_data_loaders(self):
        """Create data loaders"""
        # Create datasets
        train_dataset = ASDDataset(self.data_path / 'train', transform=self.train_transform)
        val_dataset = ASDDataset(self.data_path / 'validation', transform=self.val_transform)
        test_dataset = ASDDataset(self.data_path / 'test', transform=self.val_transform)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True, 
            num_workers=4,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=4,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=4,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        return train_loader, val_loader, test_loader
    
    def train_epoch(self, model, train_loader, criterion, optimizer, epoch):
        """Train for one epoch"""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs} [Train]')
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(output, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, model, val_loader, criterion):
        """Validate the model"""
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(val_loader, desc='Validation'):
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                val_loss += criterion(output, target).item()
                
                _, predicted = torch.max(output, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def train_model(self, experiment_name="pytorch_efficientnet_asd"):
        """Complete training pipeline"""
        logger.info(f"🚀 Starting training: {experiment_name}")
        
        # Create data loaders
        train_loader, val_loader, test_loader = self.create_data_loaders()
        
        # Create model
        model = EfficientNetASD(num_classes=2, pretrained=True)
        model = model.to(self.device)
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=7, verbose=True)
        
        # Training history
        train_losses, train_accs = [], []
        val_losses, val_accs = [], []
        
        best_val_acc = 0.0
        best_model_path = self.results_dir / f"{experiment_name}_best_model.pth"
        
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Training loop
        for epoch in range(self.num_epochs):
            start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(model, train_loader, criterion, optimizer, epoch)
            
            # Validate
            val_loss, val_acc = self.validate(model, val_loader, criterion)
            
            # Update scheduler
            scheduler.step(val_acc)
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'train_acc': train_acc,
                    'val_acc': val_acc
                }, best_model_path)
                logger.info(f"✅ New best model saved! Val Acc: {val_acc:.2f}%")
            
            # Record history
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            
            epoch_time = time.time() - start_time
            
            logger.info(f"Epoch {epoch+1}/{self.num_epochs} completed in {epoch_time:.1f}s")
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            logger.info("-" * 60)
        
        # Plot training history
        self.plot_training_history(train_losses, train_accs, val_losses, val_accs, experiment_name)
        
        # Test the best model
        self.test_model(model, test_loader, best_model_path, experiment_name)
        
        logger.info(f"🎉 Training completed! Best validation accuracy: {best_val_acc:.2f}%")
        
        return {
            'best_val_acc': best_val_acc,
            'train_history': {
                'train_losses': train_losses,
                'train_accs': train_accs,
                'val_losses': val_losses,
                'val_accs': val_accs
            }
        }
    
    def plot_training_history(self, train_losses, train_accs, val_losses, val_accs, experiment_name):
        """Plot training history"""
        plt.figure(figsize=(15, 5))
        
        # Loss plot
        plt.subplot(1, 3, 1)
        plt.plot(train_losses, label='Train Loss', color='blue')
        plt.plot(val_losses, label='Validation Loss', color='red')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # Accuracy plot
        plt.subplot(1, 3, 2)
        plt.plot(train_accs, label='Train Accuracy', color='blue')
        plt.plot(val_accs, label='Validation Accuracy', color='red')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        
        # Learning rate plot
        plt.subplot(1, 3, 3)
        plt.plot(val_accs, color='green', linewidth=2)
        plt.title('Validation Accuracy Trend')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.grid(True)
        
        plt.tight_layout()
        plot_path = self.results_dir / f"{experiment_name}_training_history.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"📊 Training plots saved: {plot_path}")
    
    def test_model(self, model, test_loader, model_path, experiment_name):
        """Test the trained model"""
        # Load best model
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        model.eval()
        all_predictions = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='Testing'):
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                probs = torch.softmax(output, dim=1)
                _, predicted = torch.max(output, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        test_acc = 100. * sum(p == l for p, l in zip(all_predictions, all_labels)) / len(all_labels)
        
        # Classification report
        class_names = ['ASD', 'TD']
        report = classification_report(all_labels, all_predictions, target_names=class_names)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        # ROC AUC
        all_probs = np.array(all_probs)
        auc_score = roc_auc_score(all_labels, all_probs[:, 1])
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        cm_path = self.results_dir / f"{experiment_name}_confusion_matrix.png"
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save results
        results = {
            'test_accuracy': test_acc,
            'auc_score': auc_score,
            'classification_report': report,
            'best_val_acc': checkpoint['best_val_acc']
        }
        
        results_path = self.results_dir / f"{experiment_name}_results.txt"
        with open(results_path, 'w') as f:
            f.write("PyTorch EfficientNet ASD Detection - Test Results\\n")
            f.write("=" * 60 + "\\n\\n")
            f.write(f"Test Accuracy: {test_acc:.2f}%\\n")
            f.write(f"Best Validation Accuracy: {checkpoint['best_val_acc']:.2f}%\\n")
            f.write(f"AUC Score: {auc_score:.4f}\\n\\n")
            f.write("Classification Report:\\n")
            f.write(report)
        
        logger.info(f"📊 Test Results:")
        logger.info(f"  Test Accuracy: {test_acc:.2f}%")
        logger.info(f"  AUC Score: {auc_score:.4f}")
        logger.info(f"  Results saved: {results_path}")
        
        return results

def main():
    """Main training function"""
    print("🚀 PyTorch EfficientNet ASD Detection Training")
    print("=" * 60)
    print("🔥 GPU-Accelerated Training with RTX 4050!")
    print()
    
    # Check GPU
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"🎮 GPU: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        print("💻 Using CPU (GPU not available)")
    
    print()
    
    try:
        # Create trainer
        trainer = ASDTrainer()
        
        # Get experiment name
        experiment_name = input("Enter experiment name (or press Enter for default): ").strip()
        if not experiment_name:
            experiment_name = "pytorch_efficientnet_asd"
        
        print(f"\\n🎯 Starting training: {experiment_name}")
        print(f"📊 Batch size: {trainer.batch_size}")
        print(f"🔄 Epochs: {trainer.num_epochs}")
        print(f"🧠 Model: EfficientNet-B4")
        print()
        
        # Start training
        results = trainer.train_model(experiment_name)
        
        print("\\n" + "=" * 60)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"📊 Best Validation Accuracy: {results['best_val_acc']:.2f}%")
        print(f"📁 Results saved in: pytorch_results/")
        print(f"🤖 Model ready for Flask deployment!")
        
    except KeyboardInterrupt:
        print("\\n⚠️  Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        print(f"\\n❌ Training failed: {e}")

if __name__ == "__main__":
    main()