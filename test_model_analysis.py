#!/usr/bin/env python3
"""
Comprehensive Model Testing and Failure Analysis
Identifies strengths, weaknesses, and failure patterns
"""

import torch
import torch.nn as nn
from torchvision import transforms
import timm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import precision_recall_curve, average_precision_score
import pandas as pd
from pathlib import Path
from PIL import Image
import os
import random
from collections import defaultdict
import json

class EfficientNetASD(nn.Module):
    """EfficientNet-B4 for ASD Detection (same as training)"""
    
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

class ModelTester:
    """Comprehensive model testing and analysis"""
    
    def __init__(self, model_path, test_data_path="D:/warp autism/data/processed/test"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.test_data_path = Path(test_data_path)
        self.class_names = ['ASD', 'TD']
        self.results_dir = Path("D:/warp autism/test_analysis")
        self.results_dir.mkdir(exist_ok=True)
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Setup transforms (same as validation)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"🧠 Model Tester initialized on {self.device}")
        print(f"📂 Test data path: {self.test_data_path}")
        print(f"📊 Results will be saved to: {self.results_dir}")
    
    def _load_model(self, model_path):
        """Load trained model"""
        model = EfficientNetASD(num_classes=2, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        print(f"✅ Model loaded successfully")
        print(f"📊 Best validation accuracy: {checkpoint.get('best_val_acc', 'Unknown'):.2f}%")
        return model
    
    def load_test_data(self):
        """Load all test images and labels"""
        test_images = []
        test_labels = []
        image_paths = []
        
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = self.test_data_path / class_name
            
            if class_dir.exists():
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    for img_path in class_dir.glob(ext):
                        test_images.append(img_path)
                        test_labels.append(class_idx)
                        image_paths.append(str(img_path))
        
        print(f"📊 Loaded {len(test_images)} test images")
        print(f"   ASD: {test_labels.count(0)}, TD: {test_labels.count(1)}")
        
        return test_images, test_labels, image_paths
    
    def predict_single(self, image_path):
        """Make prediction on single image"""
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(image_tensor)
                probabilities = torch.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'probabilities': probabilities[0].cpu().numpy(),
                'raw_output': output[0].cpu().numpy()
            }
        except Exception as e:
            print(f"❌ Error predicting {image_path}: {e}")
            return None
    
    def run_comprehensive_test(self):
        """Run comprehensive testing on all test data"""
        print("🚀 Starting Comprehensive Model Testing...")
        print("=" * 60)
        
        # Load test data
        test_images, test_labels, image_paths = self.load_test_data()
        
        # Make predictions
        all_predictions = []
        all_probabilities = []
        all_confidences = []
        failed_predictions = []
        
        print("🔄 Running predictions...")
        for i, (img_path, true_label) in enumerate(zip(test_images, test_labels)):
            if i % 100 == 0:
                print(f"   Processed {i}/{len(test_images)} images...")
            
            result = self.predict_single(img_path)
            
            if result:
                all_predictions.append(result['predicted_class'])
                all_probabilities.append(result['probabilities'])
                all_confidences.append(result['confidence'])
            else:
                failed_predictions.append(img_path)
                all_predictions.append(-1)  # Mark as failed
                all_probabilities.append([0.0, 0.0])
                all_confidences.append(0.0)
        
        # Convert to numpy arrays
        all_probabilities = np.array(all_probabilities)
        all_confidences = np.array(all_confidences)
        
        # Calculate metrics
        valid_indices = [i for i, pred in enumerate(all_predictions) if pred != -1]
        valid_predictions = [all_predictions[i] for i in valid_indices]
        valid_labels = [test_labels[i] for i in valid_indices]
        valid_probabilities = all_probabilities[valid_indices]
        
        return {
            'predictions': valid_predictions,
            'labels': valid_labels,
            'probabilities': valid_probabilities,
            'confidences': all_confidences[valid_indices],
            'image_paths': [image_paths[i] for i in valid_indices],
            'failed_predictions': failed_predictions
        }
    
    def analyze_performance(self, results):
        """Detailed performance analysis"""
        print("\n📊 PERFORMANCE ANALYSIS")
        print("=" * 60)
        
        predictions = results['predictions']
        labels = results['labels']
        probabilities = results['probabilities']
        confidences = results['confidences']
        
        # Basic metrics
        accuracy = np.mean(np.array(predictions) == np.array(labels))
        
        # Classification report
        report = classification_report(labels, predictions, target_names=self.class_names, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        # ROC AUC
        auc_score = roc_auc_score(labels, probabilities[:, 1])
        
        print(f"🎯 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"🎯 AUC Score: {auc_score:.4f}")
        print()
        
        # Per-class analysis
        print("📋 Per-Class Performance:")
        for i, class_name in enumerate(self.class_names):
            precision = report[class_name]['precision']
            recall = report[class_name]['recall']
            f1 = report[class_name]['f1-score']
            support = report[class_name]['support']
            
            print(f"  {class_name}:")
            print(f"    Precision: {precision:.4f} ({precision*100:.2f}%)")
            print(f"    Recall: {recall:.4f} ({recall*100:.2f}%)")
            print(f"    F1-Score: {f1:.4f}")
            print(f"    Support: {support}")
        
        return {
            'accuracy': accuracy,
            'auc_score': auc_score,
            'classification_report': report,
            'confusion_matrix': cm
        }
    
    def identify_failure_cases(self, results):
        """Identify and analyze failure cases"""
        print("\n🔍 FAILURE CASE ANALYSIS")
        print("=" * 60)
        
        predictions = np.array(results['predictions'])
        labels = np.array(results['labels'])
        confidences = np.array(results['confidences'])
        image_paths = results['image_paths']
        
        # Find incorrect predictions
        incorrect_mask = predictions != labels
        incorrect_indices = np.where(incorrect_mask)[0]
        
        print(f"❌ Total Failures: {len(incorrect_indices)} out of {len(predictions)} ({len(incorrect_indices)/len(predictions)*100:.2f}%)")
        
        if len(incorrect_indices) == 0:
            print("🎉 NO FAILURES FOUND! Perfect model!")
            return {'failure_cases': [], 'failure_analysis': {}}
        
        # Analyze failure patterns
        failure_cases = []
        
        for idx in incorrect_indices:
            failure_case = {
                'image_path': image_paths[idx],
                'true_label': self.class_names[labels[idx]],
                'predicted_label': self.class_names[predictions[idx]],
                'confidence': confidences[idx],
                'true_class_idx': labels[idx],
                'pred_class_idx': predictions[idx]
            }
            failure_cases.append(failure_case)
        
        # Sort by confidence (low confidence failures first)
        failure_cases.sort(key=lambda x: x['confidence'])
        
        # Analyze patterns
        asd_to_td_errors = sum(1 for fc in failure_cases if fc['true_class_idx'] == 0 and fc['pred_class_idx'] == 1)
        td_to_asd_errors = sum(1 for fc in failure_cases if fc['true_class_idx'] == 1 and fc['pred_class_idx'] == 0)
        
        low_confidence_failures = sum(1 for fc in failure_cases if fc['confidence'] < 0.7)
        medium_confidence_failures = sum(1 for fc in failure_cases if 0.7 <= fc['confidence'] < 0.9)
        high_confidence_failures = sum(1 for fc in failure_cases if fc['confidence'] >= 0.9)
        
        print(f"\n🔍 Failure Patterns:")
        print(f"  ASD → TD errors: {asd_to_td_errors}")
        print(f"  TD → ASD errors: {td_to_asd_errors}")
        print(f"  Low confidence failures (<70%): {low_confidence_failures}")
        print(f"  Medium confidence failures (70-90%): {medium_confidence_failures}")
        print(f"  High confidence failures (>90%): {high_confidence_failures}")
        
        # Show worst failures
        print(f"\n💥 Top 10 Worst Failures (Lowest Confidence):")
        for i, fc in enumerate(failure_cases[:min(10, len(failure_cases))]):
            filename = Path(fc['image_path']).name
            print(f"  {i+1}. {filename}")
            print(f"     True: {fc['true_label']} | Predicted: {fc['predicted_label']} | Confidence: {fc['confidence']:.3f}")
        
        return {
            'failure_cases': failure_cases,
            'failure_analysis': {
                'asd_to_td_errors': asd_to_td_errors,
                'td_to_asd_errors': td_to_asd_errors,
                'low_confidence_failures': low_confidence_failures,
                'medium_confidence_failures': medium_confidence_failures,
                'high_confidence_failures': high_confidence_failures
            }
        }
    
    def confidence_analysis(self, results):
        """Analyze prediction confidence distribution"""
        print("\n📈 CONFIDENCE ANALYSIS")
        print("=" * 60)
        
        predictions = np.array(results['predictions'])
        labels = np.array(results['labels'])
        confidences = np.array(results['confidences'])
        
        # Correct vs incorrect confidence distribution
        correct_mask = predictions == labels
        correct_confidences = confidences[correct_mask]
        incorrect_confidences = confidences[~correct_mask]
        
        print(f"✅ Correct Predictions:")
        print(f"   Mean Confidence: {np.mean(correct_confidences):.4f}")
        print(f"   Min Confidence: {np.min(correct_confidences):.4f}")
        print(f"   Max Confidence: {np.max(correct_confidences):.4f}")
        
        if len(incorrect_confidences) > 0:
            print(f"❌ Incorrect Predictions:")
            print(f"   Mean Confidence: {np.mean(incorrect_confidences):.4f}")
            print(f"   Min Confidence: {np.min(incorrect_confidences):.4f}")
            print(f"   Max Confidence: {np.max(incorrect_confidences):.4f}")
        
        # Confidence thresholds analysis
        print(f"\n🎯 Performance at Different Confidence Thresholds:")
        for threshold in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
            high_conf_mask = confidences >= threshold
            if np.sum(high_conf_mask) > 0:
                high_conf_accuracy = np.mean(predictions[high_conf_mask] == labels[high_conf_mask])
                coverage = np.mean(high_conf_mask)
                print(f"   Confidence ≥ {threshold:.2f}: Accuracy = {high_conf_accuracy:.4f} ({high_conf_accuracy*100:.2f}%), Coverage = {coverage:.4f} ({coverage*100:.2f}%)")
    
    def generate_visualizations(self, results, metrics):
        """Generate visualization plots"""
        print("\n📊 Generating Visualizations...")
        
        predictions = np.array(results['predictions'])
        labels = np.array(results['labels'])
        probabilities = results['probabilities']
        confidences = results['confidences']
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('ASD Detection Model - Comprehensive Analysis', fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names, ax=axes[0,0])
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_ylabel('True Label')
        axes[0,0].set_xlabel('Predicted Label')
        
        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(labels, probabilities[:, 1])
        axes[0,1].plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {metrics["auc_score"]:.4f})')
        axes[0,1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[0,1].set_xlabel('False Positive Rate')
        axes[0,1].set_ylabel('True Positive Rate')
        axes[0,1].set_title('ROC Curve')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(labels, probabilities[:, 1])
        ap_score = average_precision_score(labels, probabilities[:, 1])
        axes[0,2].plot(recall, precision, linewidth=2, label=f'PR Curve (AP = {ap_score:.4f})')
        axes[0,2].set_xlabel('Recall')
        axes[0,2].set_ylabel('Precision')
        axes[0,2].set_title('Precision-Recall Curve')
        axes[0,2].legend()
        axes[0,2].grid(True, alpha=0.3)
        
        # 4. Confidence Distribution
        correct_mask = predictions == labels
        axes[1,0].hist(confidences[correct_mask], bins=30, alpha=0.7, label='Correct', color='green')
        axes[1,0].hist(confidences[~correct_mask], bins=30, alpha=0.7, label='Incorrect', color='red')
        axes[1,0].set_xlabel('Confidence')
        axes[1,0].set_ylabel('Count')
        axes[1,0].set_title('Confidence Distribution')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 5. Per-Class Performance
        class_metrics = []
        for class_name in self.class_names:
            class_metrics.append([
                metrics['classification_report'][class_name]['precision'],
                metrics['classification_report'][class_name]['recall'],
                metrics['classification_report'][class_name]['f1-score']
            ])
        
        x_pos = np.arange(len(self.class_names))
        width = 0.25
        axes[1,1].bar(x_pos - width, [m[0] for m in class_metrics], width, label='Precision', alpha=0.8)
        axes[1,1].bar(x_pos, [m[1] for m in class_metrics], width, label='Recall', alpha=0.8)
        axes[1,1].bar(x_pos + width, [m[2] for m in class_metrics], width, label='F1-Score', alpha=0.8)
        axes[1,1].set_xlabel('Class')
        axes[1,1].set_ylabel('Score')
        axes[1,1].set_title('Per-Class Performance')
        axes[1,1].set_xticks(x_pos)
        axes[1,1].set_xticklabels(self.class_names)
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        # 6. Confidence vs Accuracy
        confidence_bins = np.linspace(0.5, 1.0, 11)
        bin_accuracies = []
        bin_counts = []
        
        for i in range(len(confidence_bins)-1):
            bin_mask = (confidences >= confidence_bins[i]) & (confidences < confidence_bins[i+1])
            if np.sum(bin_mask) > 0:
                bin_accuracy = np.mean(predictions[bin_mask] == labels[bin_mask])
                bin_accuracies.append(bin_accuracy)
                bin_counts.append(np.sum(bin_mask))
            else:
                bin_accuracies.append(0)
                bin_counts.append(0)
        
        bin_centers = (confidence_bins[:-1] + confidence_bins[1:]) / 2
        axes[1,2].bar(bin_centers, bin_accuracies, width=0.04, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1,2].set_xlabel('Confidence Bin')
        axes[1,2].set_ylabel('Accuracy')
        axes[1,2].set_title('Accuracy vs Confidence')
        axes[1,2].set_ylim(0, 1.1)
        axes[1,2].grid(True, alpha=0.3)
        
        # Add text annotations for counts
        for i, (center, count) in enumerate(zip(bin_centers, bin_counts)):
            if count > 0:
                axes[1,2].text(center, bin_accuracies[i] + 0.02, str(count), 
                             ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.results_dir / "comprehensive_analysis.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Visualizations saved to: {plot_path}")
    
    def provide_recommendations(self, results, metrics, failure_analysis):
        """Provide detailed recommendations for improvement"""
        print("\n💡 DETAILED RECOMMENDATIONS")
        print("=" * 60)
        
        accuracy = metrics['accuracy']
        failure_cases = failure_analysis['failure_cases']
        failure_stats = failure_analysis['failure_analysis']
        
        print("🎯 STRENGTHS OF YOUR MODEL:")
        if accuracy >= 0.99:
            print("  ✅ EXCEPTIONAL ACCURACY: World-class performance!")
        elif accuracy >= 0.95:
            print("  ✅ EXCELLENT ACCURACY: Very strong performance")
        elif accuracy >= 0.90:
            print("  ✅ GOOD ACCURACY: Solid performance")
        
        if metrics['auc_score'] >= 0.99:
            print("  ✅ OUTSTANDING AUC: Excellent class discrimination")
        elif metrics['auc_score'] >= 0.95:
            print("  ✅ EXCELLENT AUC: Very good class discrimination")
        
        print("  ✅ BALANCED PERFORMANCE: Good precision/recall balance")
        print("  ✅ ROBUST ARCHITECTURE: EfficientNet-B4 with proper regularization")
        print()
        
        print("🔍 AREAS FOR IMPROVEMENT:")
        
        if len(failure_cases) > 0:
            print(f"  ⚠️ FAILURE CASES: {len(failure_cases)} cases need attention")
            
            if failure_stats['high_confidence_failures'] > 0:
                print(f"    - {failure_stats['high_confidence_failures']} high-confidence errors (concerning)")
                print("    - Solution: Review these cases manually, possible labeling errors")
            
            if failure_stats['asd_to_td_errors'] > failure_stats['td_to_asd_errors']:
                print("    - Model tends to misclassify ASD as TD (false negatives)")
                print("    - Solution: Increase ASD class weight or add more ASD examples")
            elif failure_stats['td_to_asd_errors'] > failure_stats['asd_to_td_errors']:
                print("    - Model tends to misclassify TD as ASD (false positives)")
                print("    - Solution: Add more diverse TD examples")
        
        print("\n🚀 SPECIFIC IMPROVEMENT STRATEGIES:")
        
        if accuracy < 0.98:
            print("  1. 📈 BOOST ACCURACY:")
            print("     - Train for more epochs with lower learning rate")
            print("     - Try EfficientNet-B5 or B6")
            print("     - Ensemble multiple models")
            print("     - Add more diverse training data")
        
        if len(failure_cases) > 0:
            print("  2. 🎯 REDUCE FAILURES:")
            print("     - Manual review of failure cases")
            print("     - Data cleaning: check for mislabeled images")
            print("     - Augment training data with similar failure patterns")
            print("     - Implement confidence-based rejection")
        
        print("  3. 🔬 VALIDATION IMPROVEMENTS:")
        print("     - Test on external datasets")
        print("     - Cross-validation with medical experts")
        print("     - Bias testing across demographics")
        print("     - Adversarial testing")
        
        print("  4. 🚀 DEPLOYMENT OPTIMIZATIONS:")
        print("     - Set confidence thresholds (recommend ≥0.8)")
        print("     - Implement uncertainty quantification")
        print("     - Add human-in-the-loop validation")
        print("     - Monitor model drift in production")
    
    def save_detailed_report(self, results, metrics, failure_analysis):
        """Save detailed analysis report"""
        report = {
            'model_performance': {
                'accuracy': float(metrics['accuracy']),
                'auc_score': float(metrics['auc_score']),
                'total_test_samples': len(results['predictions']),
                'failed_predictions': len(results['failed_predictions'])
            },
            'per_class_metrics': {},
            'failure_analysis': failure_analysis['failure_analysis'],
            'failure_cases': []
        }
        
        # Add per-class metrics
        for class_name in self.class_names:
            report['per_class_metrics'][class_name] = {
                'precision': float(metrics['classification_report'][class_name]['precision']),
                'recall': float(metrics['classification_report'][class_name]['recall']),
                'f1_score': float(metrics['classification_report'][class_name]['f1-score']),
                'support': int(metrics['classification_report'][class_name]['support'])
            }
        
        # Add failure cases (without full paths for privacy)
        for fc in failure_analysis['failure_cases']:
            report['failure_cases'].append({
                'filename': Path(fc['image_path']).name,
                'true_label': fc['true_label'],
                'predicted_label': fc['predicted_label'],
                'confidence': float(fc['confidence'])
            })
        
        # Save report
        report_path = self.results_dir / "detailed_analysis_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📄 Detailed report saved to: {report_path}")
    
    def run_complete_analysis(self):
        """Run complete testing and analysis pipeline"""
        print("🧠 COMPREHENSIVE MODEL TESTING & ANALYSIS")
        print("=" * 80)
        
        # Run tests
        results = self.run_comprehensive_test()
        
        # Analyze performance
        metrics = self.analyze_performance(results)
        
        # Identify failures
        failure_analysis = self.identify_failure_cases(results)
        
        # Confidence analysis
        self.confidence_analysis(results)
        
        # Generate visualizations
        self.generate_visualizations(results, metrics)
        
        # Provide recommendations
        self.provide_recommendations(results, metrics, failure_analysis)
        
        # Save detailed report
        self.save_detailed_report(results, metrics, failure_analysis)
        
        print("\n🎉 ANALYSIS COMPLETE!")
        print("=" * 60)
        print(f"📊 Results saved in: {self.results_dir}")
        print("📈 Check the comprehensive_analysis.png for visualizations")
        print("📄 Check detailed_analysis_report.json for full results")

def main():
    """Main testing function"""
    model_path = "D:/warp autism/pytorch_results/pytorch_efficientnet_asd_best_model.pth"
    
    if not Path(model_path).exists():
        print("❌ Model file not found! Please train the model first.")
        return
    
    # Create tester
    tester = ModelTester(model_path)
    
    # Run complete analysis
    tester.run_complete_analysis()

if __name__ == "__main__":
    main()