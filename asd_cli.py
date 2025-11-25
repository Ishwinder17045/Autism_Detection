#!/usr/bin/env python3
"""
ASD Detection CLI - Simple Command Line Interface
Usage: python asd_cli.py <image_path>
"""

import argparse
import sys
import torch
import torch.nn as nn
from torchvision import transforms
import timm
from PIL import Image
from pathlib import Path
import time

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

class ASDPredictor:
    """Simple ASD Detection Predictor"""
    
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_names = ['ASD', 'TD']  # 0: ASD, 1: TD (Typically Developing)
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Setup transforms (same as validation)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _load_model(self, model_path):
        """Load trained model"""
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Create model
        model = EfficientNetASD(num_classes=2, pretrained=False)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        model.to(self.device)
        model.eval()
        
        return model
    
    def predict(self, image_path):
        """Make prediction on a single image"""
        try:
            # Load and process image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Make prediction
            start_time = time.time()
            with torch.no_grad():
                output = self.model(image_tensor)
                probabilities = torch.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            prediction_time = time.time() - start_time
            
            result = {
                'prediction': self.class_names[predicted_class],
                'confidence': confidence,
                'asd_probability': probabilities[0][0].item(),
                'td_probability': probabilities[0][1].item(),
                'prediction_time': prediction_time
            }
            
            return result
            
        except Exception as e:
            raise Exception(f"Prediction failed: {str(e)}")

def validate_image_path(image_path):
    """Validate that the image path exists and is a valid image file"""
    path = Path(image_path)
    
    if not path.exists():
        print(f"Error: File does not exist: {image_path}")
        return False
    
    if not path.is_file():
        print(f"Error: Path is not a file: {image_path}")
        return False
    
    # Check if it's a valid image extension
    valid_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff'}
    if path.suffix.lower() not in valid_extensions:
        print(f"Error: Invalid image format. Supported formats: {', '.join(valid_extensions)}")
        return False
    
    return True

def format_confidence(confidence):
    """Format confidence score with appropriate styling"""
    percentage = confidence * 100
    
    if percentage >= 95:
        return f"{percentage:.1f}% (Very High)"
    elif percentage >= 80:
        return f"{percentage:.1f}% (High)"
    elif percentage >= 70:
        return f"{percentage:.1f}% (Medium)"
    elif percentage >= 50:
        return f"{percentage:.1f}% (Low)"
    else:
        return f"{percentage:.1f}% (Very Low)"

def print_result(result, image_path):
    """Print prediction result in simple text format"""
    print()
    print("=" * 50)
    print("ASD DETECTION RESULT")
    print("=" * 50)
    print(f"Image: {Path(image_path).name}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {format_confidence(result['confidence'])}")
    print()
    print("Detailed Probabilities:")
    print(f"  ASD: {result['asd_probability']*100:.1f}%")
    print(f"  TD:  {result['td_probability']*100:.1f}%")
    print()
    print(f"Processing Time: {result['prediction_time']:.3f} seconds")
    print("=" * 50)
    
    # Add interpretation
    if result['prediction'] == 'ASD':
        if result['confidence'] >= 0.8:
            print("INTERPRETATION: Strong indication of ASD characteristics")
        else:
            print("INTERPRETATION: Possible ASD characteristics (low confidence)")
    else:
        if result['confidence'] >= 0.8:
            print("INTERPRETATION: Typical development characteristics")
        else:
            print("INTERPRETATION: Likely typical development (low confidence)")
    
    print()
    print("DISCLAIMER: This is an AI screening tool for research purposes.")
    print("Please consult healthcare professionals for medical advice.")
    print("=" * 50)

def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description='ASD Detection CLI - Analyze facial images for autism spectrum disorder indicators',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python asd_cli.py image.jpg
  python asd_cli.py "C:/path/to/image.png"
  python asd_cli.py ./test_images/sample.jpg

Supported formats: JPG, JPEG, PNG, GIF, BMP, TIFF
        """
    )
    
    parser.add_argument(
        'image_path',
        help='Path to the image file to analyze'
    )
    
    parser.add_argument(
        '-v', '--version',
        action='version',
        version='ASD Detection CLI v1.0'
    )
    
    # Parse arguments
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    
    args = parser.parse_args()
    
    # Print header
    print("ASD Detection CLI v1.0")
    print("Powered by EfficientNet-B4 Deep Learning Model")
    print()
    
    # Validate image path
    if not validate_image_path(args.image_path):
        sys.exit(1)
    
    # Check if model exists
    model_path = "D:/warp autism/pytorch_results/pytorch_efficientnet_asd_best_model.pth"
    if not Path(model_path).exists():
        print("Error: Trained model not found!")
        print(f"Expected location: {model_path}")
        print("Please train the model first using pytorch_train.py")
        sys.exit(1)
    
    try:
        # Initialize predictor
        print("Loading AI model...")
        predictor = ASDPredictor(model_path)
        
        # Check device
        device_info = "GPU" if torch.cuda.is_available() else "CPU"
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"Using {device_info}: {gpu_name}")
        else:
            print(f"Using {device_info}")
        
        print("Model loaded successfully!")
        print()
        print("Analyzing image...")
        
        # Make prediction
        result = predictor.predict(args.image_path)
        
        # Print result
        print_result(result, args.image_path)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()