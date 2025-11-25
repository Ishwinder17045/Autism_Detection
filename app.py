#!/usr/bin/env python3
"""
ASD Detection Web Application - Flask Backend
Simple Flask API for ASD detection with image upload
"""

from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
from torchvision import transforms
import timm
from PIL import Image
import io
import base64
import time
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
    """ASD Detection Predictor for Web Application"""
    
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
        
        logger.info(f"ASD Predictor initialized on {self.device}")
    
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
        
        logger.info(f"Model loaded successfully from {model_path}")
        return model
    
    def predict(self, image):
        """Make prediction on a PIL image"""
        try:
            # Apply transforms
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
            logger.error(f"Prediction error: {e}")
            raise

# Initialize Flask app
app = Flask(__name__)

# Initialize predictor (global variable)
predictor = None

def init_predictor():
    """Initialize the ASD predictor"""
    global predictor
    # Use a path relative to this file so it works both locally and in Docker/HF Spaces
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "pytorch_results" / "pytorch_efficientnet_asd_best_model.pth"
    
    try:
        predictor = ASDPredictor(model_path)
        return True
    except Exception as e:
        logger.error(f"Failed to initialize predictor: {e}")
        return False

def allowed_file(filename):
    """Check if file has allowed extension"""
    allowed_extensions = {'jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for image prediction"""
    try:
        if predictor is None:
            return jsonify({'error': 'AI model not loaded. Please restart the server.'}), 500
        
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file format. Supported: JPG, JPEG, PNG, GIF, BMP, TIFF'}), 400
        
        # Process image
        try:
            # Read and convert image
            image = Image.open(io.BytesIO(file.read())).convert('RGB')
            
            # Make prediction
            result = predictor.predict(image)
            
            # Add success status
            result['status'] = 'success'
            
            return jsonify(result)
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
    
    except Exception as e:
        logger.error(f"Request processing error: {e}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    status = {
        'status': 'healthy',
        'model_loaded': predictor is not None,
        'device': str(predictor.device) if predictor else 'unknown'
    }
    
    if torch.cuda.is_available():
        status['gpu'] = {
            'available': True,
            'name': torch.cuda.get_device_name(0)
        }
    else:
        status['gpu'] = {'available': False}
    
    return jsonify(status)

if __name__ == '__main__':
    print("🚀 Starting ASD Detection Web Application")
    print("=" * 60)
    
    # Initialize predictor
    print("🤖 Loading AI model...")
    if init_predictor():
        print("✅ Model loaded successfully!")
        
        if torch.cuda.is_available():
            print(f"🎮 Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("💻 Using CPU")
        
        print()
        print("🌐 Starting web server...")
        print("   📡 Local:  http://localhost:7860")
        print("   📡 Network: http://0.0.0.0:7860")
        print()
        print("Press Ctrl+C to stop the server")
        print("=" * 60)
        
        # Run Flask app on port 7860 for Hugging Face Spaces/Docker
        app.run(debug=False, host='0.0.0.0', port=7860)
    else:
        print("❌ Failed to load AI model")
        print("Please ensure the model file exists:")
        print("pytorch_results/pytorch_efficientnet_asd_best_model.pth (relative to this script)")
        exit(1)
