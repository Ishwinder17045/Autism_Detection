#!/usr/bin/env python3
"""
Flask API for ASD Detection using Trained EfficientNet Model
Web interface for uploading and classifying facial images
"""

import os
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms
import timm
from PIL import Image
import numpy as np
from flask import Flask, request, jsonify, render_template, flash, redirect, url_for
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
MODEL_PATH = "D:/warp autism/pytorch_results/pytorch_efficientnet_asd_best_model.pth"

# Create Flask app
app = Flask(__name__)
app.secret_key = 'asd_detection_secret_key'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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

class ASDPredictor:
    """ASD Detection Predictor"""
    
    def __init__(self, model_path, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        
        logger.info(f"Model loaded from {model_path}")
        logger.info(f"Best validation accuracy: {checkpoint.get('best_val_acc', 'Unknown'):.2f}%")
        
        return model
    
    def predict(self, image):
        """Make prediction on a single image"""
        try:
            # Ensure image is PIL Image
            if not isinstance(image, Image.Image):
                image = Image.open(image)
            
            # Convert to RGB
            image = image.convert('RGB')
            
            # Apply transforms
            image_tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
            image_tensor = image_tensor.to(self.device)
            
            # Make prediction
            with torch.no_grad():
                output = self.model(image_tensor)
                probabilities = torch.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            result = {
                'prediction': self.class_names[predicted_class],
                'confidence': confidence,
                'probabilities': {
                    'ASD': probabilities[0][0].item(),
                    'TD': probabilities[0][1].item()
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise

# Initialize predictor
predictor = None

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def init_predictor():
    """Initialize the predictor"""
    global predictor
    try:
        predictor = ASDPredictor(MODEL_PATH)
        logger.info("Predictor initialized successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize predictor: {e}")
        return False

# Routes
@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
    try:
        if predictor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Read image directly from memory
            image = Image.open(file.stream)
            
            # Make prediction
            result = predictor.predict(image)
            
            # Add interpretation
            if result['prediction'] == 'ASD':
                interpretation = f"The model predicts ASD (Autism Spectrum Disorder) with {result['confidence']:.1%} confidence."
                risk_level = "High" if result['confidence'] > 0.8 else "Medium" if result['confidence'] > 0.6 else "Low"
            else:
                interpretation = f"The model predicts TD (Typically Developing) with {result['confidence']:.1%} confidence."
                risk_level = "Low"
            
            result.update({
                'interpretation': interpretation,
                'risk_level': risk_level,
                'disclaimer': 'This is an AI prediction for research purposes only. Please consult healthcare professionals for medical advice.'
            })
            
            return jsonify(result)
        
        return jsonify({'error': 'Invalid file type'}), 400
        
    except Exception as e:
        logger.error(f"Prediction API error: {e}")
        return jsonify({'error': 'Prediction failed'}), 500

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    """Web interface for file upload"""
    if request.method == 'POST':
        try:
            if predictor is None:
                flash('Model not loaded', 'error')
                return redirect(request.url)
            
            # Check if file is in request
            if 'file' not in request.files:
                flash('No file selected', 'error')
                return redirect(request.url)
            
            file = request.files['file']
            
            if file.filename == '':
                flash('No file selected', 'error')
                return redirect(request.url)
            
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                
                # Save file
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                
                # Make prediction
                result = predictor.predict(file_path)
                
                # Convert image to base64 for display
                with open(file_path, 'rb') as img_file:
                    img_data = base64.b64encode(img_file.read()).decode()
                
                # Clean up uploaded file
                os.remove(file_path)
                
                return render_template('result.html', 
                                     result=result, 
                                     image_data=img_data,
                                     filename=filename)
            
            flash('Invalid file type. Please upload JPG, PNG, or GIF files.', 'error')
            return redirect(request.url)
            
        except Exception as e:
            logger.error(f"Upload error: {e}")
            flash('An error occurred during processing', 'error')
            return redirect(request.url)
    
    return render_template('upload.html')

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
            'name': torch.cuda.get_device_name(0),
            'memory': f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
        }
    else:
        status['gpu'] = {'available': False}
    
    return jsonify(status)

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

if __name__ == '__main__':
    print("🚀 Starting ASD Detection Flask API")
    print("=" * 50)
    
    # Check if model exists
    if not Path(MODEL_PATH).exists():
        print(f"❌ Model file not found: {MODEL_PATH}")
        print("Please train the model first using pytorch_train.py")
        exit(1)
    
    # Initialize predictor
    print("🤖 Loading trained model...")
    if init_predictor():
        print("✅ Model loaded successfully!")
        
        if torch.cuda.is_available():
            print(f"🎮 Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("💻 Using CPU")
        
        print()
        print("📡 API Endpoints:")
        print("  - GET  /           : Web interface")
        print("  - GET  /upload     : File upload page")
        print("  - POST /predict    : API prediction endpoint")
        print("  - GET  /health     : Health check")
        print()
        print("🌐 Starting server...")
        print("   Access at: http://localhost:5000")
        print("   Press Ctrl+C to stop")
        print("=" * 50)
        
        # Create templates if they don't exist
        templates_dir = Path("templates")
        templates_dir.mkdir(exist_ok=True)
        
        # Create basic HTML templates
        if not (templates_dir / "index.html").exists():
            create_html_templates()
        
        # Run Flask app
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load model")
        exit(1)

def create_html_templates():
    """Create basic HTML templates"""
    templates_dir = Path("templates")
    
    # Base template
    base_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}ASD Detection System{% endblock %}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        .result-card { margin-top: 20px; }
        .confidence-bar { height: 20px; }
        .image-preview { max-width: 300px; max-height: 300px; object-fit: contain; }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-primary">
        <div class="container">
            <a class="navbar-brand" href="/">🧠 ASD Detection</a>
        </div>
    </nav>
    
    <div class="container mt-4">
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' }} alert-dismissible fade show">
                        {{ message }}
                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}
        
        {% block content %}{% endblock %}
    </div>
    
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""
    
    # Index template
    index_template = """
{% extends "base.html" %}

{% block content %}
<div class="row justify-content-center">
    <div class="col-md-8">
        <div class="card">
            <div class="card-header">
                <h3 class="card-title">🧠 ASD Detection System</h3>
            </div>
            <div class="card-body">
                <p class="lead">Upload a facial image to detect autism spectrum disorder (ASD) using deep learning.</p>
                <p class="text-muted">
                    This system uses an EfficientNet-B4 model trained on facial images to predict ASD vs typically developing (TD) classification.
                </p>
                
                <div class="d-grid gap-2">
                    <a href="/upload" class="btn btn-primary btn-lg">
                        📤 Upload Image
                    </a>
                </div>
                
                <hr>
                <div class="alert alert-warning">
                    <strong>⚠️ Disclaimer:</strong> This is an AI system for research purposes only. 
                    The predictions should not be used for medical diagnosis. Please consult healthcare professionals for medical advice.
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}
"""
    
    # Upload template
    upload_template = """
{% extends "base.html" %}

{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6">
        <div class="card">
            <div class="card-header">
                <h4>📤 Upload Image</h4>
            </div>
            <div class="card-body">
                <form method="POST" enctype="multipart/form-data">
                    <div class="mb-3">
                        <label for="file" class="form-label">Choose Image File</label>
                        <input type="file" class="form-control" id="file" name="file" accept="image/*" required>
                        <div class="form-text">Supported formats: JPG, PNG, GIF (Max: 16MB)</div>
                    </div>
                    
                    <div class="d-grid">
                        <button type="submit" class="btn btn-success">🔍 Analyze</button>
                    </div>
                </form>
                
                <hr>
                <div class="text-center">
                    <a href="/" class="btn btn-outline-secondary">← Back to Home</a>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}
"""
    
    # Result template
    result_template = """
{% extends "base.html" %}

{% block content %}
<div class="row">
    <div class="col-md-6">
        <div class="card">
            <div class="card-header">
                <h5>📷 Uploaded Image</h5>
            </div>
            <div class="card-body text-center">
                <img src="data:image/jpeg;base64,{{ image_data }}" class="img-fluid image-preview" alt="Uploaded image">
                <p class="text-muted mt-2">{{ filename }}</p>
            </div>
        </div>
    </div>
    
    <div class="col-md-6">
        <div class="card">
            <div class="card-header">
                <h5>🤖 AI Analysis Results</h5>
            </div>
            <div class="card-body">
                <div class="alert alert-{{ 'danger' if result.prediction == 'ASD' else 'success' }}">
                    <h6>Prediction: <strong>{{ result.prediction }}</strong></h6>
                    <p>{{ result.interpretation }}</p>
                </div>
                
                <h6>Confidence Scores:</h6>
                <div class="mb-2">
                    <label>ASD: {{ "%.1f"|format(result.probabilities.ASD * 100) }}%</label>
                    <div class="progress">
                        <div class="progress-bar bg-danger" style="width: {{ result.probabilities.ASD * 100 }}%"></div>
                    </div>
                </div>
                
                <div class="mb-3">
                    <label>TD: {{ "%.1f"|format(result.probabilities.TD * 100) }}%</label>
                    <div class="progress">
                        <div class="progress-bar bg-success" style="width: {{ result.probabilities.TD * 100 }}%"></div>
                    </div>
                </div>
                
                <div class="alert alert-info">
                    <small>{{ result.disclaimer }}</small>
                </div>
            </div>
        </div>
    </div>
</div>

<div class="text-center mt-4">
    <a href="/upload" class="btn btn-primary">📤 Upload Another</a>
    <a href="/" class="btn btn-outline-secondary">🏠 Home</a>
</div>
{% endblock %}
"""
    
    # Save templates
    with open(templates_dir / "base.html", 'w') as f:
        f.write(base_template)
    
    with open(templates_dir / "index.html", 'w') as f:
        f.write(index_template)
    
    with open(templates_dir / "upload.html", 'w') as f:
        f.write(upload_template)
    
    with open(templates_dir / "result.html", 'w') as f:
        f.write(result_template)
    
    logger.info("HTML templates created successfully")