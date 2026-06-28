"""
Cancer Detection AI Web Application
Main Flask application for histopathology image analysis
Simple version using existing project structure
"""

import os
import sys
from flask import Flask, request, render_template, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
import json

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.image_preprocessing import process_image

# Initialize Flask app
app = Flask(__name__, 
           template_folder='../frontend',  # Serve templates from frontend folder
           static_folder='../frontend')     # Serve static files from frontend folder

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = '../uploads'  # Upload to uploads folder
app.config['MODELS_FOLDER'] = '../models'   # Models folder

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tiff', 'tif', 'bmp'}

# Global variables for model
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class CancerDetectionModel(nn.Module):
    """
    Cancer Detection Model based on ResNet50
    Binary classification: Benign vs Malignant
    """
    def __init__(self):
        super(CancerDetectionModel, self).__init__()
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(pretrained=True)
        
        # Modify final layer for binary classification
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2)  # 2 classes: Benign, Malignant
        )
    
    def forward(self, x):
        return self.backbone(x)

def allowed_file(filename):
    """Check if file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """Load the cancer detection model"""
    global model
    try:
        # Initialize model
        model = CancerDetectionModel()
        model.to(device)
        model.eval()
        
        # Try to load saved weights if available
        model_path = os.path.join(app.config['MODELS_FOLDER'], 'cancer_model.pth')
        if os.path.exists(model_path):
            print(f"Loading model from: {model_path}")
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint)
            print("Model loaded successfully!")
        else:
            print("No saved model found. Using pretrained ResNet50 as base.")
            print("Note: This will provide random predictions. Train the model for accurate results.")
        
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def predict_cancer(image_path):
    """
    Predict cancer from histopathology image
    
    Args:
        image_path: Path to the uploaded image
        
    Returns:
        Dictionary with prediction results
    """
    try:
        # Preprocess image using existing utility
        image_tensor = process_image(image_path)
        image_tensor = image_tensor.to(device)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            # Convert to readable format
            class_names = ['Benign', 'Malignant']
            predicted_class = class_names[predicted.item()]
            confidence_score = confidence.item()
            
            # Get probabilities for both classes
            benign_prob = probabilities[0][0].item()
            malignant_prob = probabilities[0][1].item()
            
            return {
                'success': True,
                'predicted_class': predicted_class,
                'confidence': round(confidence_score * 100, 2),
                'probabilities': {
                    'benign': round(benign_prob * 100, 2),
                    'malignant': round(malignant_prob * 100, 2)
                }
            }
    
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

# Routes
@app.route('/')
def index():
    """Main page - upload form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        # Check file type
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Invalid file type. Allowed: png, jpg, jpeg, tiff, tif, bmp'})
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Create uploads directory if it doesn't exist
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)
        
        # Make prediction
        result = predict_cancer(filepath)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device)
    })

@app.route('/model_info')
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'})
    
    total_params = sum(p.numel() for p in model.parameters())
    return jsonify({
        'model_type': 'CancerDetectionModel (ResNet50-based)',
        'total_parameters': total_params,
        'device': str(device),
        'classes': ['Benign', 'Malignant']
    })

# Error handlers
@app.errorhandler(413)
def too_large(e):
    return jsonify({'success': False, 'error': 'File too large. Maximum size: 16MB'}), 413

@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

# Initialize model on startup
if __name__ == '__main__':
    print("Starting Cancer Detection AI Web Application...")
    print(f"Device: {device}")
    
    # Load model
    if load_model():
        print("Model loaded successfully!")
    else:
        print("Warning: Model loading failed. Using random predictions.")
    
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)
    
    print("Starting Flask server...")
    print("Open http://127.0.0.1:5000 in your browser")
    
    app.run(host='127.0.0.1', port=5000, debug=True)
