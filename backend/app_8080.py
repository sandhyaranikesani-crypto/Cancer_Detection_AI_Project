"""
Cancer Detection AI Web Application with Login System
Main Flask application for histopathology image analysis with user authentication
Running on port 8080
"""

import os
import sys
from flask import Flask, request, render_template, jsonify, redirect, url_for, session
from werkzeug.utils import secure_filename
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
import json
import hashlib
import uuid
from datetime import datetime, timedelta
from functools import wraps

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.image_preprocessing import process_image

# Initialize Flask app
app = Flask(__name__, 
           template_folder='../frontend',  # Serve templates from frontend folder
           static_folder='../frontend')     # Serve static files from frontend folder

# Secret key for session management
app.secret_key = 'cancer-detection-ai-secret-key-2024'

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = '../uploads'  # Upload to uploads folder
app.config['MODELS_FOLDER'] = '../models'   # Models folder
app.config['SESSION_PERMANENT'] = True
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=24)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tiff', 'tif', 'bmp'}

# Global variables for model
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# User database (in production, use a real database)
users_db = {}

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

def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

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

# Authentication decorators
def login_required(f):
    """Decorator to require login for routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Authentication routes
@app.route('/login')
def login():
    """Login page"""
    if 'user_id' in session:
        return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/register')
def register():
    """Registration page"""
    if 'user_id' in session:
        return redirect(url_for('index'))
    return render_template('register.html')

@app.route('/api/login', methods=['POST'])
def api_login():
    """API login endpoint"""
    try:
        data = request.get_json()
        email = data.get('email', '').strip()
        password = data.get('password', '')
        
        if not email or not password:
            return jsonify({'success': False, 'error': 'Email and password required'})
        
        # Find user in database
        user = None
        for user_id, user_data in users_db.items():
            if user_data['email'].lower() == email.lower():
                user = user_data
                break
        
        if not user:
            return jsonify({'success': False, 'error': 'User not found'})
        
        # Verify password
        if user['password'] != hash_password(password):
            return jsonify({'success': False, 'error': 'Invalid password'})
        
        # Create session
        session['user_id'] = user['id']
        session['user_email'] = user['email']
        session['user_name'] = f"{user['firstName']} {user['lastName']}"
        
        # Generate token
        token = str(uuid.uuid4())
        
        return jsonify({
            'success': True,
            'token': token,
            'user': {
                'id': user['id'],
                'name': session['user_name'],
                'email': user['email'],
                'specialization': user['specialization'],
                'institution': user['institution']
            }
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': 'Login failed'})

@app.route('/api/register', methods=['POST'])
def api_register():
    """API registration endpoint"""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['firstName', 'lastName', 'email', 'specialization', 'institution', 'password']
        for field in required_fields:
            if not data.get(field, '').strip():
                return jsonify({'success': False, 'error': f'{field} is required'})
        
        # Check if user already exists
        email = data['email'].strip().lower()
        for user_data in users_db.values():
            if user_data['email'].lower() == email:
                return jsonify({'success': False, 'error': 'Email already registered'})
        
        # Create new user
        user_id = str(uuid.uuid4())
        hashed_password = hash_password(data['password'])
        
        new_user = {
            'id': user_id,
            'firstName': data['firstName'].strip(),
            'lastName': data['lastName'].strip(),
            'email': email,
            'phone': data.get('phone', '').strip(),
            'specialization': data['specialization'],
            'institution': data['institution'].strip(),
            'password': hashed_password,
            'created_at': datetime.now().isoformat(),
            'login_count': 0
        }
        
        users_db[user_id] = new_user
        
        return jsonify({'success': True, 'message': 'Account created successfully'})
    
    except Exception as e:
        return jsonify({'success': False, 'error': 'Registration failed'})

@app.route('/logout')
def logout():
    """Logout endpoint"""
    session.clear()
    return redirect(url_for('login'))

# Main application routes
@app.route('/')
@login_required
def index():
    """Main page - upload form (requires login)"""
    user_info = {
        'name': session.get('user_name', 'User'),
        'email': session.get('user_email', ''),
        'specialization': users_db.get(session['user_id'], {}).get('specialization', 'Unknown')
    }
    return render_template('index.html', user=user_info)

@app.route('/predict', methods=['POST'])
@login_required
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
        
        # Add user info to result
        if result.get('success'):
            result['user'] = {
                'name': session.get('user_name'),
                'email': session.get('user_email'),
                'timestamp': datetime.now().isoformat()
            }
        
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
        'device': str(device),
        'users_registered': len(users_db)
    })

@app.route('/model_info')
@login_required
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

@app.route('/profile')
@login_required
def profile():
    """User profile page"""
    user_id = session['user_id']
    user_data = users_db.get(user_id, {})
    
    return render_template('profile.html', user=user_data)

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
    print("Starting Cancer Detection AI Web Application with Login System...")
    print(f"Device: {device}")
    
    # Load model
    if load_model():
        print("Model loaded successfully!")
    else:
        print("Warning: Model loading failed. Using random predictions.")
    
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)
    
    print("Starting Flask server on port 8080...")
    print("Open http://127.0.0.1:8080 in your browser")
    print("Login required for access")
    
    app.run(host='127.0.0.1', port=8080, debug=True)
