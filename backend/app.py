from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import os
import sys
import logging
from werkzeug.utils import secure_filename
import traceback

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config, get_config
from predict import get_prediction_service, predict_image

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH

# Enable CORS
CORS(app, origins=config.CORS_ORIGINS)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS

@app.route('/')
def home():
    # Serve the main frontend page
    frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'frontend')
    try:
        return send_from_directory(frontend_path, 'simple_index.html')
    except FileNotFoundError:
        return jsonify({
            'message': 'Cancer Detection AI API',
            'version': config.API_VERSION,
            'endpoints': {
                'predict': f'{config.API_PREFIX}/predict',
                'predict_batch': f'{config.API_PREFIX}/predict/batch',
                'model_info': f'{config.API_PREFIX}/model/info',
                'health': f'{config.API_PREFIX}/health'
            }
        })

@app.route('/login')
def login_page():
    # Serve login page
    frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'frontend')
    return send_from_directory(frontend_path, 'login_new.html')

@app.route('/<path:filename>')
def serve_frontend(filename):
    # Serve frontend files
    frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'frontend')
    return send_from_directory(frontend_path, filename)

@app.route(f'{config.API_PREFIX}/health')
def health_check():
    return jsonify({'status': 'healthy', 'service': 'cancer-detection-ai'})

@app.route(f'{config.API_PREFIX}/model/info')
def model_info():
    try:
        service = get_prediction_service(config.MODEL_PATH, config.DEVICE)
        info = service.model_loader.get_model_info()
        return jsonify({'success': True, 'data': info})
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route(f'{config.API_PREFIX}/predict', methods=['POST'])
def predict_single():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'File type not allowed'}), 400
        
        # Save file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(config.UPLOAD_FOLDER, filename)
        file.save(temp_path)
        
        # Make prediction
        result = predict_image(temp_path, config.MODEL_PATH, config.DEVICE)
        
        # Clean up
        os.remove(temp_path)
        
        return jsonify({'success': True, 'data': result})
        
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route(f'{config.API_PREFIX}/predict/batch', methods=['POST'])
def predict_batch():
    try:
        if 'files' not in request.files:
            return jsonify({'success': False, 'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        if not files:
            return jsonify({'success': False, 'error': 'No files selected'}), 400
        
        # Process files
        temp_paths = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                temp_path = os.path.join(config.UPLOAD_FOLDER, filename)
                file.save(temp_path)
                temp_paths.append(temp_path)
        
        if not temp_paths:
            return jsonify({'success': False, 'error': 'No valid files provided'}), 400
        
        # Make batch prediction
        service = get_prediction_service(config.MODEL_PATH, config.DEVICE)
        result = service.predict_batch(temp_paths)
        
        # Clean up
        for path in temp_paths:
            os.remove(path)
        
        return jsonify({'success': True, 'data': result})
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'success': False, 'error': 'File too large'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'success': False, 'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    logger.error(f"Internal server error: {e}")
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Validate configuration
    if not config.validate_config():
        logger.error("Configuration validation failed")
        sys.exit(1)
    
    logger.info(f"Starting Cancer Detection AI API on {config.HOST}:{config.PORT}")
    logger.info(f"Debug mode: {config.DEBUG}")
    logger.info(f"Device: {config.DEVICE or 'auto'}")
    
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)