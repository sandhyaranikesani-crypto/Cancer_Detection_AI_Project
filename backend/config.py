import os
from typing import Optional, Dict, Any


class Config:
    """
    Configuration class for the Cancer Detection AI application.
    """
    
    # Flask/FastAPI Configuration
    HOST = os.getenv('HOST', '127.0.0.1')
    PORT = int(os.getenv('PORT', 5000))
    DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'
    
    # Model Configuration
    MODEL_PATH = os.getenv('MODEL_PATH', None)  # Path to trained model weights
    DEVICE = os.getenv('DEVICE', None)  # 'cuda', 'cpu', or None for auto-detection
    
    # File Upload Configuration
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'uploads')
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tiff', 'tif', 'bmp'}
    
    # Data Configuration
    DATA_FOLDER = os.getenv('DATA_FOLDER', 'data')
    SAMPLE_IMAGES_FOLDER = os.path.join(DATA_FOLDER, 'samples')
    
    # Logging Configuration
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'logs/app.log')
    
    # API Configuration
    API_VERSION = 'v1'
    API_PREFIX = f'/api/{API_VERSION}'
    
    # CORS Configuration
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', '*').split(',')
    
    # Security Configuration
    SECRET_KEY = os.getenv('SECRET_KEY', 'your-secret-key-here')
    
    @classmethod
    def get_model_config(cls) -> Dict[str, Any]:
        """Get model configuration as dictionary."""
        return {
            'model_path': cls.MODEL_PATH,
            'device': cls.DEVICE,
            'class_names': ['Benign', 'Malignant'],
            'input_size': (224, 224),
            'num_classes': 2
        }
    
    @classmethod
    def get_preprocessing_config(cls) -> Dict[str, Any]:
        """Get preprocessing configuration as dictionary."""
        return {
            'target_size': (224, 224),
            'normalize_mean': (0.709, 0.580, 0.673),  # Histopathology-specific
            'normalize_std': (0.149, 0.164, 0.145),   # Histopathology-specific
            'use_imagenet_stats': False
        }
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate configuration settings."""
        try:
            # Create necessary directories
            os.makedirs(cls.UPLOAD_FOLDER, exist_ok=True)
            os.makedirs(cls.DATA_FOLDER, exist_ok=True)
            os.makedirs(cls.SAMPLE_IMAGES_FOLDER, exist_ok=True)
            os.makedirs(os.path.dirname(cls.LOG_FILE), exist_ok=True)
            
            return True
        except Exception as e:
            print(f"Configuration validation failed: {e}")
            return False


class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True
    LOG_LEVEL = 'DEBUG'


class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False
    LOG_LEVEL = 'WARNING'
    CORS_ORIGINS = []  # Configure specific origins for production


class TestingConfig(Config):
    """Testing configuration."""
    TESTING = True
    DEBUG = True
    MODEL_PATH = None  # Use dummy model for testing


# Configuration mapping
config_map = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}


def get_config(config_name: Optional[str] = None) -> Config:
    """
    Get configuration class based on environment.
    
    Args:
        config_name: Configuration name (development, production, testing)
        
    Returns:
        Configuration class
    """
    if config_name is None:
        config_name = os.getenv('FLASK_ENV', 'default')
    
    return config_map.get(config_name, DevelopmentConfig)


# Global configuration instance
config = get_config()