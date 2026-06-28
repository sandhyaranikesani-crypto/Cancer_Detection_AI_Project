import torch
import numpy as np
from PIL import Image
import io
import base64
from typing import Union, Dict, Any, List, Optional
import logging
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from histopathology_preprocessing import HistopathologyPreprocessor, create_histopathology_preprocessor
from model_loader import ModelLoader, get_model_loader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PredictionService:
    """
    Service class for handling cancer detection predictions.
    """
    
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize the prediction service.
        
        Args:
            model_path: Path to trained model weights
            device: Device to run inference on
        """
        self.model_loader = None
        self.preprocessor = None
        self.model_path = model_path
        self.device = device
        
        # Initialize components
        self._initialize_model()
        self._initialize_preprocessor()
        
        logger.info("PredictionService initialized successfully")
    
    def _initialize_model(self):
        """Initialize the model loader."""
        try:
            self.model_loader = get_model_loader(self.model_path, self.device)
            logger.info("Model loader initialized")
        except Exception as e:
            logger.error(f"Failed to initialize model loader: {e}")
            raise
    
    def _initialize_preprocessor(self):
        """Initialize the image preprocessor."""
        try:
            # Use histopathology-specific preprocessing
            self.preprocessor = create_histopathology_preprocessor(custom_stats=True)
            logger.info("Image preprocessor initialized")
        except Exception as e:
            logger.error(f"Failed to initialize preprocessor: {e}")
            raise
    
    def predict_from_image_path(self, image_path: str) -> Dict[str, Any]:
        """
        Make prediction from an image file path.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Prediction results dictionary
        """
        try:
            # Validate file exists
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Preprocess image
            image_tensor = self.preprocessor.preprocess_image(image_path)
            
            # Make prediction
            prediction = self.model_loader.predict(image_tensor)
            
            # Add metadata
            result = {
                'prediction': prediction,
                'metadata': {
                    'image_path': image_path,
                    'image_shape': image_tensor.shape,
                    'preprocessing_config': self.preprocessor.get_transform_info(),
                    'model_info': self.model_loader.get_model_info()
                }
            }
            
            logger.info(f"Prediction completed for: {image_path}")
            return result
            
        except Exception as e:
            logger.error(f"Error predicting from image path: {e}")
            raise
    
    def predict_from_PIL_image(self, image: Image.Image) -> Dict[str, Any]:
        """
        Make prediction from a PIL Image.
        
        Args:
            image: PIL Image object
            
        Returns:
            Prediction results dictionary
        """
        try:
            # Preprocess image
            image_tensor = self.preprocessor.preprocess_image(image)
            
            # Make prediction
            prediction = self.model_loader.predict(image_tensor)
            
            # Add metadata
            result = {
                'prediction': prediction,
                'metadata': {
                    'image_size': image.size,
                    'image_mode': image.mode,
                    'tensor_shape': image_tensor.shape,
                    'preprocessing_config': self.preprocessor.get_transform_info()
                }
            }
            
            logger.info("Prediction completed for PIL image")
            return result
            
        except Exception as e:
            logger.error(f"Error predicting from PIL image: {e}")
            raise
    
    def predict_from_numpy_array(self, image_array: np.ndarray) -> Dict[str, Any]:
        """
        Make prediction from a numpy array.
        
        Args:
            image_array: Numpy array representing the image
            
        Returns:
            Prediction results dictionary
        """
        try:
            # Preprocess image
            image_tensor = self.preprocessor.preprocess_image(image_array)
            
            # Make prediction
            prediction = self.model_loader.predict(image_tensor)
            
            # Add metadata
            result = {
                'prediction': prediction,
                'metadata': {
                    'array_shape': image_array.shape,
                    'array_dtype': str(image_array.dtype),
                    'tensor_shape': image_tensor.shape,
                    'preprocessing_config': self.preprocessor.get_transform_info()
                }
            }
            
            logger.info("Prediction completed for numpy array")
            return result
            
        except Exception as e:
            logger.error(f"Error predicting from numpy array: {e}")
            raise
    
    def predict_from_base64(self, base64_string: str) -> Dict[str, Any]:
        """
        Make prediction from a base64 encoded image string.
        
        Args:
            base64_string: Base64 encoded image string
            
        Returns:
            Prediction results dictionary
        """
        try:
            # Decode base64 string
            image_data = base64.b64decode(base64_string)
            image = Image.open(io.BytesIO(image_data)).convert('RGB')
            
            # Use PIL prediction method
            return self.predict_from_PIL_image(image)
            
        except Exception as e:
            logger.error(f"Error predicting from base64 string: {e}")
            raise
    
    def predict_batch(self, images: List[Union[str, np.ndarray, Image.Image]]) -> Dict[str, Any]:
        """
        Make predictions on a batch of images.
        
        Args:
            images: List of images (file paths, numpy arrays, or PIL Images)
            
        Returns:
            Batch prediction results
        """
        try:
            # Preprocess batch
            batch_tensor = self.preprocessor.preprocess_batch(images)
            
            # Make batch prediction
            predictions = self.model_loader.predict(batch_tensor)
            
            # Format results
            results = {
                'batch_predictions': predictions,
                'metadata': {
                    'batch_size': len(images),
                    'tensor_shape': batch_tensor.shape,
                    'preprocessing_config': self.preprocessor.get_transform_info(),
                    'model_info': self.model_loader.get_model_info()
                }
            }
            
            logger.info(f"Batch prediction completed for {len(images)} images")
            return results
            
        except Exception as e:
            logger.error(f"Error in batch prediction: {e}")
            raise
    
    def predict_from_tensor(self, tensor: torch.Tensor) -> Dict[str, Any]:
        """
        Make prediction from a preprocessed tensor.
        
        Args:
            tensor: Preprocessed image tensor
            
        Returns:
            Prediction results dictionary
        """
        try:
            # Make prediction
            prediction = self.model_loader.predict(tensor)
            
            # Add metadata
            result = {
                'prediction': prediction,
                'metadata': {
                    'tensor_shape': tensor.shape,
                    'tensor_dtype': str(tensor.dtype),
                    'model_info': self.model_loader.get_model_info()
                }
            }
            
            logger.info("Prediction completed for tensor input")
            return result
            
        except Exception as e:
            logger.error(f"Error predicting from tensor: {e}")
            raise


# Global prediction service instance
_prediction_service = None


def get_prediction_service(model_path: Optional[str] = None, device: Optional[str] = None) -> PredictionService:
    """
    Get or create a global prediction service instance.
    
    Args:
        model_path: Path to trained model weights
        device: Device to run inference on
        
    Returns:
        PredictionService instance
    """
    global _prediction_service
    
    if _prediction_service is None:
        _prediction_service = PredictionService(model_path, device)
    
    return _prediction_service


def predict_image(image_input: Union[str, np.ndarray, Image.Image], 
                 model_path: Optional[str] = None, 
                 device: Optional[str] = None) -> Dict[str, Any]:
    """
    Convenience function for making predictions on a single image.
    
    Args:
        image_input: Image input (file path, numpy array, or PIL Image)
        model_path: Path to trained model weights
        device: Device to run inference on
        
    Returns:
        Prediction results
    """
    service = get_prediction_service(model_path, device)
    
    if isinstance(image_input, str):
        return service.predict_from_image_path(image_input)
    elif isinstance(image_input, np.ndarray):
        return service.predict_from_numpy_array(image_input)
    elif isinstance(image_input, Image.Image):
        return service.predict_from_PIL_image(image_input)
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")


if __name__ == "__main__":
    # Test the prediction service
    logger.info("Testing PredictionService...")
    
    try:
        # Initialize service
        service = PredictionService()
        
        # Test with dummy numpy array
        dummy_image = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        result = service.predict_from_numpy_array(dummy_image)
        
        logger.info(f"Test prediction result: {result}")
        logger.info("PredictionService test completed successfully!")
        
    except Exception as e:
        logger.error(f"PredictionService test failed: {e}")