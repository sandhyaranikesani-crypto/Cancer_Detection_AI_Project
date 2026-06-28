import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import Union, Tuple, Optional


class HistopathologyPreprocessor:
    """
    A comprehensive image preprocessing pipeline for histopathology images using PyTorch.
    
    Features:
    - Resize images to 224x224
    - Convert to tensor
    - Normalize using ImageNet or custom statistics
    - Support for various input formats (PIL, numpy, file paths)
    """
    
    def __init__(self, 
                 target_size: Tuple[int, int] = (224, 224),
                 normalize_mean: Optional[Tuple[float, float, float]] = None,
                 normalize_std: Optional[Tuple[float, float, float]] = None,
                 use_imagenet_stats: bool = True):
        """
        Initialize the preprocessor.
        
        Args:
            target_size: Target size for resizing (height, width)
            normalize_mean: Custom mean values for normalization
            normalize_std: Custom std values for normalization
            use_imagenet_stats: Whether to use ImageNet statistics for normalization
        """
        self.target_size = target_size
        
        # Set normalization parameters
        if use_imagenet_stats and normalize_mean is None:
            self.normalize_mean = (0.485, 0.456, 0.406)
            self.normalize_std = (0.229, 0.224, 0.225)
        else:
            self.normalize_mean = normalize_mean
            self.normalize_std = normalize_std
            
        # Create the transform pipeline
        self.transform_list = []
        
        # Resize transform
        self.transform_list.append(transforms.Resize(self.target_size))
        
        # Convert to tensor
        self.transform_list.append(transforms.ToTensor())
        
        # Normalize if parameters are provided
        if self.normalize_mean is not None and self.normalize_std is not None:
            self.transform_list.append(
                transforms.Normalize(mean=self.normalize_mean, std=self.normalize_std)
            )
        
        # Compose all transforms
        self.transform = transforms.Compose(self.transform_list)
    
    def preprocess_image(self, 
                        image: Union[str, np.ndarray, Image.Image, torch.Tensor]) -> torch.Tensor:
        """
        Preprocess a single histopathology image.
        
        Args:
            image: Input image (file path, numpy array, PIL Image, or tensor)
            
        Returns:
            Preprocessed tensor of shape (C, H, W)
        """
        # Handle different input types
        if isinstance(image, str):
            # Load from file path
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            # Convert numpy array to PIL Image
            if image.dtype == np.uint8:
                image = Image.fromarray(image).convert('RGB')
            else:
                # Normalize float arrays to [0, 255] range
                image = (image * 255).astype(np.uint8)
                image = Image.fromarray(image).convert('RGB')
        elif isinstance(image, torch.Tensor):
            # Convert tensor to PIL Image
            if image.dim() == 4:
                image = image.squeeze(0)  # Remove batch dimension
            
            # Denormalize if needed and convert to numpy
            image_np = image.detach().cpu().numpy()
            if image_np.shape[0] == 3:  # CHW format
                image_np = np.transpose(image_np, (1, 2, 0))  # Convert to HWC
            
            # Scale to [0, 255] if needed
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
            else:
                image_np = image_np.astype(np.uint8)
                
            image = Image.fromarray(image_np).convert('RGB')
        
        # Apply transforms
        preprocessed = self.transform(image)
        
        return preprocessed
    
    def preprocess_batch(self, 
                        images: list) -> torch.Tensor:
        """
        Preprocess a batch of images.
        
        Args:
            images: List of images (file paths, numpy arrays, PIL Images, or tensors)
            
        Returns:
            Batch of preprocessed tensors of shape (B, C, H, W)
        """
        batch_tensors = []
        
        for image in images:
            tensor = self.preprocess_image(image)
            batch_tensors.append(tensor)
        
        # Stack into batch
        batch = torch.stack(batch_tensors, dim=0)
        
        return batch
    
    def get_transform_info(self) -> dict:
        """
        Get information about the current transform configuration.
        
        Returns:
            Dictionary containing transform configuration
        """
        return {
            'target_size': self.target_size,
            'normalize_mean': self.normalize_mean,
            'normalize_std': self.normalize_std,
            'num_transforms': len(self.transform_list)
        }


def create_histopathology_preprocessor(custom_stats: bool = False) -> HistopathologyPreprocessor:
    """
    Factory function to create a preprocessor with common configurations.
    
    Args:
        custom_stats: Whether to use custom histopathology statistics
        
    Returns:
        Configured HistopathologyPreprocessor instance
    """
    if custom_stats:
        # Common statistics for histopathology images (example values)
        # These should be calculated from your specific dataset
        mean = (0.709, 0.580, 0.673)  # RGB mean for histopathology
        std = (0.149, 0.164, 0.145)   # RGB std for histopathology
        
        return HistopathologyPreprocessor(
            normalize_mean=mean,
            normalize_std=std,
            use_imagenet_stats=False
        )
    else:
        # Use ImageNet statistics (good for transfer learning)
        return HistopathologyPreprocessor(use_imagenet_stats=True)


# Example usage and testing functions
def test_preprocessing():
    """
    Test the preprocessing pipeline with sample data.
    """
    print("Testing Histopathology Image Preprocessing...")
    
    # Create preprocessor
    preprocessor = create_histopathology_preprocessor()
    
    # Print transform info
    info = preprocessor.get_transform_info()
    print(f"Transform configuration: {info}")
    
    # Test with a dummy image (create a random RGB image)
    dummy_image = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    
    # Preprocess the image
    try:
        processed_tensor = preprocessor.preprocess_image(dummy_image)
        print(f"[SUCCESS] Successfully preprocessed image")
        print(f"  Input shape: {dummy_image.shape}")
        print(f"  Output shape: {processed_tensor.shape}")
        print(f"  Output dtype: {processed_tensor.dtype}")
        print(f"  Output range: [{processed_tensor.min():.3f}, {processed_tensor.max():.3f}]")
        
        # Test batch processing
        batch_images = [dummy_image, dummy_image, dummy_image]
        batch_tensor = preprocessor.preprocess_batch(batch_images)
        print(f"[SUCCESS] Successfully preprocessed batch")
        print(f"  Batch shape: {batch_tensor.shape}")
        
    except Exception as e:
        print(f"[ERROR] Error during preprocessing: {e}")


if __name__ == "__main__":
    test_preprocessing()
