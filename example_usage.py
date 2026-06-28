"""
Example usage of the HistopathologyPreprocessor for cancer detection AI project.
"""

import torch
import numpy as np
from PIL import Image
from histopathology_preprocessing import HistopathologyPreprocessor, create_histopathology_preprocessor


def main():
    """Demonstrate different ways to use the preprocessor."""
    
    print("=== Histopathology Image Preprocessing Examples ===\n")
    
    # Example 1: Basic usage with ImageNet statistics
    print("1. Basic preprocessor with ImageNet statistics:")
    preprocessor = create_histopathology_preprocessor(custom_stats=False)
    info = preprocessor.get_transform_info()
    print(f"   Configuration: {info}")
    print()
    
    # Example 2: Custom histopathology statistics
    print("2. Preprocessor with custom histopathology statistics:")
    custom_preprocessor = create_histopathology_preprocessor(custom_stats=True)
    custom_info = custom_preprocessor.get_transform_info()
    print(f"   Configuration: {custom_info}")
    print()
    
    # Example 3: Process single image from different input types
    print("3. Processing single image from different input types:")
    
    # Create a sample image (simulating a histopathology image)
    sample_image = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    
    # Process numpy array
    tensor_from_numpy = preprocessor.preprocess_image(sample_image)
    print(f"   From numpy array {sample_image.shape} -> tensor {tensor_from_numpy.shape}")
    
    # Process PIL Image
    pil_image = Image.fromarray(sample_image).convert('RGB')
    tensor_from_pil = preprocessor.preprocess_image(pil_image)
    print(f"   From PIL Image {pil_image.size} -> tensor {tensor_from_pil.shape}")
    
    # Process tensor (round-trip test)
    tensor_from_tensor = preprocessor.preprocess_image(tensor_from_numpy)
    print(f"   From tensor {tensor_from_numpy.shape} -> tensor {tensor_from_tensor.shape}")
    print()
    
    # Example 4: Batch processing
    print("4. Batch processing multiple images:")
    batch_images = [sample_image, sample_image, sample_image, sample_image]
    batch_tensor = preprocessor.preprocess_batch(batch_images)
    print(f"   Batch of {len(batch_images)} images -> tensor {batch_tensor.shape}")
    print()
    
    # Example 5: Custom configuration
    print("5. Custom preprocessor configuration:")
    custom_config = HistopathologyPreprocessor(
        target_size=(256, 256),  # Different size
        normalize_mean=(0.5, 0.5, 0.5),  # Custom normalization
        normalize_std=(0.5, 0.5, 0.5),
        use_imagenet_stats=False
    )
    custom_tensor = custom_config.preprocess_image(sample_image)
    custom_info = custom_config.get_transform_info()
    print(f"   Custom config: {custom_info}")
    print(f"   Output shape: {custom_tensor.shape}")
    print()
    
    # Example 6: Save preprocessed tensor for model input
    print("6. Saving preprocessed tensor:")
    output_path = "preprocessed_sample.pt"
    torch.save(tensor_from_numpy, output_path)
    print(f"   Saved tensor to {output_path}")
    
    # Verify loading
    loaded_tensor = torch.load(output_path)
    print(f"   Loaded tensor shape: {loaded_tensor.shape}")
    print(f"   Tensors match: {torch.allclose(tensor_from_numpy, loaded_tensor)}")
    print()
    
    print("=== All examples completed successfully! ===")


def simulate_real_usage():
    """Simulate real usage with a cancer detection workflow."""
    
    print("\n=== Simulated Real Usage for Cancer Detection ===\n")
    
    # Initialize preprocessor for cancer detection model
    preprocessor = HistopathologyPreprocessor(
        target_size=(224, 224),
        normalize_mean=(0.709, 0.580, 0.673),  # Histopathology-specific stats
        normalize_std=(0.149, 0.164, 0.145),
        use_imagenet_stats=False
    )
    
    # Simulate processing multiple histopathology slides
    print("Processing histopathology slides for cancer detection...")
    
    # Create sample data (in real usage, these would be actual slide images)
    slide_images = []
    for i in range(5):
        # Simulate different slide patches
        slide_patch = np.random.randint(0, 256, (1024, 1024, 3), dtype=np.uint8)
        slide_images.append(slide_patch)
    
    # Preprocess all slides
    batch_tensor = preprocessor.preprocess_batch(slide_images)
    
    print(f"[SUCCESS] Processed {len(slide_images)} slide patches")
    print(f"[SUCCESS] Output tensor shape: {batch_tensor.shape}")
    print(f"[SUCCESS] Ready for input to cancer detection model")
    
    # Simulate model inference (placeholder)
    print("\nSimulating model inference...")
    with torch.no_grad():
        # This would be your actual cancer detection model
        # model_output = cancer_model(batch_tensor)
        
        # For demonstration, create dummy output
        dummy_output = torch.randn(batch_tensor.shape[0], 2)  # 2 classes: benign/malignant
        probabilities = torch.softmax(dummy_output, dim=1)
        
        print(f"[SUCCESS] Model predictions shape: {probabilities.shape}")
        print(f"[SUCCESS] Sample predictions (benign/malignant probabilities):")
        for i, prob in enumerate(probabilities):
            print(f"   Slide {i+1}: {prob[0]:.3f} / {prob[1]:.3f}")


if __name__ == "__main__":
    main()
    simulate_real_usage()
