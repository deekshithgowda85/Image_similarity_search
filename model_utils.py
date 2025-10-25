"""
Model utilities for feature extraction using ResNet50
Handles image preprocessing, feature extraction, and similarity calculation
"""

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import requests
from io import BytesIO
import logging

logger = logging.getLogger(__name__)


def initialize_model():
    """
    Initialize ResNet50 model with pretrained ImageNet weights
    Remove the final classification layer to get feature embeddings
    
    Returns:
        tuple: (model, transform) - Model in eval mode and image transforms
    """
    try:
        logger.info("📥 Loading ResNet50 pretrained model...")
        
        # Load ResNet50 with pretrained weights
        model = models.resnet50(pretrained=True)
        
        # Remove the final fully connected layer (classification layer)
        # This gives us 2048-dimensional feature embeddings instead of 1000 class predictions
        model = torch.nn.Sequential(*list(model.children())[:-1])
        
        # Set model to evaluation mode
        model.eval()
        
        # Define image transformations (ImageNet preprocessing)
        transform = transforms.Compose([
            transforms.Resize(256),                      # Resize shortest side to 256
            transforms.CenterCrop(224),                  # Center crop to 224x224
            transforms.ToTensor(),                       # Convert to tensor [0, 1]
            transforms.Normalize(                        # ImageNet normalization
                mean=[0.485, 0.456, 0.406],             # ImageNet mean
                std=[0.229, 0.224, 0.225]               # ImageNet std
            )
        ])
        
        logger.info("✅ Model initialized successfully!")
        logger.info("   • Architecture: ResNet50")
        logger.info("   • Feature dim: 2048")
        logger.info("   • Pretrained: ImageNet")
        
        return model, transform
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize model: {str(e)}")
        raise


def extract_features(image_source: str, model, transform, is_url: bool = False) -> np.ndarray:
    """
    Extract 2048-dimensional feature vector from an image
    
    Args:
        image_source: Either a file path or URL
        model: Pretrained ResNet50 model
        transform: Image preprocessing transforms
        is_url: Whether image_source is a URL (default: False)
        
    Returns:
        numpy.ndarray: 2048-dimensional feature vector, or None if failed
    """
    try:
        # Load image
        if is_url:
            # Load image from URL
            response = requests.get(image_source, timeout=10, stream=True)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
        else:
            # Load image from file path
            image = Image.open(image_source)
        
        # Convert to RGB if needed (handles RGBA, grayscale, etc.)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply transformations
        image_tensor = transform(image).unsqueeze(0)  # Add batch dimension [1, 3, 224, 224]
        
        # Extract features (no gradient computation needed)
        with torch.no_grad():
            features = model(image_tensor)
        
        # Flatten to 1D array and convert to numpy
        features = features.squeeze().numpy()  # Shape: (2048,)
        
        # Normalize features for better similarity comparison
        features = features / np.linalg.norm(features)
        
        return features
        
    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Failed to download image from URL: {str(e)}")
        return None
    except Exception as e:
        logger.error(f"❌ Feature extraction failed: {str(e)}")
        return None


def calculate_similarity(features1: np.ndarray, features2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two feature vectors
    
    Cosine similarity formula:
        similarity = (A · B) / (||A|| × ||B||)
    
    Args:
        features1: First feature vector (2048-dim)
        features2: Second feature vector (2048-dim)
        
    Returns:
        float: Similarity score between 0 and 1 (higher = more similar)
    """
    try:
        # Reshape for sklearn (expects 2D arrays)
        features1 = features1.reshape(1, -1)
        features2 = features2.reshape(1, -1)
        
        # Calculate cosine similarity
        similarity = cosine_similarity(features1, features2)[0][0]
        
        # Ensure value is between 0 and 1
        similarity = max(0.0, min(1.0, similarity))
        
        return similarity
        
    except Exception as e:
        logger.error(f"❌ Similarity calculation failed: {str(e)}")
        return 0.0


def batch_extract_features(image_sources: list, model, transform, is_url: bool = False) -> list:
    """
    Extract features from multiple images efficiently
    
    Args:
        image_sources: List of file paths or URLs
        model: Pretrained ResNet50 model
        transform: Image preprocessing transforms
        is_url: Whether image_sources are URLs
        
    Returns:
        list: List of feature vectors (some may be None if extraction failed)
    """
    features_list = []
    
    for source in image_sources:
        features = extract_features(source, model, transform, is_url)
        features_list.append(features)
    
    return features_list


# TODO: Future enhancement - Add support for other models
# - VGG16/VGG19 for different feature representations
# - EfficientNet for better accuracy/speed tradeoff
# - CLIP for text-image similarity
# - Custom fine-tuned models for specific domains

# TODO: Future enhancement - GPU support
# - Add CUDA device detection and automatic GPU usage
# - Batch processing for better GPU utilization
# - Mixed precision inference for faster processing

# TODO: Future enhancement - Feature caching
# - Cache extracted features with Redis
# - Use image hash as cache key
# - Significantly speed up repeated searches
