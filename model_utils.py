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
import json
import urllib

logger = logging.getLogger(__name__)

# ImageNet class labels
IMAGENET_LABELS = None

def load_imagenet_labels():
    """Load ImageNet class labels from official source"""
    global IMAGENET_LABELS
    if IMAGENET_LABELS is None:
        try:
            url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
            with urllib.request.urlopen(url) as f:
                IMAGENET_LABELS = json.loads(f.read().decode())
            logger.info("✅ ImageNet labels loaded successfully")
        except Exception as e:
            logger.warning(f"⚠️ Failed to load ImageNet labels from URL: {e}")
            # Fallback to basic labels
            IMAGENET_LABELS = [f"class_{i}" for i in range(1000)]
    return IMAGENET_LABELS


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


def initialize_classifier_model():
    """
    Initialize ResNet50 model WITH classification layer for image recognition
    This is used to identify what's in the image and generate search queries
    
    Returns:
        tuple: (classifier_model, transform) - Full model with 1000-class output
    """
    try:
        logger.info("📥 Loading ResNet50 classifier model...")
        
        # Load full ResNet50 with classification layer
        classifier = models.resnet50(pretrained=True)
        classifier.eval()
        
        # Same transforms as feature extractor
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Load ImageNet labels
        load_imagenet_labels()
        
        logger.info("✅ Classifier model initialized successfully!")
        
        return classifier, transform
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize classifier: {str(e)}")
        raise


def predict_image_content(image_source: str, classifier, transform, is_url: bool = False, top_k: int = 5) -> list:
    """
    Predict what's in an image using ImageNet classification
    Returns top-k predicted classes that can be used as search queries
    
    Args:
        image_source: File path or URL to image
        classifier: ResNet50 classifier model
        transform: Image preprocessing transforms
        is_url: Whether image_source is a URL
        top_k: Number of top predictions to return
        
    Returns:
        list: List of (class_name, confidence) tuples
    """
    try:
        # Load image
        if is_url:
            response = requests.get(image_source, timeout=10, stream=True)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
        else:
            image = Image.open(image_source)
        
        # Convert to RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Preprocess
        image_tensor = transform(image).unsqueeze(0)
        
        # Get predictions
        with torch.no_grad():
            outputs = classifier(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probabilities, top_k)
        
        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            class_name = IMAGENET_LABELS[idx.item()]
            confidence = prob.item()
            predictions.append((class_name, confidence))
            
        return predictions
        
    except Exception as e:
        logger.error(f"❌ Image classification failed: {str(e)}")
        return []


def generate_search_query_from_image(image_path: str, classifier, transform) -> str:
    """
    Generate search query keywords from image content using AI classification
    
    Args:
        image_path: Path to uploaded image
        classifier: ResNet50 classifier model
        transform: Image preprocessing transforms
        
    Returns:
        str: Search query string based on image content
    """
    try:
        # Get top predictions
        predictions = predict_image_content(image_path, classifier, transform, is_url=False, top_k=3)
        
        if not predictions:
            logger.warning("⚠️ No predictions from classifier, using fallback")
            return "nature landscape"
        
        # Log predictions
        logger.info("🤖 AI identified in image:")
        for class_name, confidence in predictions:
            logger.info(f"   • {class_name}: {confidence*100:.1f}%")
        
        # Use top prediction as primary search term
        primary_term = predictions[0][0]
        
        # Clean up the term (remove underscores, etc.)
        search_query = primary_term.replace('_', ' ').strip()
        
        logger.info(f"🔍 Generated search query: '{search_query}'")
        
        return search_query
        
    except Exception as e:
        logger.error(f"❌ Failed to generate search query: {str(e)}")
        return "nature landscape"  # Fallback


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
