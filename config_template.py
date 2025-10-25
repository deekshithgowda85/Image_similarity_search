"""
Configuration template for Image Similarity Search
Copy this to config.py and add your API keys
"""

# API Keys Configuration
# Get your free API keys from:
# - Pexels: https://www.pexels.com/api/
# - Unsplash: https://unsplash.com/developers

PEXELS_API_KEY = "YOUR_PEXELS_API_KEY_HERE"
UNSPLASH_ACCESS_KEY = "YOUR_UNSPLASH_ACCESS_KEY_HERE"

# Flask Configuration
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = False

# Upload Configuration
UPLOAD_FOLDER = "./uploads"
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'webp'}

# Image Fetching Configuration
PEXELS_IMAGE_COUNT = 5
UNSPLASH_IMAGE_COUNT = 5
API_TIMEOUT = 10  # seconds

# Model Configuration
MODEL_NAME = "resnet50"
FEATURE_DIM = 2048
USE_GPU = False  # Set to True if CUDA is available

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Security Configuration
ENABLE_CORS = False
RATE_LIMIT = None  # Set to number for rate limiting (e.g., 100 per hour)

# Cache Configuration (Future enhancement)
ENABLE_CACHING = False
CACHE_TYPE = "simple"  # or "redis"
CACHE_REDIS_URL = "redis://localhost:6379/0"
CACHE_TTL = 3600  # seconds
