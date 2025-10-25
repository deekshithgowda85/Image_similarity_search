"""
Image fetcher module for Pexels and Unsplash APIs
Handles dynamic image retrieval from free stock photo services
"""

import os
import requests
import logging
from typing import List, Dict, Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

logger = logging.getLogger(__name__)

# API Configuration
# Load API keys from environment variables
# Get free API keys from:
# - Pexels: https://www.pexels.com/api/
# - Unsplash: https://unsplash.com/developers
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY", "YOUR_PEXELS_API_KEY_HERE")
UNSPLASH_ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY", "YOUR_UNSPLASH_ACCESS_KEY_HERE")

# API endpoints
PEXELS_API_URL = "https://api.pexels.com/v1/search"
UNSPLASH_API_URL = "https://api.unsplash.com/search/photos"


def fetch_images_pexels(query: str, count: int = 5, api_key: str = PEXELS_API_KEY) -> List[Dict]:
    """
    Fetch images from Pexels API
    
    Args:
        query: Search query string
        count: Number of images to fetch (default: 5)
        api_key: Pexels API key
        
    Returns:
        List of image dictionaries with url, thumbnail, source, and id
    """
    images = []
    
    try:
        # Check if API key is configured
        if api_key == "YOUR_PEXELS_API_KEY_HERE":
            logger.warning("⚠️ Pexels API key not configured. Skipping Pexels search.")
            return []
        
        logger.info(f"🔍 Searching Pexels for: '{query}'")
        
        # Prepare request
        headers = {
            'Authorization': api_key
        }
        
        params = {
            'query': query,
            'per_page': count,
            'page': 1
        }
        
        # Make API request
        response = requests.get(
            PEXELS_API_URL,
            headers=headers,
            params=params,
            timeout=10
        )
        
        response.raise_for_status()
        data = response.json()
        
        # Extract image information
        if 'photos' in data:
            for photo in data['photos'][:count]:
                images.append({
                    'url': photo['src']['original'],
                    'thumbnail': photo['src']['medium'],
                    'source': 'pexels',
                    'id': str(photo['id'])
                })
            
            logger.info(f"✅ Fetched {len(images)} images from Pexels")
        else:
            logger.warning("⚠️ No photos found in Pexels response")
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 429:
            logger.error("❌ Pexels API rate limit exceeded")
        elif e.response.status_code == 401:
            logger.error("❌ Invalid Pexels API key")
        else:
            logger.error(f"❌ Pexels HTTP error: {str(e)}")
    except requests.exceptions.Timeout:
        logger.error("❌ Pexels API request timed out")
    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Pexels request error: {str(e)}")
    except Exception as e:
        logger.error(f"❌ Unexpected error fetching from Pexels: {str(e)}")
    
    return images


def fetch_images_unsplash(query: str, count: int = 5, api_key: str = UNSPLASH_ACCESS_KEY) -> List[Dict]:
    """
    Fetch images from Unsplash API
    
    Args:
        query: Search query string
        count: Number of images to fetch (default: 5)
        api_key: Unsplash access key
        
    Returns:
        List of image dictionaries with url, thumbnail, source, and id
    """
    images = []
    
    try:
        # Check if API key is configured
        if api_key == "YOUR_UNSPLASH_ACCESS_KEY_HERE":
            logger.warning("⚠️ Unsplash API key not configured. Skipping Unsplash search.")
            return []
        
        logger.info(f"🔍 Searching Unsplash for: '{query}'")
        
        # Prepare request
        headers = {
            'Authorization': f'Client-ID {api_key}'
        }
        
        params = {
            'query': query,
            'per_page': count,
            'page': 1
        }
        
        # Make API request
        response = requests.get(
            UNSPLASH_API_URL,
            headers=headers,
            params=params,
            timeout=10
        )
        
        response.raise_for_status()
        data = response.json()
        
        # Extract image information
        if 'results' in data:
            for photo in data['results'][:count]:
                images.append({
                    'url': photo['urls']['regular'],
                    'thumbnail': photo['urls']['small'],
                    'source': 'unsplash',
                    'id': photo['id']
                })
            
            logger.info(f"✅ Fetched {len(images)} images from Unsplash")
        else:
            logger.warning("⚠️ No results found in Unsplash response")
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 429:
            logger.error("❌ Unsplash API rate limit exceeded")
        elif e.response.status_code == 401:
            logger.error("❌ Invalid Unsplash API key")
        else:
            logger.error(f"❌ Unsplash HTTP error: {str(e)}")
    except requests.exceptions.Timeout:
        logger.error("❌ Unsplash API request timed out")
    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Unsplash request error: {str(e)}")
    except Exception as e:
        logger.error(f"❌ Unexpected error fetching from Unsplash: {str(e)}")
    
    return images


def fetch_images_from_apis(query: str, pexels_count: int = 5, unsplash_count: int = 5) -> List[Dict]:
    """
    Fetch images from both Pexels and Unsplash APIs
    
    Args:
        query: Search query string
        pexels_count: Number of images to fetch from Pexels
        unsplash_count: Number of images to fetch from Unsplash
        
    Returns:
        Combined list of image dictionaries from both sources
    """
    all_images = []
    
    # Fetch from Pexels
    pexels_images = fetch_images_pexels(query, pexels_count)
    all_images.extend(pexels_images)
    
    # Fetch from Unsplash
    unsplash_images = fetch_images_unsplash(query, unsplash_count)
    all_images.extend(unsplash_images)
    
    logger.info(f"📊 Total images fetched: {len(all_images)} ({len(pexels_images)} Pexels + {len(unsplash_images)} Unsplash)")
    
    return all_images


def validate_api_keys() -> Dict[str, bool]:
    """
    Validate API keys by making test requests
    
    Returns:
        Dictionary with validation status for each API
    """
    status = {
        'pexels': False,
        'unsplash': False
    }
    
    # Test Pexels
    if PEXELS_API_KEY != "YOUR_PEXELS_API_KEY_HERE":
        try:
            headers = {'Authorization': PEXELS_API_KEY}
            response = requests.get(
                PEXELS_API_URL,
                headers=headers,
                params={'query': 'test', 'per_page': 1},
                timeout=5
            )
            status['pexels'] = response.status_code == 200
        except:
            pass
    
    # Test Unsplash
    if UNSPLASH_ACCESS_KEY != "YOUR_UNSPLASH_ACCESS_KEY_HERE":
        try:
            headers = {'Authorization': f'Client-ID {UNSPLASH_ACCESS_KEY}'}
            response = requests.get(
                UNSPLASH_API_URL,
                headers=headers,
                params={'query': 'test', 'per_page': 1},
                timeout=5
            )
            status['unsplash'] = response.status_code == 200
        except:
            pass
    
    return status


# TODO: Future enhancement - Add more image sources
# - Pixabay API (free)
# - Flickr API (requires authentication)
# - Google Custom Search API (limited free tier)
# - Bing Image Search API (requires Azure)

# TODO: Future enhancement - Smart query optimization
# - Query expansion (synonyms, related terms)
# - Query translation for multi-language support
# - Trending/popular tags suggestion

# TODO: Future enhancement - Caching
# - Cache API responses to reduce API calls
# - Implement cache expiration (e.g., 24 hours)
# - Store in Redis or local file cache

# TODO: Future enhancement - Rate limiting
# - Track API usage per endpoint
# - Implement exponential backoff for rate limits
# - Queue requests during high load

# TODO: Future enhancement - Image quality filtering
# - Filter by minimum resolution
# - Filter by image orientation (portrait/landscape)
# - Filter by dominant colors

# TODO: Future enhancement - Fallback mechanisms
# - Try alternative APIs if primary fails
# - Use local image database as fallback
# - Implement graceful degradation
