"""
Test script for Image Similarity Search application
Run this to verify installation and functionality
"""

import os
import sys
import requests
import json
from pathlib import Path

def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60 + "\n")


def check_dependencies():
    """Check if all required packages are installed"""
    print_section("📦 Checking Dependencies")
    
    required_packages = {
        'flask': 'Flask',
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'PIL': 'Pillow',
        'requests': 'Requests',
        'sklearn': 'scikit-learn',
        'numpy': 'NumPy'
    }
    
    missing = []
    
    for module, name in required_packages.items():
        try:
            __import__(module)
            print(f"✅ {name} installed")
        except ImportError:
            print(f"❌ {name} NOT installed")
            missing.append(name)
    
    if missing:
        print(f"\n⚠️ Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies installed!")
    return True


def check_model_loading():
    """Test model initialization"""
    print_section("🤖 Testing Model Loading")
    
    try:
        from model_utils import initialize_model
        
        print("Loading ResNet50 model...")
        model, transform = initialize_model()
        
        print("✅ Model loaded successfully!")
        print(f"   Model type: {type(model)}")
        print(f"   Transform type: {type(transform)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model loading failed: {str(e)}")
        return False


def check_feature_extraction():
    """Test feature extraction with dummy image"""
    print_section("🎨 Testing Feature Extraction")
    
    try:
        from PIL import Image
        import numpy as np
        from model_utils import initialize_model, extract_features
        
        # Create dummy image
        print("Creating test image...")
        dummy_img = Image.new('RGB', (224, 224), color=(73, 109, 137))
        temp_path = "test_image.jpg"
        dummy_img.save(temp_path)
        
        # Initialize model
        model, transform = initialize_model()
        
        # Extract features
        print("Extracting features...")
        features = extract_features(temp_path, model, transform)
        
        # Clean up
        os.remove(temp_path)
        
        if features is not None:
            print(f"✅ Feature extraction successful!")
            print(f"   Feature shape: {features.shape}")
            print(f"   Feature type: {type(features)}")
            return True
        else:
            print("❌ Feature extraction returned None")
            return False
        
    except Exception as e:
        print(f"❌ Feature extraction failed: {str(e)}")
        return False


def check_api_keys():
    """Check if API keys are configured"""
    print_section("🔑 Checking API Keys")
    
    try:
        from image_fetcher import PEXELS_API_KEY, UNSPLASH_ACCESS_KEY
        
        pexels_ok = PEXELS_API_KEY != "YOUR_PEXELS_API_KEY_HERE"
        unsplash_ok = UNSPLASH_ACCESS_KEY != "YOUR_UNSPLASH_ACCESS_KEY_HERE"
        
        if pexels_ok:
            print("✅ Pexels API key configured")
        else:
            print("⚠️ Pexels API key NOT configured")
            print("   Get key at: https://www.pexels.com/api/")
        
        if unsplash_ok:
            print("✅ Unsplash API key configured")
        else:
            print("⚠️ Unsplash API key NOT configured")
            print("   Get key at: https://unsplash.com/developers")
        
        if not pexels_ok and not unsplash_ok:
            print("\n⚠️ No API keys configured. Image fetching will not work.")
            print("   The app will still run, but won't fetch external images.")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Error checking API keys: {str(e)}")
        return False


def check_server_health():
    """Check if server is running and healthy"""
    print_section("🏥 Checking Server Health")
    
    try:
        response = requests.get("http://localhost:5000/health", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Server is healthy!")
            print(f"   Status: {data.get('status')}")
            print(f"   Model: {data.get('model')}")
            print(f"   Version: {data.get('version')}")
            return True
        else:
            print(f"❌ Server returned status code: {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("⚠️ Server is not running")
        print("   Start server with: python app.py")
        return False
    except Exception as e:
        print(f"❌ Health check failed: {str(e)}")
        return False


def test_api_endpoint():
    """Test API search endpoint with dummy image"""
    print_section("🔍 Testing API Endpoint")
    
    try:
        from PIL import Image
        
        # Create test image
        print("Creating test image...")
        test_img = Image.new('RGB', (400, 300), color=(100, 150, 200))
        test_path = "test_search.jpg"
        test_img.save(test_path)
        
        # Test API
        print("Sending request to /api/search...")
        files = {'image': open(test_path, 'rb')}
        data = {'query': 'test'}
        
        response = requests.post(
            "http://localhost:5000/api/search",
            files=files,
            data=data,
            timeout=30
        )
        
        # Clean up
        os.remove(test_path)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ API endpoint working!")
            print(f"   Success: {result.get('success')}")
            print(f"   Query: {result.get('query')}")
            print(f"   Results: {result.get('total_results')}")
            print(f"   Processing time: {result.get('processing_time')}")
            return True
        else:
            print(f"❌ API returned status code: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
        
    except requests.exceptions.ConnectionError:
        print("⚠️ Server is not running")
        print("   Start server with: python app.py")
        return False
    except Exception as e:
        print(f"❌ API test failed: {str(e)}")
        return False


def check_folder_structure():
    """Verify folder structure"""
    print_section("📁 Checking Folder Structure")
    
    required_files = [
        'app.py',
        'model_utils.py',
        'image_fetcher.py',
        'requirements.txt',
        'README.md'
    ]
    
    all_exist = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} NOT FOUND")
            all_exist = False
    
    # Check uploads folder
    if os.path.exists('uploads'):
        print(f"✅ uploads/ folder exists")
    else:
        print(f"ℹ️ uploads/ folder will be created automatically")
    
    return all_exist


def run_all_tests(include_server_tests=False):
    """Run all tests"""
    print("\n")
    print("╔════════════════════════════════════════════════════════════╗")
    print("║                                                            ║")
    print("║     🧪  IMAGE SIMILARITY SEARCH - TEST SUITE  🧪           ║")
    print("║                                                            ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    results = {}
    
    # Basic checks
    results['folder_structure'] = check_folder_structure()
    results['dependencies'] = check_dependencies()
    results['api_keys'] = check_api_keys()
    
    # Model tests
    if results['dependencies']:
        results['model_loading'] = check_model_loading()
        results['feature_extraction'] = check_feature_extraction()
    
    # Server tests (optional)
    if include_server_tests:
        results['server_health'] = check_server_health()
        if results['server_health']:
            results['api_endpoint'] = test_api_endpoint()
    
    # Summary
    print_section("📊 Test Summary")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, passed_test in results.items():
        status = "✅ PASS" if passed_test else "❌ FAIL"
        print(f"{status} - {test_name.replace('_', ' ').title()}")
    
    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total} tests passed")
    print('='*60)
    
    if passed == total:
        print("\n🎉 All tests passed! Ready to use.")
        print("Start the server with: python app.py")
    else:
        print("\n⚠️ Some tests failed. Please fix the issues above.")
    
    return passed == total


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Image Similarity Search application')
    parser.add_argument('--server', action='store_true', 
                       help='Include server tests (requires server to be running)')
    
    args = parser.parse_args()
    
    success = run_all_tests(include_server_tests=args.server)
    sys.exit(0 if success else 1)
