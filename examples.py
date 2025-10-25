"""
Example usage and demo script for Image Similarity Search
Shows various ways to use the application programmatically
"""

import requests
import json
from pathlib import Path
from PIL import Image
import io


# ============================================================================
# EXAMPLE 1: Basic Image Upload with Query
# ============================================================================

def example_basic_search():
    """Basic example: Upload image with search query"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Image Search")
    print("="*60)
    
    # Create a sample image
    img = Image.new('RGB', (400, 300), color=(135, 206, 250))  # Sky blue
    img.save('demo_sky.jpg')
    
    # Upload and search
    with open('demo_sky.jpg', 'rb') as f:
        files = {'image': f}
        data = {'query': 'blue sky clouds'}
        
        response = requests.post(
            'http://localhost:5000/api/search',
            files=files,
            data=data
        )
    
    result = response.json()
    
    if result['success']:
        print(f"✅ Found {result['total_results']} similar images")
        print(f"📝 Query: {result['query']}")
        print(f"⏱️  Processing time: {result['processing_time']}")
        print("\nTop 3 Results:")
        for img_result in result['results'][:3]:
            print(f"  #{img_result['rank']}: {img_result['similarity_score']*100:.1f}% - {img_result['source']}")
    else:
        print(f"❌ Error: {result.get('error')}")
    
    # Cleanup
    Path('demo_sky.jpg').unlink()


# ============================================================================
# EXAMPLE 2: Auto-Generated Query from Filename
# ============================================================================

def example_auto_query():
    """Example: Let the system generate query from filename"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Auto-Generated Query")
    print("="*60)
    
    # Create image with descriptive filename
    img = Image.new('RGB', (400, 300), color=(255, 165, 0))  # Orange
    img.save('sunset_beach_ocean.jpg')
    
    # Upload without query (will auto-generate from filename)
    with open('sunset_beach_ocean.jpg', 'rb') as f:
        files = {'image': f}
        
        response = requests.post(
            'http://localhost:5000/api/search',
            files=files
        )
    
    result = response.json()
    
    if result['success']:
        print(f"✅ Auto-generated query: '{result['query']}'")
        print(f"📊 Found {result['total_results']} results")
    else:
        print(f"❌ Error: {result.get('error')}")
    
    # Cleanup
    Path('sunset_beach_ocean.jpg').unlink()


# ============================================================================
# EXAMPLE 3: Batch Processing Multiple Images
# ============================================================================

def example_batch_processing():
    """Example: Process multiple images"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Batch Processing")
    print("="*60)
    
    # Create different colored images
    images = [
        ('red_rose.jpg', (220, 20, 60), 'red flowers'),
        ('green_forest.jpg', (34, 139, 34), 'green forest trees'),
        ('blue_ocean.jpg', (0, 105, 148), 'blue ocean water')
    ]
    
    results = []
    
    for filename, color, query in images:
        # Create image
        img = Image.new('RGB', (300, 300), color=color)
        img.save(filename)
        
        # Search
        with open(filename, 'rb') as f:
            files = {'image': f}
            data = {'query': query}
            
            response = requests.post(
                'http://localhost:5000/api/search',
                files=files,
                data=data
            )
        
        result = response.json()
        results.append((filename, result))
        
        # Cleanup
        Path(filename).unlink()
    
    # Display results
    print("\nBatch Processing Results:")
    for filename, result in results:
        if result['success']:
            avg_similarity = sum(r['similarity_score'] for r in result['results']) / len(result['results'])
            print(f"  {filename}: {result['total_results']} results, avg similarity: {avg_similarity*100:.1f}%")
        else:
            print(f"  {filename}: Failed - {result.get('error')}")


# ============================================================================
# EXAMPLE 4: Error Handling
# ============================================================================

def example_error_handling():
    """Example: Handle various error scenarios"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Error Handling")
    print("="*60)
    
    # Test 1: Invalid file type
    print("\nTest 1: Invalid file type")
    try:
        with open('test.txt', 'w') as f:
            f.write('Not an image')
        
        with open('test.txt', 'rb') as f:
            files = {'image': ('test.txt', f, 'text/plain')}
            response = requests.post('http://localhost:5000/api/search', files=files)
        
        print(f"Response: {response.json()}")
        Path('test.txt').unlink()
    except Exception as e:
        print(f"Error: {str(e)}")
    
    # Test 2: Missing file
    print("\nTest 2: Missing file")
    try:
        response = requests.post('http://localhost:5000/api/search', data={'query': 'test'})
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {str(e)}")
    
    # Test 3: Oversized file (if you want to test this, uncomment)
    # print("\nTest 3: Oversized file")
    # Large file test would go here


# ============================================================================
# EXAMPLE 5: Working with Response Data
# ============================================================================

def example_response_processing():
    """Example: Process and analyze response data"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Response Data Processing")
    print("="*60)
    
    # Create sample image
    img = Image.new('RGB', (400, 300), color=(255, 192, 203))  # Pink
    img.save('demo_flowers.jpg')
    
    # Search
    with open('demo_flowers.jpg', 'rb') as f:
        files = {'image': f}
        data = {'query': 'pink flowers garden'}
        response = requests.post('http://localhost:5000/api/search', files=files, data=data)
    
    result = response.json()
    
    if result['success']:
        print(f"Query: {result['query']}")
        print(f"Total Results: {result['total_results']}")
        print(f"Processing Time: {result['processing_time']}")
        
        # Analyze similarity distribution
        scores = [r['similarity_score'] for r in result['results']]
        print(f"\nSimilarity Statistics:")
        print(f"  Highest: {max(scores)*100:.1f}%")
        print(f"  Lowest: {min(scores)*100:.1f}%")
        print(f"  Average: {sum(scores)/len(scores)*100:.1f}%")
        
        # Count by source
        sources = {}
        for r in result['results']:
            sources[r['source']] = sources.get(r['source'], 0) + 1
        
        print(f"\nResults by Source:")
        for source, count in sources.items():
            print(f"  {source}: {count}")
        
        # Export to JSON
        with open('search_results.json', 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n💾 Results saved to: search_results.json")
    
    # Cleanup
    Path('demo_flowers.jpg').unlink()


# ============================================================================
# EXAMPLE 6: Health Check
# ============================================================================

def example_health_check():
    """Example: Check server health"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Health Check")
    print("="*60)
    
    try:
        response = requests.get('http://localhost:5000/health', timeout=5)
        data = response.json()
        
        print(f"✅ Server Status: {data['status']}")
        print(f"   Model: {data['model']}")
        print(f"   Version: {data['version']}")
        
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running")
        print("   Start with: python app.py")
    except Exception as e:
        print(f"❌ Error: {str(e)}")


# ============================================================================
# EXAMPLE 7: Real Image Download and Search
# ============================================================================

def example_real_image_search():
    """Example: Download a real image and search"""
    print("\n" + "="*60)
    print("EXAMPLE 7: Real Image Search")
    print("="*60)
    
    # Download a sample image from Unsplash (free to use)
    image_url = "https://images.unsplash.com/photo-1506905925346-21bda4d32df4"
    
    try:
        print("Downloading sample image...")
        img_response = requests.get(image_url, timeout=10)
        img_response.raise_for_status()
        
        # Save image
        with open('mountain_sample.jpg', 'wb') as f:
            f.write(img_response.content)
        
        print("✅ Image downloaded")
        
        # Search for similar images
        print("Searching for similar images...")
        with open('mountain_sample.jpg', 'rb') as f:
            files = {'image': f}
            data = {'query': 'mountains landscape nature'}
            
            response = requests.post(
                'http://localhost:5000/api/search',
                files=files,
                data=data,
                timeout=30
            )
        
        result = response.json()
        
        if result['success']:
            print(f"✅ Found {result['total_results']} similar images")
            print("\nTop 5 Results:")
            for img_result in result['results'][:5]:
                print(f"  #{img_result['rank']}: {img_result['similarity_score']*100:.1f}% - {img_result['source']}")
                print(f"      URL: {img_result['url'][:60]}...")
        else:
            print(f"❌ Search failed: {result.get('error')}")
        
        # Cleanup
        Path('mountain_sample.jpg').unlink()
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


# ============================================================================
# Main Demo Runner
# ============================================================================

def run_all_examples():
    """Run all examples"""
    print("\n")
    print("╔════════════════════════════════════════════════════════════╗")
    print("║                                                            ║")
    print("║     🎓  IMAGE SIMILARITY SEARCH - DEMO EXAMPLES  🎓        ║")
    print("║                                                            ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    # Check if server is running
    try:
        response = requests.get('http://localhost:5000/health', timeout=2)
        if response.status_code != 200:
            print("\n⚠️ Server is not responding correctly")
            print("Please start the server with: python app.py")
            return
    except:
        print("\n⚠️ Server is not running")
        print("Please start the server with: python app.py")
        return
    
    print("\n✅ Server is running. Starting examples...\n")
    
    # Run examples
    try:
        example_health_check()
        example_basic_search()
        example_auto_query()
        example_response_processing()
        example_batch_processing()
        example_error_handling()
        
        # Optional: Uncomment to test with real images
        # example_real_image_search()
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during demo: {str(e)}")
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)
    print("\n💡 Try these examples yourself by modifying this script")
    print("📚 See README.md for more information")


if __name__ == "__main__":
    run_all_examples()
