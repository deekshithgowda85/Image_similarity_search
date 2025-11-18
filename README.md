# 🔍 Image Similarity Search Application

## Overview

A powerful image similarity search system that uses deep learning (ResNet50) to find visually similar images from the web. Upload any image, and the system will:
1. **🤖 Analyze the image content** using AI (ImageNet classification)
2. **🔍 Generate smart search keywords** based on what it recognizes
3. **🌐 Search Pexels and Unsplash** for similar images
4. **📊 Rank results** by visual similarity using deep learning features

No need to type search queries - the AI understands what's in your image!

---

## ✨ Features

- 🤖 **AI-Powered Recognition**: Automatically identifies objects, animals, scenes in your image
- 🔍 **Smart Query Generation**: Creates search keywords from image content (no manual input needed)
- 🧠 **Deep Learning**: ResNet50 pretrained on ImageNet for feature extraction
- 🌐 **Multi-Source Search**: Automatically fetches images from Pexels and Unsplash APIs
- 📊 **Similarity Ranking**: Cosine similarity scoring with percentage display
- 🎨 **Modern UI**: Drag-and-drop upload with responsive design
- 🚀 **Fast Processing**: Efficient feature extraction and comparison
- � **Mobile Friendly**: Fully responsive design

---

## 🎯 How It Works

1. **Upload Image**: Drag & drop or select any image
2. **AI Analysis**: ResNet50 classifier identifies what's in the image (e.g., "dog", "mountain", "car")
3. **Smart Search**: Automatically searches Pexels/Unsplash using AI-generated keywords
4. **Feature Extraction**: Extracts 2048-dimensional feature vectors from all images
5. **Similarity Scoring**: Ranks results by cosine similarity (0-100%)
6. **Display Results**: Shows top similar images with scores

**Example**: Upload a photo of a golden retriever → AI recognizes "golden retriever" → Searches for "golden retriever" → Returns visually similar dog images ranked by similarity

---

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Internet connection (for downloading model and fetching images)

### Step 1: Clone or Download

```bash
# If using git
git clone <repository-url>
cd image_similarity_search

# Or simply extract the ZIP file
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: The first time you run the application, PyTorch will download the ResNet50 model (~100MB). This is a one-time download.

### Step 4: Configure API Keys

1. Copy the `.env.example` file to `.env`:

   ```bash
   # Windows
   copy .env.example .env

   # macOS/Linux
   cp .env.example .env
   ```

2. Edit `.env` file and add your API keys:
   ```env
   PEXELS_API_KEY=your_actual_pexels_api_key_here
   UNSPLASH_ACCESS_KEY=your_actual_unsplash_access_key_here
   ```

---

## 🔑 Getting API Keys

### Pexels API Key (Free)

1. Visit: https://www.pexels.com/api/
2. Sign up for a free account
3. Copy your API key
4. Paste it in `.env` file

### Unsplash Access Key (Free)

1. Visit: https://unsplash.com/developers
2. Create a free developer account
3. Create a new application
4. Copy your Access Key
5. Paste it in `.env` file

**Without API keys**, the application will still work but won't fetch external images for comparison.

---

## 🚀 Usage

### Starting the Application

```bash
python app.py
```

You should see:

```
╔════════════════════════════════════════════════════════════╗
║                                                            ║
║     🔍  IMAGE SIMILARITY SEARCH  🔍                        ║
║                                                            ║
║     Powered by ResNet50 Deep Learning                     ║
║                                                            ║
╚════════════════════════════════════════════════════════════╝

✨ Available Endpoints:
   • GET  /          - Web interface
   • POST /api/search - Search similar images
   • GET  /health     - Health check

🌐 Web Interface:
   Open your browser and visit: http://localhost:5000
```

### Using the Web Interface

1. **Open Browser**: Navigate to http://localhost:5000
2. **Upload Image**:
   - Drag and drop an image, or
   - Click the upload area to browse files
3. **Optional Query**: Enter a search term (or leave empty to auto-generate)
4. **Search**: Click "Search Similar Images"
5. **View Results**: Ranked similar images with similarity percentages

---

## 📡 API Usage

### cURL Example

```bash
# With search query
curl -X POST http://localhost:5000/api/search \
     -F "image=@sunset.jpg" \
     -F "query=beach sunset"

# Without query (auto-generated from filename)
curl -X POST http://localhost:5000/api/search \
     -F "image=@mountain_landscape.jpg"
```

### Python Requests Example

```python
import requests

# Upload image for similarity search
files = {'image': open('your_image.jpg', 'rb')}
data = {'query': 'sunset beach'}  # Optional

response = requests.post('http://localhost:5000/api/search',
                        files=files,
                        data=data)

result = response.json()
print(f"Found {result['total_results']} similar images")

for img in result['results']:
    print(f"Rank #{img['rank']}: {img['similarity_score']*100:.1f}% - {img['source']}")
```

### JavaScript Fetch Example

```javascript
const formData = new FormData();
formData.append("image", fileInput.files[0]);
formData.append("query", "mountains");

fetch("/api/search", {
  method: "POST",
  body: formData,
})
  .then((response) => response.json())
  .then((data) => {
    console.log("Results:", data.results);
  });
```

---

## 📊 API Response Format

```json
{
  "success": true,
  "query": "sunset beach",
  "total_results": 10,
  "processing_time": "3.45s",
  "results": [
    {
      "url": "https://images.pexels.com/...",
      "thumbnail": "https://images.pexels.com/.../small",
      "similarity_score": 0.8734,
      "rank": 1,
      "source": "pexels",
      "image_id": "12345"
    }
  ]
}
```

---

## 🏗️ Project Structure

```
image_similarity_search/
│
├── app.py                 # Main Flask application
├── model_utils.py         # ResNet50 feature extraction
├── image_fetcher.py       # Pexels/Unsplash API integration
├── requirements.txt       # Python dependencies
├── README.md             # This file
│
├── uploads/              # Temporary upload folder (auto-created)
└── static/               # Optional: for separate CSS/JS files
```

---

## 🔧 Configuration

### File Upload Limits

Edit `app.py`:

```python
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png', 'gif', 'webp'}
```

### Change Port

```python
app.run(host='0.0.0.0', port=5000)  # Change 5000 to your desired port
```

### Number of Fetched Images

Edit `image_fetcher.py`:

```python
def fetch_images_from_apis(query: str, pexels_count: int = 5, unsplash_count: int = 5):
    # Change counts as needed (5 + 5 = 10 total by default)
```

---

## 🧠 How It Works

### 1. Feature Extraction

- Uses ResNet50 (pretrained on ImageNet)
- Removes final classification layer
- Extracts 2048-dimensional feature vectors
- Applies ImageNet normalization

### 2. Image Fetching

- Searches Pexels API (5 images)
- Searches Unsplash API (5 images)
- Handles rate limits and errors gracefully

### 3. Similarity Calculation

- Cosine similarity between feature vectors
- Formula: `similarity = (A · B) / (||A|| × ||B||)`
- Score range: 0.0 (different) to 1.0 (identical)

### 4. Ranking

- Sorts by similarity score (descending)
- Assigns rank numbers
- Returns top results

---

## 🐛 Troubleshooting

### ModuleNotFoundError

```bash
# Ensure you're in the virtual environment
pip install -r requirements.txt
```

### Port Already in Use

```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# macOS/Linux
lsof -ti:5000 | xargs kill -9
```

### API Key Errors

- Check that API keys are correctly copied (no extra spaces)
- Verify keys are valid on respective platforms
- Check API rate limits (50 requests/hour for free tiers)

### Model Download Issues

- Ensure stable internet connection
- PyTorch will auto-download ResNet50 (~100MB)
- Check `~/.cache/torch/hub/checkpoints/` for downloaded model

### Image Upload Fails

- Check file size (max 16MB)
- Verify file format (JPG, PNG, GIF, WebP only)
- Try different image file

### No Results Found

- Try more generic search terms
- Check API keys are configured
- Verify internet connection

---

## 🚀 Performance Tips

### Speed Optimization

1. **Use GPU** (if available):

   ```python
   # In model_utils.py
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   model = model.to(device)
   ```

2. **Batch Processing**: Process multiple images in parallel

3. **Feature Caching**: Cache extracted features with Redis

### Memory Optimization

- Process images in smaller batches
- Clear cache periodically
- Use lower resolution thumbnails

---

## 🔮 Future Enhancements

### Planned Features (TODOs)

- [ ] **BLIP Integration**: Automatic image captioning for better queries
- [ ] **Redis Caching**: Cache feature vectors for faster searches
- [ ] **Batch Upload**: Upload multiple images at once
- [ ] **Export Results**: Download results as JSON/CSV
- [ ] **Image Filters**: Preprocessing options (blur, sharpen, etc.)
- [ ] **Advanced Models**: CLIP, EfficientNet, Vision Transformers
- [ ] **Docker Support**: Containerized deployment
- [ ] **Rate Limiting**: Per-IP request throttling
- [ ] **User Authentication**: API key-based access control
- [ ] **Analytics Dashboard**: Search history and statistics

---

## 📝 Testing Examples

### Test Image URLs

You can test with these sample images:

```bash
# Nature
curl -o nature.jpg https://images.pexels.com/photos/414612/pexels-photo-414612.jpeg

# Architecture
curl -o building.jpg https://images.unsplash.com/photo-1486718448742-163732cd1544

# Animals
curl -o cat.jpg https://images.pexels.com/photos/45201/kitty-cat-kitten-pet-45201.jpeg
```

### Test Workflow

1. Start application: `python app.py`
2. Open browser: http://localhost:5000
3. Upload `nature.jpg`
4. Enter query: "mountains landscape"
5. Click "Search Similar Images"
6. Verify 10 results with similarity scores

---

## 🔒 Security Considerations

- File upload validation (type, size)
- Secure filename handling (werkzeug.secure_filename)
- Input sanitization
- API key protection (use environment variables in production)
- Rate limiting recommended for production

---

## 📄 License

This project is provided as-is for educational and demonstration purposes.

---

## 🤝 Contributing

Feel free to:

- Report bugs
- Suggest features
- Submit pull requests
- Improve documentation

---

## 📞 Support

For issues or questions:

1. Check troubleshooting section
2. Review error logs in console
3. Verify API keys and dependencies
4. Test with different images

---

## 🌟 Credits

- **ResNet50**: He et al., "Deep Residual Learning for Image Recognition"
- **Pexels**: Free stock photos API
- **Unsplash**: Beautiful free images
- **PyTorch**: Deep learning framework
- **Flask**: Web framework

---

## 📚 Technical Details

### Model Architecture

```
ResNet50 (pretrained)
├── Conv1 (64 filters)
├── Layer1 (3 blocks)
├── Layer2 (4 blocks)
├── Layer3 (6 blocks)
├── Layer4 (3 blocks)
└── AvgPool → 2048-dim features (FC layer removed)
```

### Image Preprocessing Pipeline

```
Input Image (any size)
    ↓
Resize(256) - Shortest side to 256px
    ↓
CenterCrop(224) - 224×224 square
    ↓
ToTensor() - Normalize to [0, 1]
    ↓
Normalize(ImageNet mean/std)
    ↓
ResNet50 Feature Extraction
    ↓
2048-dim feature vector
```

### Similarity Scoring

```
Features A (2048-dim) ←→ Features B (2048-dim)
              ↓
    Cosine Similarity
              ↓
    Score: 0.0 to 1.0
```

---

**Last Updated**: October 25, 2025
**Version**: 1.0.0
**Status**: ✅ Production Ready
