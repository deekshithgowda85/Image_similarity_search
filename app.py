"""
Image Similarity Search Application
Flask backend with ResNet50 feature extraction and web scraping
"""

import os
import logging
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
from model_utils import (
    initialize_model, 
    initialize_classifier_model,
    extract_features, 
    calculate_similarity,
    generate_search_query_from_image
)
from image_fetcher import fetch_images_from_apis
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Flask app configuration
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = './uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png', 'gif', 'webp'}

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize models at startup
logger.info("🚀 Loading ResNet50 models...")
model, transform = initialize_model()
classifier, classifier_transform = initialize_classifier_model()
logger.info("✅ Models loaded successfully!")


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def generate_query_from_filename(filename: str) -> str:
    """Generate search query from filename if no query is provided"""
    name = os.path.splitext(filename)[0]
    name = name.replace('_', ' ').replace('-', ' ')
    name = ' '.join(name.split())
    logger.info(f"📝 Generated query from filename: '{name}'")
    return name


def search_similar_images(uploaded_file_path: str, query: str = None) -> dict:
    """Main orchestration function for similarity search"""
    try:
        start_time = time.time()
        
        # Generate search query from image content using AI if no query provided
        if not query or query.strip() == '':
            logger.info("🤖 No query provided - using AI to analyze image content...")
            query = generate_search_query_from_image(uploaded_file_path, classifier, classifier_transform)
        
        logger.info(f"🔍 Searching for: '{query}'")
        
        logger.info("📸 Extracting features from uploaded image...")
        uploaded_features = extract_features(uploaded_file_path, model, transform)
        
        if uploaded_features is None:
            return {
                'success': False,
                'error': 'Failed to extract features from uploaded image'
            }
        
        logger.info("🌐 Fetching images from Pexels and Unsplash...")
        fetched_images = fetch_images_from_apis(query)
        
        if not fetched_images:
            return {
                'success': False,
                'error': 'No images found from external sources. Please try a different query.'
            }
        
        logger.info(f"✅ Fetched {len(fetched_images)} images")
        
        results = []
        for img_data in fetched_images:
            try:
                logger.info(f"🔄 Processing {img_data['source']} image...")
                fetched_features = extract_features(img_data['url'], model, transform, is_url=True)
                
                if fetched_features is not None:
                    similarity_score = calculate_similarity(uploaded_features, fetched_features)
                    results.append({
                        'url': img_data['url'],
                        'thumbnail': img_data['thumbnail'],
                        'similarity_score': float(similarity_score),
                        'source': img_data['source'],
                        'image_id': img_data['id']
                    })
                else:
                    logger.warning(f"⚠️ Failed to extract features from {img_data['source']} image")
                    
            except Exception as e:
                logger.error(f"❌ Error processing image: {str(e)}")
                continue
        
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        for idx, result in enumerate(results, 1):
            result['rank'] = idx
        
        elapsed_time = time.time() - start_time
        logger.info(f"⏱️ Search completed in {elapsed_time:.2f} seconds")
        
        return {
            'success': True,
            'query': query,
            'total_results': len(results),
            'processing_time': f"{elapsed_time:.2f}s",
            'results': results
        }
        
    except Exception as e:
        logger.error(f"❌ Error in search_similar_images: {str(e)}")
        return {
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }


# HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Image Similarity Search - AI Vision</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        :root {
            --black: #000000;
            --gray-dark: #1a1a1a;
            --gray-medium: #2d2d2d;
            --gray-light: #404040;
            --slate-bg: #f8fafc;
            --slate-border: #e2e8f0;
            --slate-text: #64748b;
            --white: #ffffff;
            --accent: #000000;
            --accent-hover: #1a1a1a;
            --success: #10b981;
            --danger: #ef4444;
            --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
            --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
            --shadow-xl: 0 20px 25px -5px rgba(0, 0, 0, 0.1);
        }
        
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--slate-bg);
            color: var(--gray-dark);
            line-height: 1.6;
        }
        
        .navbar {
            background: var(--black);
            padding: 0;
            position: sticky;
            top: 0;
            z-index: 100;
        }
        
        .nav-container {
            max-width: 1400px;
            margin: 0 auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 1rem 2rem;
        }
        
        .nav-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            font-weight: 700;
            font-size: 1.25rem;
            color: var(--white);
            text-decoration: none;
        }
        
        .nav-logo {
            width: 40px;
            height: 40px;
            background: var(--white);
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            color: var(--black);
            font-size: 1.25rem;
        }
        
        .nav-menu {
            display: flex;
            gap: 2rem;
            align-items: center;
            list-style: none;
        }
        
        .nav-link {
            color: rgba(255, 255, 255, 0.7);
            text-decoration: none;
            font-weight: 500;
            font-size: 0.95rem;
            transition: color 0.2s;
            padding: 0.5rem 0;
        }
        
        .nav-link:hover {
            color: var(--white);
        }
        
        .nav-link.active {
            color: var(--white);
            border-bottom: 2px solid var(--white);
        }
        
        .nav-btn {
            background: var(--white);
            color: var(--black);
            padding: 0.6rem 1.5rem;
            border-radius: 8px;
            border: none;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            font-size: 0.95rem;
        }
        
        .nav-btn:hover {
            background: var(--slate-bg);
            transform: translateY(-1px);
        }
        
        .main-container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 3rem 2rem;
        }
        
        .header-section {
            text-align: center;
            margin-bottom: 3rem;
        }
        
        .header-section h1 {
            font-size: 2.5rem;
            font-weight: 800;
            color: var(--black);
            margin-bottom: 0.75rem;
        }
        
        .header-section p {
            font-size: 1.125rem;
            color: var(--slate-text);
            max-width: 600px;
            margin: 0 auto;
        }
        
        .model-card {
            background: var(--black);
            padding: 2rem;
            border-radius: 16px;
            margin-bottom: 3rem;
            color: var(--white);
            box-shadow: var(--shadow-lg);
        }
        
        .model-content {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 2rem;
        }
        
        .model-info {
            flex: 1;
        }
        
        .model-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.1);
            padding: 0.5rem 1rem;
            border-radius: 8px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 1rem;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .model-info h2 {
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 0.75rem;
        }
        
        .model-info p {
            font-size: 1rem;
            line-height: 1.6;
            color: rgba(255, 255, 255, 0.8);
        }
        
        .model-stats {
            display: flex;
            gap: 3rem;
        }
        
        .model-stat {
            text-align: center;
        }
        
        .model-stat-value {
            font-size: 2.5rem;
            font-weight: 800;
            display: block;
            margin-bottom: 0.25rem;
        }
        
        .model-stat-label {
            font-size: 0.9rem;
            color: rgba(255, 255, 255, 0.7);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        .upload-section {
            background: var(--white);
            border-radius: 16px;
            padding: 2.5rem;
            border: 1px solid var(--slate-border);
            margin-bottom: 3rem;
            box-shadow: var(--shadow-sm);
        }
        
        .section-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--black);
            margin-bottom: 1.5rem;
        }
        
        .upload-area {
            border: 2px dashed var(--slate-border);
            border-radius: 12px;
            padding: 3rem 2rem;
            text-align: center;
            background: var(--slate-bg);
            cursor: pointer;
            transition: all 0.3s;
        }
        
        .upload-area:hover {
            border-color: var(--black);
            background: rgba(0, 0, 0, 0.02);
        }
        
        .upload-area.dragover {
            border-color: var(--black);
            background: rgba(0, 0, 0, 0.05);
            border-style: solid;
        }
        
        .upload-area h3 {
            font-size: 1.25rem;
            color: var(--black);
            margin-bottom: 0.5rem;
            font-weight: 600;
        }
        
        .upload-area p {
            color: var(--slate-text);
            font-size: 0.95rem;
            margin-bottom: 1rem;
        }
        
        .file-formats {
            display: flex;
            gap: 0.5rem;
            justify-content: center;
            flex-wrap: wrap;
        }
        
        .format-badge {
            background: var(--white);
            color: var(--slate-text);
            padding: 0.25rem 0.75rem;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 600;
            border: 1px solid var(--slate-border);
        }
        
        #fileInput {
            display: none;
        }
        
        .preview-section {
            display: none;
            margin-top: 2rem;
        }
        
        .preview-grid {
            display: grid;
            grid-template-columns: 350px 1fr;
            gap: 2rem;
            align-items: start;
        }
        
        .preview-image-container {
            position: relative;
        }
        
        .preview-image {
            width: 100%;
            border-radius: 12px;
            border: 1px solid var(--slate-border);
            overflow: hidden;
            background: var(--slate-bg);
        }
        
        .preview-image img {
            width: 100%;
            height: auto;
            display: block;
        }
        
        .remove-btn {
            position: absolute;
            top: 12px;
            right: 12px;
            background: var(--danger);
            color: var(--white);
            border: none;
            border-radius: 8px;
            width: 36px;
            height: 36px;
            font-size: 1.25rem;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: var(--shadow-md);
            transition: all 0.2s;
        }
        
        .remove-btn:hover {
            background: #dc2626;
            transform: scale(1.05);
        }
        
        .form-group {
            margin-bottom: 1.5rem;
        }
        
        .form-label {
            display: block;
            font-weight: 600;
            color: var(--black);
            margin-bottom: 0.5rem;
            font-size: 0.95rem;
        }
        
        .form-input {
            width: 100%;
            padding: 0.875rem 1rem;
            border: 1px solid var(--slate-border);
            border-radius: 8px;
            font-size: 1rem;
            transition: all 0.2s;
            background: var(--white);
        }
        
        .form-input:focus {
            outline: none;
            border-color: var(--black);
            box-shadow: 0 0 0 3px rgba(0, 0, 0, 0.05);
        }
        
        .info-box {
            background: rgba(0, 0, 0, 0.03);
            border: 1px solid rgba(0, 0, 0, 0.1);
            padding: 1rem;
            border-radius: 8px;
            margin-top: 0.75rem;
            color: var(--gray-medium);
            font-size: 0.9rem;
            line-height: 1.5;
        }
        
        .search-btn {
            background: var(--black);
            color: var(--white);
            border: none;
            padding: 1rem 2rem;
            border-radius: 8px;
            font-size: 1.05rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            box-shadow: var(--shadow-md);
            width: 100%;
        }
        
        .search-btn:hover:not(:disabled) {
            background: var(--gray-dark);
            transform: translateY(-2px);
            box-shadow: var(--shadow-lg);
        }
        
        .search-btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        .loading-section {
            display: none;
            text-align: center;
            padding: 3rem;
            background: var(--white);
            border-radius: 16px;
            border: 1px solid var(--slate-border);
            margin-bottom: 3rem;
        }
        
        .spinner {
            border: 4px solid var(--slate-border);
            border-top: 4px solid var(--black);
            border-radius: 50%;
            width: 60px;
            height: 60px;
            animation: spin 0.8s linear infinite;
            margin: 0 auto 1.5rem;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .loading-section h3 {
            font-size: 1.25rem;
            color: var(--black);
            margin-bottom: 0.5rem;
            font-weight: 600;
        }
        
        .loading-section p {
            color: var(--slate-text);
        }
        
        .results-section {
            display: none;
        }
        
        .results-header {
            background: var(--white);
            padding: 2rem;
            border-radius: 16px;
            border: 1px solid var(--slate-border);
            margin-bottom: 2rem;
            text-align: center;
        }
        
        .results-header h2 {
            font-size: 1.75rem;
            color: var(--black);
            margin-bottom: 0.75rem;
            font-weight: 700;
        }
        
        .results-meta {
            display: flex;
            gap: 2rem;
            justify-content: center;
            flex-wrap: wrap;
        }
        
        .meta-item {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            color: var(--slate-text);
            font-size: 0.95rem;
        }
        
        .meta-item strong {
            color: var(--black);
            font-weight: 600;
        }
        
        .results-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 1.5rem;
        }
        
        .result-card {
            background: var(--white);
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--slate-border);
            transition: all 0.3s;
            cursor: pointer;
            position: relative;
        }
        
        .result-card:hover {
            transform: translateY(-8px);
            box-shadow: var(--shadow-xl);
            border-color: var(--black);
        }
        
        .result-image {
            width: 100%;
            height: 220px;
            object-fit: cover;
            background: var(--slate-bg);
        }
        
        .result-info {
            padding: 1.25rem;
        }
        
        .rank-badge {
            position: absolute;
            top: 12px;
            left: 12px;
            background: var(--black);
            color: var(--white);
            padding: 0.5rem 1rem;
            border-radius: 8px;
            font-weight: 700;
            font-size: 0.875rem;
            box-shadow: var(--shadow-md);
        }
        
        .similarity-badge {
            position: absolute;
            top: 12px;
            right: 12px;
            background: var(--success);
            color: var(--white);
            padding: 0.5rem 1rem;
            border-radius: 8px;
            font-weight: 700;
            font-size: 0.875rem;
            box-shadow: var(--shadow-md);
        }
        
        .source-info {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .source-badge {
            padding: 0.375rem 0.875rem;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        .source-pexels {
            background: #05A081;
            color: var(--white);
        }
        
        .source-unsplash {
            background: var(--black);
            color: var(--white);
        }
        
        .view-link {
            color: var(--black);
            font-size: 0.875rem;
            font-weight: 600;
            text-decoration: none;
        }
        
        .view-link:hover {
            color: var(--gray-light);
        }
        
        .error-message {
            background: #fee2e2;
            color: #991b1b;
            padding: 1rem 1.25rem;
            border-radius: 8px;
            border-left: 4px solid var(--danger);
            margin-top: 1.5rem;
            display: none;
            font-size: 0.95rem;
        }
        
        .footer {
            background: var(--black);
            color: var(--white);
            padding: 3rem 2rem;
            margin-top: 4rem;
        }
        
        .footer-container {
            max-width: 1400px;
            margin: 0 auto;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 3rem;
        }
        
        .footer-section h3 {
            font-size: 1.125rem;
            font-weight: 700;
            margin-bottom: 1rem;
        }
        
        .footer-section p {
            color: rgba(255, 255, 255, 0.7);
            line-height: 1.6;
            margin-bottom: 1rem;
        }
        
        .footer-links {
            list-style: none;
        }
        
        .footer-links li {
            margin-bottom: 0.75rem;
        }
        
        .footer-links a {
            color: rgba(255, 255, 255, 0.7);
            text-decoration: none;
            transition: color 0.2s;
        }
        
        .footer-links a:hover {
            color: var(--white);
        }
        
        .footer-bottom {
            max-width: 1400px;
            margin: 3rem auto 0;
            padding-top: 2rem;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            text-align: center;
            color: rgba(255, 255, 255, 0.7);
            font-size: 0.9rem;
        }
        
        @media (max-width: 1024px) {
            .preview-grid {
                grid-template-columns: 1fr;
            }
            
            .nav-menu {
                display: none;
            }
            
            .model-content {
                flex-direction: column;
            }
            
            .model-stats {
                gap: 2rem;
            }
        }
        
        @media (max-width: 768px) {
            .main-container {
                padding: 2rem 1rem;
            }
            
            .header-section h1 {
                font-size: 2rem;
            }
            
            .model-card {
                padding: 1.5rem;
            }
            
            .model-info h2 {
                font-size: 1.5rem;
            }
            
            .model-stats {
                flex-direction: column;
                gap: 1.5rem;
            }
            
            .results-grid {
                grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
                gap: 1rem;
            }
            
            .upload-section {
                padding: 1.5rem;
            }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <a href="#" class="nav-brand">
                               <span> Vision Search</span>
            </a>
            <ul class="nav-menu">
                <li><a href="#" class="nav-link active">Search</a></li>
            </ul>
            <button class="nav-btn">Get Started</button>
        </div>
    </nav>

    <div class="main-container">
        <div class="header-section">
            <h1>Image Similarity Search</h1>
            <p>Upload an image and discover visually similar images using advanced AI-powered deep learning technology</p>
        </div>

        <div class="model-card">
            <div class="model-content">
                <div class="model-info">
                    <div class="model-badge">AI Powered</div>
                    <h2>ResNet50 Deep Learning Model</h2>
                    <p>Utilizing state-of-the-art ResNet50 architecture with 50 layers for precise feature extraction and image similarity matching. Trained on millions of images to deliver exceptional accuracy in visual search.</p>
                </div>
                <div class="model-stats">
                    <div class="model-stat">
                        <span class="model-stat-value">50</span>
                        <span class="model-stat-label">Layers</span>
                    </div>
                    <div class="model-stat">
                        <span class="model-stat-value">95%</span>
                        <span class="model-stat-label">Accuracy</span>
                    </div>
                    <div class="model-stat">
                        <span class="model-stat-value">2.5s</span>
                        <span class="model-stat-label">Speed</span>
                    </div>
                </div>
            </div>
        </div>

        <div class="upload-section">
            <h2 class="section-title">Upload Your Image</h2>
            
            <div class="upload-area" id="uploadArea">
                <h3>Drag and drop your image here</h3>
                <p>or click to browse from your device</p>
                <div class="file-formats">
                    <span class="format-badge">JPG</span>
                    <span class="format-badge">JPEG</span>
                    <span class="format-badge">PNG</span>
                    <span class="format-badge">GIF</span>
                    <span class="format-badge">WEBP</span>
                </div>
                <input type="file" id="fileInput" accept="image/*">
            </div>

            <div class="preview-section" id="previewSection">
                <div class="preview-grid">
                    <div class="preview-image-container">
                        <div class="preview-image">
                            <img id="previewImg" src="" alt="Preview">
                        </div>
                        <button class="remove-btn" id="removeBtn">×</button>
                    </div>
                    
                    <div>
                        <div class="form-group">
                            <label class="form-label" for="queryInput">
                                Search Query (Optional)
                            </label>
                            <input 
                                type="text" 
                                class="form-input" 
                                id="queryInput" 
                                placeholder="e.g., sunset, mountains, ocean..."
                            >
                            <div class="info-box">
                                Leave empty to auto-generate query from filename. Providing a specific query helps find more relevant matches.
                            </div>
                        </div>
                        
                        <button class="search-btn" id="searchBtn">
                            Search Similar Images
                        </button>
                    </div>
                </div>
            </div>

            <div class="error-message" id="errorMessage"></div>
        </div>

        <div class="loading-section" id="loadingSection">
            <div class="spinner"></div>
            <h3>Analyzing Your Image</h3>
            <p>Extracting features and searching for similar images...</p>
        </div>

        <div class="results-section" id="resultsSection">
            <div class="results-header">
                <h2>Similar Images Found</h2>
                <div class="results-meta" id="resultsMeta">
                    <div class="meta-item">
                        <span>Query:</span>
                        <strong id="queryText">—</strong>
                    </div>
                    <div class="meta-item">
                        <span>Results:</span>
                        <strong id="totalResults">—</strong>
                    </div>
                    <div class="meta-item">
                        <span>Time:</span>
                        <strong id="processingTime">—</strong>
                    </div>
                </div>
            </div>

            <div class="results-grid" id="resultsGrid"></div>
        </div>
    </div>

    <footer class="footer">
        <div class="footer-container">
            <div class="footer-section">
                <h3>AI Vision Search</h3>
                <p>Advanced image similarity search powered by ResNet50 deep learning technology. Find visually similar images with precision and speed.</p>
            </div>
            <div class="footer-section">
                <h3>Product</h3>
                <ul class="footer-links">
               
                    <li><a href="#">API Documentation</a></li>
                    
                </ul>
            </div>
            <div class="footer-section">
                <h3>Company</h3>
                <ul class="footer-links">
                    <li><a href="#">About Us</a></li>
                   
                </ul>
            </div>
            <div class="footer-section">
                <h3>Legal</h3>
                <ul class="footer-links">
                    <li><a href="#">Privacy Policy</a></li>
                    <li><a href="#">Terms of Service</a></li>
                    <li><a href="#">Cookie Policy</a></li>
                    <li><a href="#">GDPR</a></li>
                </ul>
            </div>
        </div>
        <div class="footer-bottom">
            <p>&copy; 2025 AI Vision Search. All rights reserved. Powered by ResNet50.</p>
        </div>
    </footer>

    <script>
        let selectedFile = null;
        
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const previewSection = document.getElementById('previewSection');
        const previewImg = document.getElementById('previewImg');
        const removeBtn = document.getElementById('removeBtn');
        const queryInput = document.getElementById('queryInput');
        const searchBtn = document.getElementById('searchBtn');
        const loadingSection = document.getElementById('loadingSection');
        const resultsSection = document.getElementById('resultsSection');
        const resultsGrid = document.getElementById('resultsGrid');
        const queryText = document.getElementById('queryText');
        const totalResults = document.getElementById('totalResults');
        const processingTime = document.getElementById('processingTime');
        const errorMessage = document.getElementById('errorMessage');
        
        uploadArea.addEventListener('click', () => fileInput.click());
        fileInput.addEventListener('change', handleFileSelect);
        
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                fileInput.files = files;
                handleFileSelect();
            }
        });
        
        removeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            selectedFile = null;
            previewSection.style.display = 'none';
            fileInput.value = '';
            hideError();
        });
        
        searchBtn.addEventListener('click', performSearch);
        
        function handleFileSelect() {
            const file = fileInput.files[0];
            if (!file) return;
            
            const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/gif', 'image/webp'];
            if (!validTypes.includes(file.type)) {
                showError('Please upload a valid image file (JPG, PNG, GIF, or WebP)');
                return;
            }
            
            if (file.size > 16 * 1024 * 1024) {
                showError('File size must be less than 16MB');
                return;
            }
            
            selectedFile = file;
            const reader = new FileReader();
            reader.onload = (e) => {
                previewImg.src = e.target.result;
                previewSection.style.display = 'block';
                hideError();
            };
            reader.readAsDataURL(file);
        }
        
        async function performSearch() {
            if (!selectedFile) {
                showError('Please select an image first');
                return;
            }
            
            const formData = new FormData();
            formData.append('image', selectedFile);
            
            const query = queryInput.value.trim();
            if (query) {
                formData.append('query', query);
            }
            
            loadingSection.style.display = 'block';
            resultsSection.style.display = 'none';
            searchBtn.disabled = true;
            hideError();
            
            try {
                const response = await fetch('/api/search', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (data.success) {
                    displayResults(data);
                } else {
                    showError(data.error || 'Search failed. Please try again.');
                }
            } catch (error) {
                showError('Network error. Please check your connection and try again.');
                console.error('Search error:', error);
            } finally {
                loadingSection.style.display = 'none';
                searchBtn.disabled = false;
            }
        }
        
        function displayResults(data) {
            queryText.textContent = data.query;
            totalResults.textContent = data.total_results;
            processingTime.textContent = data.processing_time;
            
            resultsGrid.innerHTML = '';
            
            data.results.forEach(result => {
                const card = document.createElement('div');
                card.className = 'result-card';
                card.onclick = () => window.open(result.url, '_blank');
                
                const percentage = (result.similarity_score * 100).toFixed(1);
                
                card.innerHTML = `
                    <div class="rank-badge">#${result.rank}</div>
                    <div class="similarity-badge">${percentage}%</div>
                    <img class="result-image" src="${result.thumbnail}" alt="Similar image ${result.rank}" loading="lazy">
                    <div class="result-info">
                        <div class="source-info">
                            <span class="source-badge source-${result.source}">${result.source}</span>
                            <a href="${result.url}" class="view-link" target="_blank" onclick="event.stopPropagation()">View →</a>
                        </div>
                    </div>
                `;
                
                resultsGrid.appendChild(card);
            });
            
            resultsSection.style.display = 'block';
            resultsSection.scrollIntoView({ behavior: 'smooth' });
        }
        
        function showError(message) {
            errorMessage.textContent = message;
            errorMessage.style.display = 'block';
        }
        
        function hideError() {
            errorMessage.style.display = 'none';
        }
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    """Render the main web interface"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': 'ResNet50',
        'version': '1.0.0'
    })


@app.route('/api/search', methods=['POST'])
def api_search():
    """Main API endpoint for image similarity search"""
    try:
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No image file provided'
            }), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No image file selected'
            }), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': 'Invalid file type. Allowed: JPG, JPEG, PNG, GIF, WebP'
            }), 400
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        query = request.form.get('query', '').strip()
        
        result = search_similar_images(filepath, query)
        
        try:
            os.remove(filepath)
        except Exception as e:
            logger.warning(f"⚠️ Failed to remove uploaded file: {str(e)}")
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 500
            
    except Exception as e:
        logger.error(f"❌ API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500


def print_startup_banner():
    """Print ASCII art banner and startup information"""
    banner = """
    ╔════════════════════════════════════════════════════════════╗
    ║                                                            ║
    ║     🔍  IMAGE SIMILARITY SEARCH  🔍                        ║
    ║                                                            ║
    ║     Powered by ResNet50 Deep Learning                     ║
    ║                                                            ║
    ╚════════════════════════════════════════════════════════════╝
    """
    print(banner)
    print("\n✨ Available Endpoints:")
    print("   • GET  /          - Web interface")
    print("   • POST /api/search - Search similar images")
    print("   • GET  /health     - Health check")
    
    print("\n🌐 Web Interface:")
    print("   Open your browser and visit: http://localhost:5000")
    print("\n" + "="*60 + "\n")


if __name__ == '__main__':
    print_startup_banner()
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        threaded=True
    )