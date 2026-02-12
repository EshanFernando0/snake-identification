import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables
model = None
class_labels = None
model_loading = False

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model_and_labels():
    """Load trained model and species labels - LAZY LOADING"""
    global model, class_labels, model_loading
    
    # If already loaded, return immediately
    if model is not None:
        return True
    
    # Prevent multiple simultaneous loads
    if model_loading:
        return False
    
    model_loading = True
    
    try:
        model_path = 'snake_model.h5'
        logger.info(f"⏳ Loading model from {model_path}... (this may take 1-2 minutes)")
        
        # Load with compile=False for faster loading
        model = tf.keras.models.load_model(model_path, compile=False)
        
        # Recompile
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("✓ Model loaded successfully")
        
        # Load class labels
        labels_path = 'class_mapping.json'
        if os.path.exists(labels_path):
            with open(labels_path, 'r') as f:
                data = json.load(f)
                class_indices = data.get('class_indices', {})
                class_labels = {v: k for k, v in class_indices.items()}
                logger.info(f"✓ Loaded {len(class_labels)} species labels")
        else:
            logger.warning("⚠ Class mapping not found")
            class_labels = None
        
        model_loading = False
        return True
            
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        model_loading = False
        raise

def preprocess_image(img_path):
    """Prepare image for model prediction"""
    target_size = model.input_shape[1:3]
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = img_batch / 255.0
    return img_preprocessed

def predict_snake(img_path, top_k=3):
    """Run prediction and return top K results"""
    try:
        processed_img = preprocess_image(img_path)
        predictions = model.predict(processed_img, verbose=0)
        top_indices = np.argsort(predictions[0])[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            confidence = float(predictions[0][idx])
            
            if class_labels:
                species_name = class_labels.get(idx, f"Unknown_{idx}")
            else:
                species_name = f"Species_{idx}"
            
            results.append({
                'species': species_name,
                'confidence': round(confidence * 100, 2),
                'class_id': int(idx)
            })
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Prediction error: {e}")
        raise

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/', methods=['GET'])
def home():
    """API home"""
    return jsonify({
        'message': 'Snake Identification API',
        'version': '1.0',
        'model_loaded': model is not None,
        'endpoints': {
            'POST /predict': 'Upload snake image for identification',
            'GET /health': 'Check API health',
            'GET /species': 'List all available species'
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint with lazy loading"""
    try:
        # Load model on first request (lazy loading)
        if model is None:
            logger.info("🔄 First request detected - loading model...")
            if not load_model_and_labels():
                return jsonify({
                    'success': False,
                    'error': 'Model is currently loading, please try again in a moment'
                }), 503
        
        # Validate request
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No image file provided',
                'message': 'Please send image with field name "image"'
            }), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': 'Invalid file type',
                'message': 'Only JPG, JPEG, and PNG files are allowed'
            }), 400
        
        # Save file temporarily
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        logger.info(f"Processing image: {filename}")
        
        # Run prediction
        predictions = predict_snake(filepath)
        
        # Clean up
        os.remove(filepath)
        
        # Prepare response
        response = {
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'predictions': predictions,
            'top_prediction': {
                'species': predictions[0]['species'],
                'confidence': predictions[0]['confidence']
            }
        }
        
        logger.info(f"Prediction: {predictions[0]['species']} ({predictions[0]['confidence']}%)")
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"❌ Error in /predict: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Internal server error',
            'message': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'species_count': len(class_labels) if class_labels else 0,
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/species', methods=['GET'])
def list_species():
    """List all available species"""
    # Load model if not loaded yet
    if model is None:
        load_model_and_labels()
    
    if class_labels:
        species_list = [
            {
                'class_id': idx,
                'species_name': name
            }
            for idx, name in sorted(class_labels.items())
        ]
        return jsonify({
            'success': True,
            'count': len(species_list),
            'species': species_list
        }), 200
    else:
        return jsonify({
            'success': False,
            'error': 'Species mapping not available'
        }), 500

# Error handlers
@app.errorhandler(413)
def file_too_large(e):
    return jsonify({
        'success': False,
        'error': 'File too large',
        'message': 'Maximum file size is 16MB'
    }), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({
        'success': False,
        'error': 'Endpoint not found',
        'message': 'Available endpoints: /, /predict, /health, /species'
    }), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500

if __name__ == '__main__':
    # DON'T load model on startup - use lazy loading instead
    logger.info("🚀 Starting Flask app (model will load on first request)")
    
    port = int(os.environ.get('PORT', 8000))
    app.run(host='0.0.0.0', port=port, debug=False)