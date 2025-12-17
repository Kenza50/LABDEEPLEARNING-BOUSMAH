"""
Fruit Classification API - SINGLE MODEL VERSION
"""

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import logging
from werkzeug.utils import secure_filename
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
IMG_SIZE = 224

CLASS_NAMES = [
    'fresh_peaches', 'fresh_pomegranates', 'fresh_strawberries',
    'rotten_peaches', 'rotten_pomegranates', 'rotten_strawberries'
]

# CRITICAL: Load ONLY the best model
MODEL_FILENAME = 'best_fruit_model.keras'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Prefer model next to this script, but also allow running from a different CWD
script_path = os.path.join(BASE_DIR, MODEL_FILENAME)
cwd_path = os.path.join(os.getcwd(), MODEL_FILENAME)

# Resolve model path to use
if os.path.exists(script_path):
    MODEL_PATH = script_path
elif os.path.exists(cwd_path):
    MODEL_PATH = cwd_path
else:
    # Default to script path (most common expectation) — will show as missing if not present
    MODEL_PATH = script_path

model = None
model_load_error = None

try:
    logger.info(f"Looking for model at: {MODEL_PATH} (exists: {os.path.exists(MODEL_PATH)})")
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        logger.info(f"✓ Model loaded: {MODEL_PATH}")
        try:
            logger.info(f"  Input shape: {model.input_shape}")
            logger.info(f"  Output shape: {model.output_shape}")
        except Exception:
            # Some TF model wrappers may not expose these attributes cleanly
            logger.debug("Could not read model input/output shapes")
    else:
        logger.error(f"✗ Model file not found: {MODEL_PATH}")
        logger.error("  Please train the model first using the notebook!")
except Exception as e:
    model_load_error = str(e)
    logger.exception(f"✗ Failed to load model: {model_load_error}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        image_array = np.array(image, dtype=np.float32)
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
        image_array = np.expand_dims(image_array, axis=0)
        return image_array
    except Exception as e:
        raise ValueError(f"Invalid image: {str(e)}")

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'name': 'Fruit Classification API',
        'version': '3.0',
        'model_loaded': model is not None,
        'model_file': MODEL_PATH if model else 'NOT LOADED',
        'model_load_error': model_load_error,
        'status': 'Ready' if model else 'Not Ready - Train model first',
        'endpoints': {
            'GET /': 'API info',
            'GET /health': 'Health check',
            'POST /predict': 'Classify fruit image',
            'GET /classes': 'List classes'
        }
    }), 200

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy' if model else 'unhealthy',
        'model_loaded': model is not None,
        'model_file': MODEL_PATH,
        'model_load_error': model_load_error,
        'tensorflow': tf.__version__,
        'timestamp': datetime.now().isoformat()
    }), 200 if model else 503

@app.route('/classes', methods=['GET'])
def get_classes():
    return jsonify({'classes': CLASS_NAMES, 'total': len(CLASS_NAMES)}), 200

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({
                'error': 'Model not loaded',
                'message': 'Train the model first using the Jupyter notebook'
            }), 503
        
        if 'image' not in request.files and 'file' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files.get('image') or request.files.get('file')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type', 'allowed': list(ALLOWED_EXTENSIONS)}), 400
        
        filename = secure_filename(file.filename)
        logger.info(f"Predicting: {filename}")
        
        image_bytes = file.read()
        if len(image_bytes) == 0:
            return jsonify({'error': 'Empty file'}), 400
        
        processed_image = preprocess_image(image_bytes)
        predictions = model.predict(processed_image, verbose=0)
        
        predicted_idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = float(predictions[0][predicted_idx])
        
        probabilities = {cls: float(prob) for cls, prob in zip(CLASS_NAMES, predictions[0])}
        sorted_probs = dict(sorted(probabilities.items(), key=lambda x: x[1], reverse=True))
        
        logger.info(f"Result: {predicted_class} ({confidence:.4f})")
        
        warning = "Low confidence - verify image quality" if confidence < 0.7 else None
        
        return jsonify({
            'result': predicted_class,
            'confidence': round(confidence, 4),
            'probabilities': sorted_probs,
            'warning': warning,
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except ValueError as ve:
        return jsonify({'error': str(ve)}), 400
    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Internal error', 'message': str(e)}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large', 'max_size': '16MB'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🍓 Fruit Classification API v3.0")
    print("="*60)
    
    if model:
        print(f"✓ Status: READY")
        print(f"✓ Model: {MODEL_PATH}")
    else:
        print(f"✗ Status: NOT READY")
        print(f"✗ Model file missing: {MODEL_PATH}")
        if model_load_error:
            print(f"✗ Model load error: {model_load_error}")
        print("\n⚠ ACTION REQUIRED:")
        print("  1. Run the Jupyter notebook to train the model")
        print("  2. Ensure 'best_fruit_model.keras' is created")
        print("  3. Restart this API server")
    
    print(f"\nTensorFlow: {tf.__version__}")
    print(f"Image Size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"Classes: {len(CLASS_NAMES)}")
    print("\nServer: http://0.0.0.0:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
