from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from PIL import Image
import numpy as np
import io
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import json

app = FastAPI(title="Deep Learning Lab 2 API", description="Consolidated API: ANN, CNN-Fruits, LSTM, RNN, Pneumonia")

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB1_MODELS_DIR = os.path.join(os.path.dirname(BASE_DIR), 'LAB 1', 'models')
PNEUMONIA_MODEL_PATH = os.path.join(BASE_DIR, 'streamlit', 'model', 'pneumonia_classifier.h5')
PNEUMONIA_LABELS_PATH = os.path.join(BASE_DIR, 'streamlit', 'model', 'labels.txt')

# Load models
models = {}
scalers = {}
class_names = {}

def load_resources():
    # 1. Pneumonia (Lab 2)
    try:
        models['pneumonia'] = load_model(PNEUMONIA_MODEL_PATH)
        with open(PNEUMONIA_LABELS_PATH, 'r') as f:
            class_names['pneumonia'] = [line.strip().split(' ')[1] for line in f.readlines()]
    except Exception as e:
        print(f"Pneumonia model error: {e}")

    # 2. ANN (Lab 1)
    ann_path = os.path.join(LAB1_MODELS_DIR, 'ann_model.keras')
    if os.path.exists(ann_path):
        models['ann'] = tf.keras.models.load_model(ann_path)

    # 3. CNN Fruits (Lab 1)
    cnn_path = os.path.join(LAB1_MODELS_DIR, 'cnn_model.keras')
    if os.path.exists(cnn_path):
        models['cnn_fruits'] = tf.keras.models.load_model(cnn_path)
        cn_path = os.path.join(LAB1_MODELS_DIR, 'class_names.json')
        if os.path.exists(cn_path):
            with open(cn_path, 'r') as f:
                class_names['cnn_fruits'] = json.load(f)

    # 4. LSTM/RNN (Lab 1)
    lstm_path = os.path.join(LAB1_MODELS_DIR, 'lstm_model.keras')
    if os.path.exists(lstm_path):
        models['lstm'] = tf.keras.models.load_model(lstm_path)
        
    rnn_path = os.path.join(LAB1_MODELS_DIR, 'rnn_model.keras')
    if os.path.exists(rnn_path):
        models['rnn'] = tf.keras.models.load_model(rnn_path)
    
    # Scaler
    scaler_path = os.path.join(LAB1_MODELS_DIR, 'scaler.pkl')
    if os.path.exists(scaler_path):
        scalers['stock'] = joblib.load(scaler_path)

load_resources()

# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/")
def read_root():
    return {"message": "Consolidated Deep Learning API", "models_loaded": list(models.keys())}

# --- Pneumonia ---
@app.post("/predict/pneumonia")
async def predict_pneumonia(file: UploadFile = File(...)):
    if 'pneumonia' not in models:
        raise HTTPException(status_code=503, detail="Pneumonia model not loaded")
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        # Pneumonia model expects 150x150
        image = image.resize((150, 150), Image.Resampling.LANCZOS)
        
        image_array = np.array(image)
        normalized = image_array.astype(np.float32) / 255.0
        data = np.expand_dims(normalized, axis=0)
        
        prediction = models['pneumonia'].predict(data, verbose=0)
        val = prediction[0][0]
        
        if val > 0.5:
            index = 1 # PNEUMONIA
            conf = float(val)
        else:
            index = 0 # NORMAL
            conf = float(1 - val)
            
        return {
            "class": class_names['pneumonia'][index],
            "confidence": conf
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- ANN ---
@app.post("/predict/ann")
async def predict_ann(file: UploadFile = File(...)):
    if 'ann' not in models:
        raise HTTPException(status_code=503, detail="ANN model not loaded")
    
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('L')
    image = image.resize((28, 28))
    img_array = np.array(image) / 255.0
    img_array = img_array.reshape(1, 28, 28)
    
    prediction = models['ann'].predict(img_array)
    classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    predicted_class = classes[np.argmax(prediction)]
    confidence = float(np.max(prediction))
    return {"class": predicted_class, "confidence": confidence}

# --- CNN Fruits ---
@app.post("/predict/cnn")
async def predict_cnn(file: UploadFile = File(...)):
    if 'cnn_fruits' not in models:
        raise HTTPException(status_code=503, detail="CNN Fruits model not loaded")
    
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    image = image.resize((224, 224)) # Fixed size
    img_array = np.array(image)
    img_array = tf.expand_dims(img_array, 0)
    
    prediction = models['cnn_fruits'].predict(img_array)
    score = tf.nn.softmax(prediction[0])
    
    if 'cnn_fruits' in class_names:
        pred_class = class_names['cnn_fruits'][np.argmax(score)]
    else:
        pred_class = str(np.argmax(score))
        
    return {"class": pred_class, "confidence": float(np.max(score))}

# --- Stock ---
class StockInput(BaseModel):
    data: list[float]

@app.post("/predict/lstm")
def predict_lstm(input_data: StockInput):
    if 'lstm' not in models or 'stock' not in scalers:
        raise HTTPException(status_code=503, detail="LSTM/Scaler not loaded")
    
    if len(input_data.data) != 60:
        raise HTTPException(status_code=400, detail="Input must contain 60 values")
        
    data_array = np.array(input_data.data).reshape(-1, 1)
    inputs = scalers['stock'].transform(data_array)
    inputs = np.reshape(inputs, (1, 60, 1))
    
    prediction = models['lstm'].predict(inputs)
    price = scalers['stock'].inverse_transform(prediction)
    return {"predicted_price": float(price[0][0])}

@app.post("/predict/rnn")
def predict_rnn(input_data: StockInput):
    if 'rnn' not in models or 'stock' not in scalers:
        raise HTTPException(status_code=503, detail="RNN/Scaler not loaded")
    
    if len(input_data.data) != 60:
        raise HTTPException(status_code=400, detail="Input must contain 60 values")
        
    data_array = np.array(input_data.data).reshape(-1, 1)
    inputs = scalers['stock'].transform(data_array)
    inputs = np.reshape(inputs, (1, 60, 1))
    
    prediction = models['rnn'].predict(inputs)
    price = scalers['stock'].inverse_transform(prediction)
    return {"predicted_price": float(price[0][0])}
