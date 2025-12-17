from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import joblib
import json

app = FastAPI(title="Deep Learning Lab 1 API", description="API for ANN, CNN, LSTM, and RNN models")

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Load models (lazy loading recommended for production, but loading here for simplicity)
models = {}
scalers = {}
class_names = {}

def load_models():
    # ANN
    ann_path = os.path.join(MODELS_DIR, 'ann_model.keras')
    if os.path.exists(ann_path):
        models['ann'] = tf.keras.models.load_model(ann_path)
    
    # CNN
    cnn_path = os.path.join(MODELS_DIR, 'cnn_model.keras')
    if os.path.exists(cnn_path):
        models['cnn'] = tf.keras.models.load_model(cnn_path)
        
        # Load class names
        cn_path = os.path.join(MODELS_DIR, 'class_names.json')
        if os.path.exists(cn_path):
            with open(cn_path, 'r') as f:
                class_names['cnn'] = json.load(f)

    # LSTM
    lstm_path = os.path.join(MODELS_DIR, 'lstm_model.keras')
    if os.path.exists(lstm_path):
        models['lstm'] = tf.keras.models.load_model(lstm_path)

    # RNN
    rnn_path = os.path.join(MODELS_DIR, 'rnn_model.keras')
    if os.path.exists(rnn_path):
        models['rnn'] = tf.keras.models.load_model(rnn_path)
    
    # Scaler
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    if os.path.exists(scaler_path):
        scalers['stock'] = joblib.load(scaler_path)

load_models()

@app.get("/")
def read_root():
    return {"message": "Welcome to Deep Learning Lab 1 API"}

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

@app.post("/predict/cnn")
async def predict_cnn(file: UploadFile = File(...)):
    if 'cnn' not in models:
        raise HTTPException(status_code=503, detail="CNN model not loaded")
    
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    image = image.resize((224, 224))
    img_array = np.array(image)
    img_array = tf.expand_dims(img_array, 0)
    
    prediction = models['cnn'].predict(img_array)
    score = tf.nn.softmax(prediction[0])
    
    if 'cnn' in class_names:
        predicted_class = class_names['cnn'][np.argmax(score)]
    else:
        predicted_class = str(np.argmax(score))
        
    confidence = float(np.max(score))
    
    return {"class": predicted_class, "confidence": confidence}

class StockInput(BaseModel):
    data: list[float]

@app.post("/predict/lstm")
def predict_lstm(input_data: StockInput):
    if 'lstm' not in models or 'stock' not in scalers:
        raise HTTPException(status_code=503, detail="LSTM model or scaler not loaded")
    
    if len(input_data.data) != 60:
        raise HTTPException(status_code=400, detail="Input must contain exactly 60 values")
        
    data_array = np.array(input_data.data).reshape(-1, 1)
    inputs = scalers['stock'].transform(data_array)
    inputs = np.reshape(inputs, (1, 60, 1))
    
    prediction = models['lstm'].predict(inputs)
    predicted_price = scalers['stock'].inverse_transform(prediction)
    
    return {"predicted_price": float(predicted_price[0][0])}

@app.post("/predict/rnn")
def predict_rnn(input_data: StockInput):
    if 'rnn' not in models or 'stock' not in scalers:
        raise HTTPException(status_code=503, detail="RNN model or scaler not loaded")
    
    if len(input_data.data) != 60:
        raise HTTPException(status_code=400, detail="Input must contain exactly 60 values")
        
    data_array = np.array(input_data.data).reshape(-1, 1)
    inputs = scalers['stock'].transform(data_array)
    inputs = np.reshape(inputs, (1, 60, 1))
    
    prediction = models['rnn'].predict(inputs)
    predicted_price = scalers['stock'].inverse_transform(prediction)
    
    return {"predicted_price": float(predicted_price[0][0])}
