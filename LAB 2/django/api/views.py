from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from PIL import Image
import numpy as np
import io
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import json

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAB1_MODELS_DIR = os.path.join(os.path.dirname(BASE_DIR), 'LAB 1', 'models')
PNEUMONIA_MODEL_PATH = os.path.join(BASE_DIR, 'streamlit', 'model', 'pneumonia_classifier.h5')
PNEUMONIA_LABELS_PATH = os.path.join(BASE_DIR, 'streamlit', 'model', 'labels.txt')

# Load models
models = {}
scalers = {}
class_names = {}

def load_resources():
    # Debug prints
    print(f"DEBUG: BASE_DIR = {BASE_DIR}")
    print(f"DEBUG: LAB1_MODELS_DIR = {LAB1_MODELS_DIR}")
    
    # 1. Pneumonia (Lab 2)
    print(f"DEBUG: Checking Pneumonia at {PNEUMONIA_MODEL_PATH}")
    try:
        models['pneumonia'] = load_model(PNEUMONIA_MODEL_PATH)
        with open(PNEUMONIA_LABELS_PATH, 'r') as f:
            class_names['pneumonia'] = [line.strip().split(' ')[1] for line in f.readlines()]
        print("DEBUG: Pneumonia loaded successfully")
    except Exception as e:
        print(f"DEBUG: Pneumonia model error: {e}")

    # 2. ANN (Lab 1)
    ann_path = os.path.join(LAB1_MODELS_DIR, 'ann_model.keras')
    print(f"DEBUG: Checking ANN at {ann_path}")
    if os.path.exists(ann_path):
        models['ann'] = tf.keras.models.load_model(ann_path)
        print("DEBUG: ANN loaded")
    else:
        print("DEBUG: ANN not found")

    # 3. CNN Fruits (Lab 1)
    cnn_path = os.path.join(LAB1_MODELS_DIR, 'cnn_model.keras')
    print(f"DEBUG: Checking CNN Fruits at {cnn_path}")
    if os.path.exists(cnn_path):
        models['cnn_fruits'] = tf.keras.models.load_model(cnn_path)
        print("DEBUG: CNN Fruits loaded")
        cn_path = os.path.join(LAB1_MODELS_DIR, 'class_names.json')
        if os.path.exists(cn_path):
            with open(cn_path, 'r') as f:
                class_names['cnn_fruits'] = json.load(f)
    else:
        print("DEBUG: CNN Fruits not found")

    # 4. LSTM/RNN (Lab 1)
    lstm_path = os.path.join(LAB1_MODELS_DIR, 'lstm_model.keras')
    print(f"DEBUG: Checking LSTM at {lstm_path}")
    if os.path.exists(lstm_path):
        models['lstm'] = tf.keras.models.load_model(lstm_path)
        print("DEBUG: LSTM loaded")
        
    rnn_path = os.path.join(LAB1_MODELS_DIR, 'rnn_model.keras')
    print(f"DEBUG: Checking RNN at {rnn_path}")
    if os.path.exists(rnn_path):
        models['rnn'] = tf.keras.models.load_model(rnn_path)
        print("DEBUG: RNN loaded")
    
    # Scaler
    scaler_path = os.path.join(LAB1_MODELS_DIR, 'scaler.pkl')
    print(f"DEBUG: Checking Scaler at {scaler_path}")
    if os.path.exists(scaler_path):
        scalers['stock'] = joblib.load(scaler_path)
        print("DEBUG: Scaler loaded")

load_resources()

def index_view(request):
    return render(request, 'api/index.html')

# --- Pneumonia ---
@csrf_exempt
def pneumonia_view(request):
    context = {}
    if request.method == 'POST':
        if 'pneumonia' not in models:
            context['error'] = "Pneumonia model not loaded"
        elif 'file' in request.FILES:
            try:
                file = request.FILES['file']
                image = Image.open(file).convert('RGB')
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
                    
                context['result'] = class_names['pneumonia'][index]
                context['confidence'] = f"{conf * 100:.2f}%"
            except Exception as e:
                context['error'] = str(e)
                
    return render(request, 'api/pneumonia.html', context)

# --- ANN ---
@csrf_exempt
def ann_view(request):
    context = {}
    if request.method == 'POST':
        if 'ann' not in models:
            context['error'] = "ANN model not loaded"
        elif 'file' in request.FILES:
            try:
                file = request.FILES['file']
                image = Image.open(file).convert('L')
                image = image.resize((28, 28))
                img_array = np.array(image) / 255.0
                img_array = img_array.reshape(1, 28, 28)
                
                prediction = models['ann'].predict(img_array)
                classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
                predicted_class = classes[np.argmax(prediction)]
                
                context['result'] = predicted_class
                context['confidence'] = f"{float(np.max(prediction))*100:.2f}%"
            except Exception as e:
                context['error'] = str(e)
                
    return render(request, 'api/ann.html', context)

# --- CNN Fruits ---
@csrf_exempt
def cnn_view(request):
    context = {}
    if request.method == 'POST':
        if 'cnn_fruits' not in models:
            context['error'] = "CNN Fruits model not loaded"
        elif 'file' in request.FILES:
            try:
                file = request.FILES['file']
                image = Image.open(file)
                image = image.resize((224, 224))
                img_array = np.array(image)
                img_array = tf.expand_dims(img_array, 0)
                
                prediction = models['cnn_fruits'].predict(img_array)
                score = tf.nn.softmax(prediction[0])
                
                if 'cnn_fruits' in class_names:
                    pred_class = class_names['cnn_fruits'][np.argmax(score)]
                else:
                    pred_class = str(np.argmax(score))
                    
                context['result'] = pred_class
                context['confidence'] = f"{float(np.max(score))*100:.2f}%"
            except Exception as e:
                context['error'] = str(e)

    return render(request, 'api/cnn.html', context)

# --- LSTM ---
@csrf_exempt
def lstm_view(request):
    context = {'title': 'LSTM'}
    if request.method == 'POST':
        input_str = request.POST.get('data')
        context['input_data'] = input_str
        
        if 'lstm' not in models or 'stock' not in scalers:
            context['error'] = "LSTM model or scaler not loaded"
        else:
            try:
                data = [float(x.strip()) for x in input_str.split(',')]
                if len(data) != 60:
                    context['error'] = f"Expected 60 values, got {len(data)}"
                else:
                    data_array = np.array(data).reshape(-1, 1)
                    inputs = scalers['stock'].transform(data_array)
                    inputs = np.reshape(inputs, (1, 60, 1))
                    
                    prediction = models['lstm'].predict(inputs)
                    price = scalers['stock'].inverse_transform(prediction)
                    
                    context['result'] = f"{float(price[0][0]):.2f}"
            except Exception as e:
                context['error'] = str(e)

    return render(request, 'api/stock.html', context)

# --- RNN ---
@csrf_exempt
def rnn_view(request):
    context = {'title': 'RNN'}
    if request.method == 'POST':
        input_str = request.POST.get('data')
        context['input_data'] = input_str
        
        if 'rnn' not in models or 'stock' not in scalers:
            context['error'] = "RNN model or scaler not loaded"
        else:
            try:
                data = [float(x.strip()) for x in input_str.split(',')]
                if len(data) != 60:
                    context['error'] = f"Expected 60 values, got {len(data)}"
                else:
                    data_array = np.array(data).reshape(-1, 1)
                    inputs = scalers['stock'].transform(data_array)
                    inputs = np.reshape(inputs, (1, 60, 1))
                    
                    prediction = models['rnn'].predict(inputs)
                    price = scalers['stock'].inverse_transform(prediction)
                    
                    context['result'] = f"{float(price[0][0]):.2f}"
            except Exception as e:
                context['error'] = str(e)

    return render(request, 'api/stock.html', context)
