from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import json
import joblib

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Load models
models = {}
scalers = {}
class_names_dict = {}

def load_all_models():
    # ANN
    ann_path = os.path.join(MODELS_DIR, 'ann_model.keras')
    if os.path.exists(ann_path):
        models['ann'] = tf.keras.models.load_model(ann_path)
    
    # CNN
    cnn_path = os.path.join(MODELS_DIR, 'cnn_model.keras')
    if os.path.exists(cnn_path):
        models['cnn'] = tf.keras.models.load_model(cnn_path)
        
        cn_path = os.path.join(MODELS_DIR, 'class_names.json')
        if os.path.exists(cn_path):
            with open(cn_path, 'r') as f:
                class_names_dict['cnn'] = json.load(f)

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

# Load models on module import
load_all_models()

def index_view(request):
    return render(request, 'api/index.html')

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
                confidence = f"{float(np.max(prediction))*100:.2f}%"
                
                context['result'] = predicted_class
                context['confidence'] = confidence
            except Exception as e:
                context['error'] = str(e)
                
    return render(request, 'api/ann.html', context)

@csrf_exempt
def cnn_view(request):
    context = {}
    if request.method == 'POST':
        if 'cnn' not in models:
            context['error'] = "CNN model not loaded"
        elif 'file' in request.FILES:
            try:
                file = request.FILES['file']
                image = Image.open(file)
                image = image.resize((224, 224))
                img_array = np.array(image)
                img_array = tf.expand_dims(img_array, 0)
                
                prediction = models['cnn'].predict(img_array)
                score = tf.nn.softmax(prediction[0])
                
                if 'cnn' in class_names_dict:
                    predicted_class = class_names_dict['cnn'][np.argmax(score)]
                else:
                    predicted_class = str(np.argmax(score))
                    
                confidence = f"{float(np.max(score))*100:.2f}%"
                
                context['result'] = predicted_class
                context['confidence'] = confidence
            except Exception as e:
                context['error'] = str(e)

    return render(request, 'api/cnn.html', context)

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
                    predicted_price = scalers['stock'].inverse_transform(prediction)
                    
                    context['result'] = f"{float(predicted_price[0][0]):.2f}"
            except Exception as e:
                context['error'] = str(e)

    return render(request, 'api/stock.html', context)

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
                    predicted_price = scalers['stock'].inverse_transform(prediction)
                    
                    context['result'] = f"{float(predicted_price[0][0]):.2f}"
            except Exception as e:
                context['error'] = str(e)

    return render(request, 'api/stock.html', context)
