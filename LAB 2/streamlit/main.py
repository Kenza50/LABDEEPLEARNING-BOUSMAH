# https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
import streamlit as st
import tensorflow as tf
from keras.models import load_model
from PIL import Image
import numpy as np
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import json

from util import classify, set_background

# Get the absolute path of the directory where this file is located
base_dir = os.path.dirname(os.path.abspath(__file__))
# Models from Lab 1 are two levels up and then in LAB 1/models
LAB1_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(base_dir)), 'LAB 1', 'models')
LAB2_MODELS_DIR = os.path.join(base_dir, 'model')

# Set background (optional)
bg_path = os.path.join(base_dir, 'bgs', 'bg5.png')
if os.path.exists(bg_path):
    set_background(bg_path)

# Set page config
st.set_page_config(
    page_title="Deep Learning Lab 2 (Consolidated)",
    page_icon="🧠",
    layout="wide"
)

st.title("Deep Learning Lab 2: Consolidated Models")
st.markdown("---")

# Sidebar for navigation
model_type = st.sidebar.selectbox(
    "Select Model",
    (
        "Pneumonia Detection (Lab 2)", 
        "ANN (Fashion MNIST - Lab 1)", 
        "CNN (Fruits - Lab 1)", 
        "LSTM (Stock Price - Lab 1)", 
        "RNN (Stock Price - Lab 1)"
    )
)

# Helper function to load models
@st.cache_resource
def load_lab1_model(filename):
    model_path = os.path.join(LAB1_MODELS_DIR, filename)
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

# ==========================================
# PNEUMONIA MODEL (LAB 2)
# ==========================================
if model_type == "Pneumonia Detection (Lab 2)":
    st.header('🫁 Pneumonia Classification')
    st.markdown("Upload a chest X-ray image to detect pneumonia")
    
    # Load classifier (cached)
    @st.cache_resource
    def load_pneumonia_model():
        model_path = os.path.join(LAB2_MODELS_DIR, 'pneumonia_classifier.h5')
        return load_model(model_path)

    @st.cache_data
    def load_class_names():
        labels_path = os.path.join(LAB2_MODELS_DIR, 'labels.txt')
        with open(labels_path, 'r') as f:
            return [line.strip().split(' ')[1] for line in f.readlines()]

    try:
        model = load_pneumonia_model()
        class_names = load_class_names()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

    file = st.file_uploader('Upload a chest X-ray image', type=['jpeg', 'jpg', 'png'])

    if file is not None:
        try:
            image = Image.open(file).convert('RGB')
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, use_container_width=True, caption="Uploaded X-Ray")
            
            with st.spinner('Analyzing X-ray...'):
                class_name, conf_score = classify(image, model, class_names)
            
            with col2:
                if class_name == "PNEUMONIA":
                    st.error(f"### 🔴 {class_name}")
                    st.warning("⚠️ High confidence pneumonia detection. Consult a doctor.")
                else:
                    st.success(f"### 🟢 {class_name}")
                    st.info("✅ Normal chest X-ray.")
                
                st.metric("Confidence", f"{conf_score*100:.2f}%")
                st.progress(conf_score)
                
        except Exception as e:
            st.error(f"Error: {e}")

# ==========================================
# ANN (LAB 1)
# ==========================================
elif model_type == "ANN (Fashion MNIST - Lab 1)":
    st.header("ANN - Fashion MNIST Classification")
    model = load_lab1_model('ann_model.keras')
    
    if model:
        st.success("Model loaded!")
        uploaded_file = st.file_uploader("Choose grayscale image (28x28)", type=["jpg", "png", "jpeg"])
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert('L')
            image = image.resize((28, 28))
            st.image(image, caption='Uploaded Image', width=150)
            
            if st.button("Predict"):
                img_array = np.array(image) / 255.0
                img_array = img_array.reshape(1, 28, 28)
                prediction = model.predict(img_array)
                classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
                pred_class = classes[np.argmax(prediction)]
                
                st.write(f"### Prediction: **{pred_class}**")
                st.bar_chart(pd.DataFrame(prediction[0], index=classes))

# ==========================================
# CNN (LAB 1)
# ==========================================
elif model_type == "CNN (Fruits - Lab 1)":
    st.header("CNN - Fruits Classification")
    model = load_lab1_model('cnn_model.keras')
    
    if model:
        st.success("Model loaded!")
        uploaded_file = st.file_uploader("Choose fruit image", type=["jpg", "png", "jpeg"])
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            image = image.resize((224, 224)) # Fix input size
            st.image(image, caption='Uploaded Image', width=200)
            
            if st.button("Predict"):
                img_array = np.array(image)
                img_array = tf.expand_dims(img_array, 0)
                prediction = model.predict(img_array)
                score = tf.nn.softmax(prediction[0])
                
                # Load labels
                class_names_path = os.path.join(LAB1_MODELS_DIR, 'class_names.json')
                if os.path.exists(class_names_path):
                    with open(class_names_path, 'r') as f:
                        class_names = json.load(f)
                    pred_class = class_names[np.argmax(score)]
                else:
                    pred_class = str(np.argmax(score))
                
                st.write(f"### Prediction: **{pred_class}**")
                st.write(f"Confidence: {100*np.max(score):.2f}%")

# ==========================================
# LSTM / RNN (LAB 1)
# ==========================================
elif "Stock Price" in model_type:
    st.header(f"{model_type} - Stock Prediction")
    filename = 'lstm_model.keras' if "LSTM" in model_type else 'rnn_model.keras'
    model = load_lab1_model(filename)
    
    if model:
        st.success("Model loaded!")
        
        input_data = st.text_area("Input Data (60 comma-separated values)", height=100)
        
        if st.button("Generate Random Data (Realistic)"):
            start_price = 230.0
            dummy_data = []
            for _ in range(60):
                change = (np.random.random() - 0.5) * 5
                start_price += change
                dummy_data.append(start_price)
            st.code(", ".join([f"{x:.2f}" for x in dummy_data]))
            
        if st.button("Predict"):
            try:
                if input_data:
                    data = [float(x.strip()) for x in input_data.split(',')]
                else:
                    st.error("Please enter data or generate random data")
                    st.stop()
                
                if len(data) != 60:
                    st.error(f"Expected 60 values, got {len(data)}")
                else:
                    scaler_path = os.path.join(LAB1_MODELS_DIR, 'scaler.pkl')
                    if os.path.exists(scaler_path):
                        sc = joblib.load(scaler_path)
                        data_array = np.array(data).reshape(-1, 1)
                        inputs = sc.transform(data_array)
                        inputs = np.reshape(inputs, (1, 60, 1))
                        
                        prediction = model.predict(inputs)
                        predicted_price = sc.inverse_transform(prediction)
                        
                        st.write(f"### Predicted Next Day Price: **{predicted_price[0][0]:.2f}**")
                        
                        fig, ax = plt.subplots()
                        ax.plot(range(60), data, label='History')
                        ax.plot(60, predicted_price[0][0], 'ro', label='Prediction')
                        ax.legend()
                        st.pyplot(fig)
                    else:
                        st.error("Scaler not found!")
            except ValueError:
                st.error("Invalid input")