import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os

# Page config
st.set_page_config(page_title="Deep Learning Lab 1", layout="wide")

st.title("Deep Learning Lab 1: ANN, CNN, LSTM, RNN")

# Sidebar for navigation
model_type = st.sidebar.selectbox(
    "Select Model",
    ("ANN (Fashion MNIST)", "CNN (Fruits)", "LSTM (Stock Price)", "RNN (Stock Price)")
)

# Helper function to load models
@st.cache_resource
def load_model(model_path):
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

# Define paths relative to this file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

if model_type == "ANN (Fashion MNIST)":
    st.header("ANN - Fashion MNIST Classification")
    
    model_path = os.path.join(MODELS_DIR, 'ann_model.keras')
    model = load_model(model_path)
    
    if model:
        st.success("Model loaded successfully!")
        
        uploaded_file = st.file_uploader("Choose a grayscale image (28x28)", type=["jpg", "png", "jpeg"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('L')
            image = image.resize((28, 28))
            st.image(image, caption='Uploaded Image', width=150)
            
            # Preprocess
            img_array = np.array(image) / 255.0
            img_array = img_array.reshape(1, 28, 28) # Flatten happens inside model
            
            if st.button("Predict"):
                prediction = model.predict(img_array)
                class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
                predicted_class = class_names[np.argmax(prediction)]
                confidence = np.max(prediction)
                
                st.write(f"### Prediction: **{predicted_class}**")
                st.write(f"Confidence: {confidence:.2f}")
                
                # Plot probabilities
                fig, ax = plt.subplots()
                ax.bar(class_names, prediction[0])
                plt.xticks(rotation=45)
                st.pyplot(fig)
    else:
        st.error(f"Model not found at {model_path}. Please train the model first.")

elif model_type == "CNN (Fruits)":
    st.header("CNN - Fruits Classification")
    
    model_path = os.path.join(MODELS_DIR, 'cnn_model.keras')
    model = load_model(model_path)
    
    if model:
        st.success("Model loaded successfully!")
        
        uploaded_file = st.file_uploader("Choose a fruit image", type=["jpg", "png", "jpeg"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            image = image.resize((224, 224))
            st.image(image, caption='Uploaded Image', width=200)
            
            # Preprocess
            img_array = np.array(image)
            img_array = tf.expand_dims(img_array, 0) # Create a batch
            
            if st.button("Predict"):
                prediction = model.predict(img_array)
                score = tf.nn.softmax(prediction[0])
                
                # Load class names
                import json
                class_names_path = os.path.join(MODELS_DIR, 'class_names.json')
                if os.path.exists(class_names_path):
                    with open(class_names_path, 'r') as f:
                        class_names = json.load(f)
                    
                    predicted_class = class_names[np.argmax(score)]
                    confidence = 100 * np.max(score)
                    
                    st.write(f"### Prediction: **{predicted_class}**")
                    st.write(f"Confidence: {confidence:.2f}%")
                else:
                    st.warning("Class names file not found. Showing raw output index.")
                    st.write(f"Predicted Class Index: {np.argmax(score)}")
    else:
        st.error(f"Model not found at {model_path}. Please train the model first.")

elif model_type in ["LSTM (Stock Price)", "RNN (Stock Price)"]:
    st.header(f"{model_type} - Stock Price Prediction")
    
    filename = 'lstm_model.keras' if "LSTM" in model_type else 'rnn_model.keras'
    model_path = os.path.join(MODELS_DIR, filename)
    model = load_model(model_path)
    
    if model:
        st.success("Model loaded successfully!")
        
        st.write("Enter last 60 days of stock prices (comma separated) or generate random data for demo.")
        
        input_data = st.text_area("Input Data (60 comma-separated values)", height=100)
        
        if st.button("Generate Random Data"):
            # Generate dummy data for demo (Random Walk approx 200-300 range)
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
                    # Use dummy data if empty
                    data = np.random.rand(60).tolist()
                
                if len(data) != 60:
                    st.error(f"Expected 60 values, got {len(data)}")
                else:
                    # Load scaler
                    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
                    if os.path.exists(scaler_path):
                        sc = joblib.load(scaler_path)
                        
                        # Preprocess
                        data_array = np.array(data).reshape(-1, 1)
                        # Note: In real app, we should transform using the same scaler fitted on training data
                        # But here we just assume input is already in similar scale or we re-scale?
                        # The model expects scaled input (0-1).
                        # If user inputs raw prices, we need to scale them.
                        # But the scaler was fitted on the whole training set.
                        # For this demo, let's assume user inputs raw prices and we transform them.
                        
                        inputs = sc.transform(data_array)
                        inputs = np.reshape(inputs, (1, 60, 1))
                        
                        prediction = model.predict(inputs)
                        predicted_price = sc.inverse_transform(prediction)
                        
                        st.write(f"### Predicted Next Day Price: **{predicted_price[0][0]:.2f}**")
                        
                        # Plot
                        fig, ax = plt.subplots()
                        ax.plot(range(60), data, label='History')
                        ax.plot(60, predicted_price[0][0], 'ro', label='Prediction')
                        ax.legend()
                        st.pyplot(fig)
                    else:
                        st.error("Scaler not found. Cannot inverse transform prediction.")
            except ValueError:
                st.error("Invalid input. Please ensure all values are numbers.")
    else:
        st.error(f"Model not found at {model_path}. Please train the model first.")
