import base64
import streamlit as st
from PIL import Image
import numpy as np


def set_background(image_file):
    """
    Sets the background of a Streamlit app to an image specified by the given image file.
    """
    with open(image_file, "rb") as f:
        img_data = f.read()
    b64_encoded = base64.b64encode(img_data).decode()
    style = f"""
        <style>
        .stApp {{
            background-image: url(data:image/png;base64,{b64_encoded});
            background-size: cover;
        }}
        </style>
    """
    st.markdown(style, unsafe_allow_html=True)


def classify(image, model, class_names):
    """
    Classifies a chest X-ray image using the trained model.
    
    CRITICAL: This preprocessing MUST match the training preprocessing exactly!
    
    Parameters:
        image (PIL.Image.Image): Input chest X-ray image
        model (tensorflow.keras.Model): Trained pneumonia classification model
        class_names (list): List of class names ['NORMAL', 'PNEUMONIA']
    
    Returns:
        tuple: (predicted_class_name, confidence_score)
    """
    # FIX 1: Resize to 150x150 (same as training, not 144x144)
    image = image.resize((150, 150), Image.Resampling.LANCZOS)
    
    # FIX 2: Convert to RGB array
    image_array = np.array(image)
    
    # Ensure it's RGB (3 channels)
    if image_array.shape[-1] != 3:
        # Convert grayscale to RGB if needed
        image_array = np.stack([image_array] * 3, axis=-1)
    
    # FIX 3: Normalize to [0, 1] range (same as training: rescale=1./255)
    normalized_image_array = image_array.astype(np.float32) / 255.0
    
    # FIX 4: Add batch dimension (model expects batch)
    data = np.expand_dims(normalized_image_array, axis=0)
    
    # Make prediction
    prediction = model.predict(data, verbose=0)  # verbose=0 to suppress output
    
    prediction_value = prediction[0][0]
    
    # FIX 5: Correct interpretation based on class indices
    # Class 0 = NORMAL, Class 1 = PNEUMONIA
    # Model outputs probability of class 1 (PNEUMONIA)
    if prediction_value > 0.5:
        index = 1  # PNEUMONIA
        confidence_score = prediction_value
    else:
        index = 0  # NORMAL
        confidence_score = 1 - prediction_value
    
    class_name = class_names[index]
    
    return class_name, confidence_score