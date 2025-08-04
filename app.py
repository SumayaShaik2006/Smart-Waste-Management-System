import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
import os

# Load your trained model
model = load_model('waste_classification_model.h5')

# Class names (update if your classes are different)
class_names = ['Organic', 'Recyclable', 'Hazardous', 'General']  # Update as needed

# Set page config
st.set_page_config(page_title="Waste Classification App", layout="centered")

# Title
st.title("♻️  AI- Based Waste Classifier")
st.write("Upload an image of waste, and the model will predict the category.")

# Upload file
uploaded_file = st.file_uploader("Choose a waste image...", type=["jpg", "jpeg", "png"])

# Prediction function
def predict_image(img):
    img = img.resize((128, 128))
    img_array = img_to_array(img)
    img_array = img_array / 255.0  # Rescale
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions[0])
    confidence = round(100 * np.max(predictions[0]), 2)
    return class_names[class_idx], confidence

# Handle image and prediction
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    st.write("Classifying...")
    label, confidence = predict_image(image)
    
    st.success(f"Prediction: **{label}** ({confidence}%)")