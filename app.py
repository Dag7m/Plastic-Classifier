import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Cache the model to avoid reloading
@st.cache_resource
def load_model():
    try:
        model_path = "plastic_classifier.h5"
        if not os.path.exists(model_path):
            st.error(f"Model file not found at {model_path}")
            return None
        model = tf.keras.models.load_model(model_path, compile=False)
        st.write("Model loaded successfully")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Initialize model and class names
model = load_model()
class_names = ['HDPE', 'LDPA', 'PET', 'PP']

# UI: Title and description
st.title("Plastic Classifier")
st.markdown("Upload a plastic image to classify it into HDPE, LDPA, PET, or PP.")

# File uploader
uploaded_file = st.file_uploader("Upload or replace an image", type=["jpg", "jpeg", "png"])

# Show thumbnail and confirmation message immediately after upload
if uploaded_file:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.success("Image uploaded successfully!")
        st.image(image, caption="Image Preview", use_column_width=False, width=200)
    except Exception as e:
        st.error(f"Failed to load image: {e}")

# Classify button
classify_disabled = uploaded_file is None
if st.button("🔍 Classify", disabled=classify_disabled):
    if uploaded_file and model:
        try:
            # Process image
            image = Image.open(uploaded_file).convert("RGB")  # Reload image for prediction
            image_resized = image.resize((256, 256))
            image_array = np.array(image_resized) / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            # Make prediction
            predictions = model.predict(image_array)[0]
            pred_dict = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}

            # Display results
            st.subheader("📊 Prediction Probabilities")
            st.bar_chart(pred_dict)

            predicted_class = class_names[np.argmax(predictions)]
            st.success(f"Predicted: **{predicted_class}**")
        except Exception as e:
            st.error(f"Prediction error: {e}")
    elif not model:
        st.error("Model not loaded. Please check the model file.")