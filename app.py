import os
import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

# Ensure upload folder exists
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.title("Plastic Classifier")

# File uploader with safer handling
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)

    # Save uploaded image manually
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("Image uploaded successfully!")

    # Load and process the image
    image = Image.open(file_path).convert("RGB")
    st.image(image, caption="Preview", width=200)

    # Model prediction
    model = tf.keras.models.load_model("model.h5", compile=False)
    class_names = ['HDPE', 'LDPA', 'PET', 'PP']

    image = image.resize((256, 256))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]
    pred_dict = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}

    st.subheader("Prediction")
    st.bar_chart(pred_dict)
    st.success(f"Most likely: **{class_names[np.argmax(predictions)]}**")
else:
    st.info("📁 Please upload a JPG or PNG image")
