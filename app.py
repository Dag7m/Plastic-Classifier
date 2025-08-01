import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the model once and cache it
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plastic_classifier.h5", compile=False)

model = load_model()
class_names = ['HDPE', 'LDPA', 'PET', 'PP']

# UI: Title and description
st.title("Plastic Classifier")
st.markdown("Upload a plastic image to classify it into HDPE, LDPA, PET, or PP.")

# Upload image with label changing from "Browse" to "Replace file"
uploaded_file = st.file_uploader(label = "Upload or replace an image", type=["jpg", "jpeg", "png"])

# Always show the button — enable it only if file is uploaded
# classify_disabled = uploaded_file is None
clicked = st.button("Classify")

# Show thumbnail immediately after upload
if uploaded_file:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.write("now something is here.")
        st.image(image, caption="Image Preview", use_column_width=False, width=200)
    except Exception as e:
        st.write(f"Failed to load image: {e}")

if clicked and not uploaded_file:
    st.write("You clicked the button.")

# Predict if button is clicked and file is uploaded
if uploaded_file and clicked:
    try:
        image_resized = image.resize((256, 256))
        image_array = np.array(image_resized) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        st.write("")
        predictions = model.predict(image_array)[0]
        pred_dict = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}

        st.subheader("Prediction Probabilities")
        st.bar_chart(pred_dict)

        st.success(f"Predicted: **{class_names[np.argmax(predictions)]}**")
    except Exception as e:
        st.error(f"Prediction error: {e}")
