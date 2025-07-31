import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("plastic_classifier.h5", compile=False)
class_names = ['HDPE', 'LDPA', 'PET', 'PP']

# Title and description
st.title("Plastic Classifier")
st.write("Upload a plastic image to classify it into HDPE, LDPA, PET, or PP.")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    image_resized = image.resize((256, 256))
    image_array = np.array(image_resized) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    predictions = model.predict(image_array)[0]
    pred_dict = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}

    # Output
    st.subheader("Prediction Probabilities")
    st.bar_chart(pred_dict)

    st.success(f"Predicted: {class_names[np.argmax(predictions)]}")
