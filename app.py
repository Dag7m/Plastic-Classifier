import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import os


# Load model
model = tf.keras.models.load_model("plastic_classifier.h5", compile=False)
class_names = ['HDPE', 'LDPA', 'PET', 'PP']

# Preprocess function
def preprocess(image):
    image = image.resize((256, 256))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# Prediction function
def classify_image(img):
    img_processed = preprocess(img)
    predictions = model.predict(img_processed)[0]
    return {class_names[i]: float(predictions[i]) for i in range(len(class_names))}

# Gradio Interface
iface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=4),
    title="Plastic Classifier",
    description="Upload an image of plastic to classify it into HDPE, LDPA, PET, or PP.",
    allow_flagging="never"
)

iface.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)