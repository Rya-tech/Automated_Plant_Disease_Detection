import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import cv2

MODEL_PATH = Path("models/plant_disease_model.keras")
LABEL_PATH = Path("models/class_names.json")
IMAGE_SIZE = (224, 224)

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿",
                   layout="centered")
st.title("🌿 Automated Plant Disease Detection")
st.write("Upload a clear plant leaf image to predict its health condition.")

@st.cache_resource
def load_model_and_labels():
    if not MODEL_PATH.exists() or not LABEL_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. Run split_dataset.py and train.py first."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels

def make_gradcam(model, image_array, class_index):
    # EfficientNetB0 is the first nested model in this classifier.
    base = model.get_layer("efficientnetb0")
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[base.get_layer("top_conv").output, model.output]
    )
    input_tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor, training=False)
        score = predictions[:, class_index]
    grads = tape.gradient(score, conv_outputs)
    if grads is None:
        return None
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_outputs[0] * weights[0], axis=-1)
    cam = tf.maximum(cam, 0)
    maximum = tf.reduce_max(cam)
    cam = cam / (maximum + 1e-8)
    return cam.numpy()

def recommendation(label):
    lowered = label.lower()
    if "healthy" in lowered:
        return "The model classified this leaf as healthy. Continue regular monitoring and good crop care."
    return (
        "The model detected a possible disease. Consider isolating affected plants, "
        "removing severely affected leaves where appropriate, avoiding overhead watering, "
        "and asking a local agricultural expert to confirm the diagnosis and treatment."
    )

uploaded_file = st.file_uploader(
    "Choose a leaf image", type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded leaf image", use_container_width=True)

    if st.button("Detect Disease", type="primary"):
        try:
            model, class_names = load_model_and_labels()
            resized = image.resize(IMAGE_SIZE)
            image_array = np.array(resized, dtype=np.float32)
            batch = np.expand_dims(image_array, axis=0)

            predictions = model.predict(batch, verbose=0)[0]
            predicted_index = int(np.argmax(predictions))
            predicted_label = class_names[predicted_index]
            confidence = float(predictions[predicted_index]) * 100

            st.success(f"Prediction: {predicted_label}")
            st.metric("Model confidence", f"{confidence:.2f}%")
            st.info(recommendation(predicted_label))

            with st.expander("Show class probabilities"):
                for name, score in sorted(
                    zip(class_names, predictions),
                    key=lambda item: item[1], reverse=True
                )[:5]:
                    st.write(f"{name}: {score * 100:.2f}%")

            st.subheader("Grad-CAM heatmap")
            try:
                cam = make_gradcam(model, batch, predicted_index)
                if cam is not None:
                    cam = cv2.resize(cam, IMAGE_SIZE)
                    heatmap = np.uint8(255 * cam)
                    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
                    original = cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2BGR)
                    overlay = cv2.addWeighted(original, 0.60, heatmap, 0.40, 0)
                    overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                    st.image(overlay, caption="Grad-CAM model attention",
                             use_container_width=True)
                else:
                    st.warning("Grad-CAM could not be calculated for this image.")
            except Exception as grad_error:
                st.warning(f"Grad-CAM unavailable: {grad_error}")
        except Exception as error:
            st.error(f"Prediction error: {error}")

st.caption(
    "This tool is an AI screening aid, not a laboratory diagnosis. "
    "Confirm disease and treatment with a qualified agricultural expert."
)
