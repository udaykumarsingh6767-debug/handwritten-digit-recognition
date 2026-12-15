from pathlib import Path
import joblib
import streamlit as st
import matplotlib.pyplot as plt
from image_processing import preprocess_image

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="🔢")
st.title("🔢 Handwritten Digit Recognition")
st.write("Upload an image containing one handwritten digit (0–9). The app processes it and predicts the digit.")

MODEL_PATH = Path("models/digit_model.joblib")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

if model is None:
    st.warning("The model has not been trained yet. Run: python train_model.py")
    st.stop()

uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    try:
        original, gray, cleaned, small, features = preprocess_image(uploaded_file.getvalue())
        prediction = int(model.predict(features)[0])

        st.subheader(f"Predicted digit: {prediction}")
        st.image(original, caption="Original image", use_container_width=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(gray, caption="1. Grayscale", clamp=True, use_container_width=True)
        with col2:
            st.image(cleaned, caption="2. Noise removal + threshold", clamp=True, use_container_width=True)
        with col3:
            st.image(small, caption="3. Resized to 8 × 8", clamp=True, use_container_width=True)

        probabilities = model.decision_function(features)
        st.caption("The prediction is produced by an SVM classifier trained on scikit-learn's built-in handwritten digits dataset.")
    except Exception as error:
        st.error(f"Could not process this image: {error}")

st.divider()
st.caption("Educational demonstration only. It works best with one large, dark digit on a plain, light background.")
