import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageFilter

# 1. Page Configuration
st.set_page_config(page_title="ISL Detection System", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Sora:wght@500;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Space Grotesk', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 10% 10%, #fff3d8 0%, #fff7eb 35%, #fdfdfd 100%);
    }

    .hero {
        background: linear-gradient(135deg, #111827 0%, #1f2937 60%, #334155 100%);
        border-radius: 18px;
        padding: 1.3rem 1.4rem;
        color: #f9fafb;
        box-shadow: 0 14px 30px rgba(0, 0, 0, 0.14);
        margin-bottom: 1rem;
    }

    .hero h1 {
        margin: 0;
        font-family: 'Sora', sans-serif;
        font-size: 1.9rem;
        letter-spacing: 0.2px;
    }

    .hero p {
        margin: 0.35rem 0 0 0;
        opacity: 0.95;
        font-size: 0.98rem;
    }

    .result-chip {
        background: #ecfccb;
        border: 1px solid #bef264;
        border-radius: 14px;
        padding: 0.8rem 1rem;
        color: #365314;
        font-size: 1.05rem;
        font-weight: 700;
        text-align: center;
        margin-top: 0.6rem;
    }

    div[data-testid="stButton"] > button {
        width: 100%;
        border-radius: 12px;
        border: 0;
        background: linear-gradient(135deg, #0f766e 0%, #0ea5e9 100%);
        color: white;
        font-weight: 700;
        letter-spacing: 0.2px;
        padding: 0.65rem 1rem;
    }

    div[data-testid="stButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 14px rgba(14, 165, 233, 0.3);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🇮🇳 Indian Sign Language Detection</h1>
        <p>Upload or capture a gesture image to detect the most likely alphabet sign.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Load the Model
@st.cache_resource
def load_my_model():
    model = tf.keras.models.load_model('isl_model_v1.h5')
    # Re-compiling removes the 'compiled metrics' warning
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = load_my_model()

# 3. Labels (A-Z)
labels = [chr(i) for i in range(ord('A'), ord('Z') + 1)] 

# 4. Sidebar
st.sidebar.header("Settings")
option = st.sidebar.selectbox("Choose Input Method:", ("Upload Image", "Take Photo"))

def preprocess_image(image_data, target_size=(128, 128)):
    """Resize while preserving aspect ratio, pad to square, then sharpen."""
    img = image_data.convert('RGB')

    # Preserve aspect ratio: thumbnail scales down without distortion
    img.thumbnail(target_size, Image.LANCZOS)

    # Pad to exact target_size with black background so the gesture isn't stretched
    padded = Image.new('RGB', target_size, (0, 0, 0))
    offset = ((target_size[0] - img.size[0]) // 2,
              (target_size[1] - img.size[1]) // 2)
    padded.paste(img, offset)

    # Mild sharpen to recover edge detail lost during downscale
    padded = padded.filter(ImageFilter.SHARPEN)

    return padded


def predict(image_data):
    img = preprocess_image(image_data)
    img_array = np.array(img).astype('float32')
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions)

    return labels[class_idx]

# 5. UI Logic
uploaded_file = None
if option == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])
else:
    uploaded_file = st.camera_input("Capture gesture")

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.markdown("### Preview")
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Original Image", use_container_width=True)
    with col2:
        st.image(preprocess_image(img), caption="What the Model Sees (128×128)",
                 use_container_width=True)

    if st.button("Analyze Gesture"):
        with st.spinner("Analyzing..."):
            label = predict(img)

            st.markdown(
                f"""
                <div class="result-chip">
                    Prediction: {label}
                </div>
                """,
                unsafe_allow_html=True,
            )