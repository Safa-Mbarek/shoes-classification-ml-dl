
import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
from pathlib import Path
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# CONFIGURATION
# =========================

st.set_page_config(
    page_title="Shoe Classification",
    page_icon="👟",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# =========================
# CSS
# =========================

st.markdown("""
<style>
.stApp {
    background-color: #FFF9F0;
}
h1, h2, h3 {
    color: #704C35;
}
</style>
""", unsafe_allow_html=True)


# =========================
# LOAD IMAGE MODEL
# =========================

@st.cache_resource
def load_image_model():

    return tf.keras.models.load_model(
        str(MODEL_DIR / "best_shoes_image_model.keras"),
        custom_objects={
            "preprocess_input": preprocess_input
        },
        compile=False
    )


# =========================
# LOAD LABEL ENCODER
# =========================

@st.cache_resource
def load_label_encoder():

    return joblib.load(
        MODEL_DIR / "label_encoder.joblib"
    )


# =========================
# LOAD NLP MODEL
# =========================

@st.cache_resource
def load_text_model():

    return joblib.load(
        MODEL_DIR / "nlp_fusion_model .pkl"
    )


# =========================
# LOAD DESCRIPTIONS
# =========================

@st.cache_data
def load_descriptions():

    return joblib.load(
        MODEL_DIR / "shoe_descriptions.joblib"
    )


# =========================
# LOAD ALL DATA 
# =========================

try:

    image_model = load_image_model()
    label_encoder = load_label_encoder()
    text_model = load_text_model()
    descriptions = load_descriptions()

except Exception as e:

    st.error(f"Erreur de chargement : {e}")
    st.stop()


# =========================
# TITLE
# =========================

st.title(" Shoe Classification")

st.write(
    "Classification des chaussures par Image et par Texte"
)

st.divider()


# =========================
# TWO COLUMNS
# =========================

col1, col2 = st.columns(2)


# =========================
# IMAGE CLASSIFICATION
# =========================

with col1:

    st.header(" Classification par Image")

    uploaded_file = st.file_uploader(
        "Choisir une image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Image téléchargée",
            use_container_width=True
        )

        if st.button("Predict Image"):

            try:

                img = image.resize((224, 224))

                img_array = np.array(img)

                img_array = np.expand_dims(
                    img_array,
                    axis=0
                )

                img_array = img_array.astype("float32")

                prediction = image_model.predict(
                    img_array,
                    verbose=0
                )

                predicted_index = np.argmax(
                    prediction,
                    axis=1
                )[0]

                predicted_class = label_encoder.inverse_transform(
                    [predicted_index]
                )[0]

                confidence = np.max(prediction) * 100

                st.success(
                    f"Classe prédite : {predicted_class}"
                )

                st.write(
                    f"Confidence : {confidence:.2f}%"
                )

            except Exception as e:

                st.error(
                    f"Erreur image : {e}"
                )


# =========================
# TEXT CLASSIFICATION
# =========================

with col2:

    st.header(" Classification par Texte")

    selected_description = st.selectbox(
        "Choisir une description de chaussure",
        descriptions
    )

    if st.button("Predict Text"):

        try:

            # Utilisation directe du texte
            prediction = text_model.predict(
                [selected_description]
            )

            st.success(
                f"Classe prédite : {prediction[0]}"
            )

        except Exception as e:

            st.error(
                f"Erreur NLP : {e}"
            )

            st.warning(
                "Ton modèle NLP semble nécessiter un vectorizer "
                "ou un prétraitement spécifique."
            )


# =========================
# FOOTER
# =========================

st.divider()

st.caption(
    "Shoe Classification - Image & Text Machine Learning"
)
