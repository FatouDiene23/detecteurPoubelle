import streamlit as st
from PIL import Image
import tensorflow as tf
import numpy as np
import tempfile  # <-- pour créer un fichier temporaire

# Titre
st.title("Détecteur de poubelle pleine ou vide")

# Sidebar : upload du modèle
st.sidebar.header("Télécharger votre modèle")
model_file = st.sidebar.file_uploader("Choisissez un fichier .h5", type=["h5"])

model = None
if model_file:
    # Créer un fichier temporaire pour stocker le modèle
    with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp:
        tmp.write(model_file.read())
        tmp_path = tmp.name
    
    model = tf.keras.models.load_model(tmp_path)
    st.sidebar.success("Modèle chargé avec succès !")

# Upload d'une image
uploaded_file = st.file_uploader("Téléchargez une image de poubelle", type=["jpg", "png", "jpeg"])
if uploaded_file and model:
    # Ouvrir et afficher l'image
    uploaded_image = Image.open(uploaded_file).convert("RGB")
    st.image(uploaded_image, caption="Image téléchargée", use_column_width=True)

    # Prétraitement pour le modèle
    img = uploaded_image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prédiction
    prediction = model.predict(img_array)[0][0]
    if prediction > 0.5:
        st.write("La poubelle est pleine 🗑️")
    else:
        st.write("La poubelle est vide ✅")

st.info("Pour que la détection fonctionne, assurez-vous que votre modèle est un modèle Keras entraîné pour classifier les poubelles pleines ou vides.")
