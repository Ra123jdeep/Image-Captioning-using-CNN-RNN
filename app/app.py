import streamlit as st
from PIL import Image
import numpy as np
from src.feature_extractor import build_feature_extractor, extract_features
from src.beam_search import beam_search_predict
from src.model import build_model
import pickle

st.set_page_config(page_title="Image Captioning App")
st.title("🖼️ Image Captioning using CNN + RNN + Attention")

file = st.file_uploader("Upload an Image", type=["jpg", "png"])

if file:
    image = Image.open(file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Load feature extractor
    extractor = build_feature_extractor()
    
    # Save image locally
    with open("temp.jpg", "wb") as f:
        f.write(file.read())

    # Extract features
    feature = extract_features("temp.jpg", extractor)

    # Load tokenizer and model
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    
    model = build_model(vocab_size=len(tokenizer.word_index)+1, max_length=34)
    model.load_weights("model_weights.h5")

    # Generate caption
    caption = beam_search_predict(feature, model, tokenizer)
    st.subheader("Generated Caption:")
    st.success(caption)
