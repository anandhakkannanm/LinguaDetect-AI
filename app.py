import streamlit as st
import joblib

# ----------------------------
# Load Saved Model
# ----------------------------
model = joblib.load("language_detection_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="LinguaDetect AI",
    page_icon="🌍",
    layout="centered"
)

st.title("🌍 LinguaDetect AI")
st.write("### Detect the language of any sentence using Machine Learning.")

# ----------------------------
# User Input
# ----------------------------
text = st.text_area(
    "Enter your text:",
    height=150,
    placeholder="Type your sentence here..."
)

# ----------------------------
# Prediction
# ----------------------------
if st.button("🔍 Detect Language"):

    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        text_vector = vectorizer.transform([text])

        prediction = model.predict(text_vector)

        language = label_encoder.inverse_transform(prediction)

        st.success(f"🌍 Detected Language: **{language[0]}**")