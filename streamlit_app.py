import streamlit as st
import pickle

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

@st.cache_resource
def load_model():
    with open("spam_model (1).pkl", "rb") as f:
        model = pickle.load(f)

    with open("vectorizer (1).pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer

model, vectorizer = load_model()

st.title("📩 SMS Spam Detector")
st.subheader("Machine Learning Based Detection System")

st.write(
    "Enter your SMS message below to check "
    "whether it is Spam or Not Spam."
)

message = st.text_area(
    "Enter Your SMS",
    placeholder="Type your message here..."
)

if st.button("🔍 Check SMS"):
    if message.strip():
        transformed = vectorizer.transform([message])
        prediction = model.predict(transformed)[0]

        if str(prediction).lower() == "spam":
            st.error("🚨 SPAM MESSAGE DETECTED!")
        else:
            st.success("✅ NOT SPAM - SAFE MESSAGE")
    else:
        st.warning("Please enter an SMS message.")

st.markdown("---")
st.caption("Developed using Python and Machine Learning")
