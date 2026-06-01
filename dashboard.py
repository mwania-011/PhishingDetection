import streamlit as st
import requests

# --- Page Configuration ---
st.set_page_config(
    page_title="Phishing Detection Tool",
    page_icon="🛡️",
    layout="centered"  # Use a simpler, centered layout
)

# --- Configuration ---
API_URL = "http://117.16.17.169:8001/predict"

# --- UI Elements ---
st.title("🛡️ Real-Time Phishing Analysis Tool")
st.markdown("This tool sends messages directly to the live, containerized phishing detection API for analysis.")

# --- Sidebar ---
st.sidebar.header("About")
st.sidebar.info(
    "This is a lightweight interface for demonstrating the core prediction functionality of the API."
)
st.sidebar.header("API Endpoint")
st.sidebar.code(API_URL)

# --- Main Prediction Interface ---
st.header("🔍 Analyze a Message")
text_to_predict = st.text_area(
    "Enter a message to check for phishing:",
    "Manze kuna link ya kuchukua loan ya 10K bila ID, click hapa!",
    height=150
)

if st.button("Analyze Message", type="primary", use_container_width=True):
    if text_to_predict:
        with st.spinner("Analyzing..."):
            try:
                payload = {"text": text_to_predict}
                response = requests.post(API_URL, json=payload, timeout=20)
                response.raise_for_status()  # Raise an exception for bad status codes
                
                result = response.json()
                st.subheader("Analysis Results")
                
                label = result.get("label", "N/A")
                confidence = result.get("confidence", 0)
                
                if label == "LABEL_1" or label == "phishing":
                    st.error(f"**Result: Phishing Detected** (Confidence: {confidence:.4f})")
                else:
                    st.success(f"**Result: Legitimate** (Confidence: {confidence:.4f})")

                with st.expander("Show Raw API Response"):
                    st.json(result)

            except requests.exceptions.RequestException as e:
                st.error("Failed to connect to the API.")
                st.error(f"Please ensure the Docker container is running and accessible at {API_URL}")
    else:
        st.warning("Please enter a message to analyze.")


