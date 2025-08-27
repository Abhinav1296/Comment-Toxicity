import streamlit as st
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
import numpy as np
import pandas as pd

# Page config
st.set_page_config(
    page_title="🚨 Toxic Comment Detection",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🛡️"
)

# Load model and tokenizer with caching
@st.cache_resource(show_spinner=True)
def load_model_tokenizer():
    model = DistilBertForSequenceClassification.from_pretrained("distilbert-model")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, tokenizer, device

model, tokenizer, device = load_model_tokenizer()

LABELS = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']

# Helper: predict probabilities for a single comment
def predict_toxicity_probs(text):
    if len(text.strip()) < 3:
        return np.zeros(len(LABELS))
    inputs = tokenizer(text, truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]
    return probs

# Styling CSS for nicer look
st.markdown(
    """
    <style>
    .stButton>button {
        background-color: #e63946;
        color: white;
        font-weight: bold;
        height: 3em;
        border-radius: 10px;
    }
    .stSlider>div>div>input {
        accent-color: #e63946;
    }
    .stDataFrame>div {
        border-radius: 10px;
        border: 1px solid #ddd;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar with Project Info
with st.sidebar:
    st.title("🛡️ Toxic Comment Detection")
    st.markdown("""
    **Project insights:**
    - Multi-label detection for toxic comment types
    - Model: DistilBERT fine-tuned
    - Features: Comment text input or CSV batch upload
    \n---\n
    **Usage:** Enter a comment or batch upload CSV with `comment_text` column.
    """)
    st.markdown("Made with ❤️ by Abhinav Viswanathula")
    st.markdown("---")

# Main Title & Description
st.title("🚨 Toxic Comment Detection Web Application")
st.write("""
This app uses a **DistilBERT-based deep learning model** to identify different types of toxic comments in real time.
Try typing in a comment or upload a CSV file containing multiple comments for batch analysis.
""")

# Single Comment Prediction
st.header("Single Comment Toxicity Check")
input_text = st.text_area("Enter your comment:", height=120)

if st.button("Predict Toxicity"):

    if not input_text.strip():
        st.warning("Please enter some text first.")
    else:
        probs = predict_toxicity_probs(input_text)
        # Rank labels by probability
        ranked = sorted(zip(LABELS, probs), key=lambda x: x[1], reverse=True)

        st.subheader("Toxicity Scores by Label")
        df_single = pd.DataFrame(ranked, columns=["Toxicity Label", "Risk Score"])
        st.dataframe(df_single.style.background_gradient(subset=['Risk Score'], cmap="Reds"))

        flagged = [l for l, p in ranked if p >= 0.5]
        if flagged:
            st.error(f"⚠️ Flagged Toxic Categories: {', '.join([f.capitalize() for f in flagged])}")
        else:
            st.success("✅ No significant toxicity detected.")

        st.markdown("---")

# Batch Prediction via CSV Upload
st.header("Batch Prediction for CSV Upload")
uploaded_file = st.file_uploader("Upload CSV file with column `comment_text`", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if "comment_text" not in df.columns:
        st.error("ERROR: CSV file must contain 'comment_text' column.")
    else:
        st.info(f"Processing {len(df)} comments...")

        batch_size = 32
        all_probs = []

        for i in range(0, len(df), batch_size):
            texts = df["comment_text"].iloc[i:i + batch_size].fillna("").tolist()
            encodings = tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**encodings)
                probs = torch.sigmoid(outputs.logits).cpu().numpy()
                all_probs.append(probs)

        all_probs = np.vstack(all_probs)
        for i, label in enumerate(LABELS):
            df[label + "_score"] = all_probs[:, i]

        # Add flagged labels column
        df["Flagged"] = df.apply(
            lambda row: ", ".join([
                LABELS[i] for i, score in enumerate([row[l + "_score"] for l in LABELS]) if score >= 0.5
            ]), axis=1
        )

        st.success("Batch processing complete!")
        st.dataframe(df.head(10))

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV with Predictions",
            data=csv_data,
            file_name="toxicity_predictions.csv",
            mime="text/csv"
        )
