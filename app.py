import streamlit as st
from transformers import pipeline
from datasets import load_dataset
import pandas as pd
import random

# Page config
st.set_page_config(page_title="ESG Category Classifier", page_icon="🌍")

#  FinBERT-ESG model
@st.cache_resource
def load_model():
    # top_k=None return confidence scores for all 4 labels (Environmental, Social, Governance, None)
    return pipeline("text-classification", model="yiyanghkust/finbert-esg", top_k=None)

#  ESG sentences from Hugging Face
@st.cache_data
def load_esg_samples():
    dataset = load_dataset("ESGBERT/environmental_2k", split="train")
    return [row["text"] for row in dataset if len(row["text"]) > 40]

classifier = load_model()
sample_texts = load_esg_samples()

#  Header
st.title("🌍 Corporate ESG Category Classifier")
st.markdown(
    "Classify corporate disclosures, news, or sustainability statements into "
    "**Environmental**, **Social**, **Governance**, or **None** using `yiyanghkust/finbert-esg`."
)


if "esg_input" not in st.session_state:
    st.session_state.esg_input = (
        "We achieved a 24% reduction in Scope 1 and Scope 2 greenhouse gas emissions "
        "by transitioning three manufacturing facilities to 100% renewable wind power."
    )


if st.button("🎲 Load Random Corporate Report Sentence"):
    st.session_state.esg_input = random.choice(sample_texts)

# User input 
user_text = st.text_area(
    "Enter corporate text or sustainability claim:",
    value=st.session_state.esg_input,
    height=130
)


if st.button("Classify ESG Pillar", type="primary"):
    if user_text.strip():
        with st.spinner("Analyzing text..."):
            # return list of dicts sorted by highest score
            results = classifier(user_text[:512])[0]
            top_prediction = results[0]
            label = top_prediction["label"]
            confidence = top_prediction["score"]

            # primary prediction
            st.subheader("Classification Result")
            if label == "Environmental":
                st.success(f"**Primary Category:** 🌱 {label} ({confidence:.1%} confidence)")
            elif label == "Social":
                st.info(f"**Primary Category:** 🤝 {label} ({confidence:.1%} confidence)")
            elif label == "Governance":
                st.warning(f"**Primary Category:** 🏛️ {label} ({confidence:.1%} confidence)")
            else:
                st.secondary(f"**Primary Category:** 📄 {label} / Non-ESG ({confidence:.1%} confidence)")

            
            st.markdown("#### Confidence Breakdown Across All Pillars")
            df = pd.DataFrame(results).rename(columns={"label": "ESG Pillar", "score": "Confidence"})
            st.bar_chart(df.set_index("ESG Pillar"))
    else:
        st.warning("Please enter some text to classify.")
