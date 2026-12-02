# dad_fall26_FINAL
Final project for Python: Data, Science + Design 
# Corporate ESG Category Classifier

A web application built with **Streamlit** and **Hugging Face Transformers** that is designed to classify corporate disclosures and news snippets into **Environmental**, **Social**, **Governance**, or **None**. ESG is a known framework that is used to standardize the measurement of an organization's environmental and social impact. A web app such as this adapted could raise further questions of how sustainability is measured and what 'sustainability' truly means under capitalism.


##  Model Choice (`yiyanghkust/finbert-esg`)
* **Architecture:** Based on **FinBERT**, a domain-adapted version of Google's BERT language model pre-trained on corporate filings (10-K/10-Q), earnings call transcripts, and analyst reports.
* **Specifics:** Researchers at HKUST (Huang, Wang, & Yang, 2022) fine-tuned the model on **2,000 manually annotated sentences** from corporate ESG and annual reports to distinguish between *Environmental*, *Social*, *Governance*, and *Non-ESG* text.General-purpose NLP models often struggle with corporate jargon and FinBERT-ESG is meant to accurately distinguish sustainability terminology.

## Dataset Background (`ESGBERT/environmental_2k`)
* **Source:** Curated by the ESGBERT research group (Schimanski et al., 2024) from real-world corporate sustainability reports and annual filings.
* **Role:** The app loads `ESGBERT/environmental_2k` (corporate sustainability filings) via the Hugging Face `datasets` library to activate a **"Load Random Corporate Report Sentence"** feature for instant testing against real disclosures.

## Process & Design Choices
I chose **Streamlit** over Flask because its reactive widget model and built-in charting (`st.bar_chart`) allowed me to visualize probability distributions across all four ESG pillars without writing custom HTML/JavaScript. I used `@st.cache_resource` for the Hugging Face pipeline and `@st.cache_data` for the dataset so the app only downloads and initializes them once per session.
