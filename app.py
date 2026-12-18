# TITLE: ChoiceGuard AI interactive Streamlit app

# SECTION 1 — Import the tools used by the app
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# SECTION 2 — Configure the app and locate its project files
st.set_page_config(
    page_title="ChoiceGuard AI",
    page_icon="🛡️",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "choiceguard_model.joblib"
DATA_PATH = PROJECT_DIR / "dataset.tsv"

# SECTION 3 — Load the saved model and dataset
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep="\t")

model = load_model()
df = load_data()

# SECTION 4 — Add the app styling
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #183b4e 0, #0b1220 38%, #080d18 100%);
        color: #f4f7fb;
    }
    .block-container { max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #101a2b; }
    [data-testid="stMetric"] {
        background: rgba(21, 35, 55, 0.85);
        border: 1px solid rgba(127, 205, 220, 0.22);
        padding: 16px;
        border-radius: 14px;
    }
    div.stButton > button {
        border-radius: 10px;
        min-height: 44px;
        font-weight: 600;
    }
    .hero-note { color: #b9c7d8; font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# SECTION 5 — Create the page title and navigation
st.title("🛡️ ChoiceGuard AI")
st.markdown(
    '<p class="hero-note">Check website wording for language that may pressure or mislead people.</p>',
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Choose a page",
    ["Text Checker", "Dataset Insights", "About the Model"],
)
st.sidebar.caption("Machine learning demo · TF-IDF + Linear SVM")

# SECTION 6 — Show the interactive text checker
if page == "Text Checker":
    label_counts = df["label"].value_counts()
    total_examples = len(df)
    dark_count = int(label_counts.get(1, 0))

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Training examples", f"{total_examples:,}")
    metric2.metric("Dark Pattern examples", f"{dark_count:,}")
    metric3.metric("Holdout accuracy", "94.3%")

    st.subheader("Analyze website text")
    st.write("Paste a message, offer, or button label. The model will predict one of the two labels.")

    sample_texts = {
        "Urgency example": "FLASH SALE | LIMITED TIME ONLY Shop Now",
        "Ordinary example": "Pillowcases & Shams",
        "Review example": "Write a review",
    }
    sample_choice = st.selectbox("Load a sample", ["Choose a sample"] + list(sample_texts.keys()))

    if st.button("Use selected sample") and sample_choice != "Choose a sample":
        st.session_state["website_text"] = sample_texts[sample_choice]

    if "website_text" not in st.session_state:
        st.session_state["website_text"] = ""

    website_text = st.text_area(
        "Website text",
        key="website_text",
        height=150,
        placeholder="Example: Hurry, offer ends tonight!",
    )
    st.caption(f"Characters entered: {len(website_text)}")

    if st.button("Check this text", type="primary", use_container_width=True):
        if not website_text.strip():
            st.warning("Enter some website text before checking it.")
        else:
            st.session_state["last_text"] = website_text
            st.session_state["last_prediction"] = int(model.predict([website_text])[0])

    if st.session_state.get("last_text") == website_text and website_text.strip():
        prediction = st.session_state["last_prediction"]
        if prediction == 1:
            st.error("Prediction: Potential Dark Pattern")
            st.write("The wording resembles examples labeled as Dark Pattern in the training data.")
        else:
            st.success("Prediction: Not Dark Pattern")
            st.write("The wording resembles examples labeled as Not Dark Pattern in the training data.")

    st.info("This is a text-based prediction. It does not assess the full website or prove intent.")

# SECTION 7 — Show interactive dataset insights
elif page == "Dataset Insights":
    st.subheader("Explore the dataset")
    label_counts = df["label"].value_counts().rename(
        index={0: "Not Dark Pattern", 1: "Dark Pattern"}
    )
    category_counts = df["Pattern Category"].value_counts()

    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown("#### Binary label counts")
        st.bar_chart(label_counts)
    with chart2:
        st.markdown("#### Pattern category counts")
        st.bar_chart(category_counts)

    categories = ["All categories"] + sorted(df["Pattern Category"].dropna().unique().tolist())
    chosen_category = st.selectbox("Filter example rows", categories)
    if chosen_category == "All categories":
        filtered_df = df
    else:
        filtered_df = df[df["Pattern Category"] == chosen_category]

    st.dataframe(
        filtered_df[["text", "label", "Pattern Category"]].head(20),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Label 0 = Not Dark Pattern · Label 1 = Dark Pattern")

# SECTION 8 — Explain the model in the app
else:
    st.subheader("About this model")
    st.markdown(
        """
        - **Input:** website wording typed into the Text Checker.
        - **TF-IDF:** turns words and short phrases into numbers.
        - **Linear SVM:** uses those numbers to predict label 0 or 1.
        - **Training data:** 2,356 examples from `dataset.tsv`.
        - **Evaluation:** 94.3% accuracy on a held-out set of 472 examples.

        The model predicts only **Dark Pattern** or **Not Dark Pattern**. It does not predict the individual pattern category.
        """
    )
    st.warning("The prediction is a helpful signal for review, not a final judgment about a website.")

# SECTION 9 — Add a small footer
st.divider()
st.caption("ChoiceGuard AI · Built with Python, scikit-learn, and Streamlit")
