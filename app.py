# TITLE: ChoiceGuard AI — Interactive Dark Pattern Checker

# SECTION 1 — Import the app, model, and data tools
from pathlib import Path
from html import escape

import joblib
import pandas as pd
import streamlit as st

# SECTION 2 — Set the app name and find the project files
st.set_page_config(
    page_title="ChoiceGuard AI",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "choiceguard_model.joblib"
DATA_PATH = PROJECT_DIR / "dataset.tsv"

# SECTION 3 — Load the saved model and project examples
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep="\t")

model = load_model()
df = load_data()
vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

# SECTION 4 — Prepare reusable vectors to find similar wording
@st.cache_resource
def make_reference_vectors():
    return vectorizer.transform(df["text"].fillna("").astype(str))

reference_vectors = make_reference_vectors()

# SECTION 5 — Style the app with a crisp, high-contrast teal and coral theme
st.markdown(
    """
    <style>
    :root {
        --ink: #102433;
        --navy: #102433;
        --teal: #25c7bd;
        --coral: #ff6b5f;
        --paper: #f4f8f8;
        --muted: #536573;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 88% 0%, rgba(37,199,189,.22), transparent 25%),
            radial-gradient(circle at 6% 45%, rgba(255,107,95,.10), transparent 27%),
            linear-gradient(145deg, #f4f8f8 0%, #f5f7f6 58%, #eaf5f4 100%);
        color: var(--ink);
    }
    .block-container { max-width: 1260px; padding-top: 2.2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #102433; border-right: 0; }
    [data-testid="stSidebar"] * { color: #f7f5ff; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #c3d3dc; }
    [data-testid="stSidebar"] [role="radiogroup"] label { padding: 9px 12px; border-radius: 10px; }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #1c3b4a; }
    div.stButton > button {
        border: 1px solid #102433;
        border-radius: 12px;
        min-height: 44px;
        padding: 8px 16px;
        font-weight: 700;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    div.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(16,36,51,.16); }
    div.stButton > button[kind="primary"] { background: var(--teal); color: var(--ink); border-color: var(--ink); }
    div.stButton > button[kind="secondary"] { background: #fff; color: var(--ink); }
    [data-testid="stTextArea"] textarea, [data-testid="stSelectbox"] > div > div {
        background: #fff; color: var(--ink); border-color: #bdd1d2; border-radius: 12px;
    }
    [data-testid="stMetric"] { background: #fff; border: 1px solid #d3e1e1; padding: 15px; border-radius: 14px; }
    .cg-wordmark { color: #102433; font-size: 2.5rem; font-weight: 900; letter-spacing: -.07em; line-height: 1; margin: 0 0 22px; }
    .cg-wordmark span { color: #0c948c; }
    .cg-wordmark sup { display: inline-block; margin-left: 8px; padding: 4px 7px; background: #ff6b5f; color: #102433; border-radius: 6px; font-size: .56rem; letter-spacing: .04em; vertical-align: top; }
    .cg-hero-art { background: linear-gradient(145deg, #dff4f1, #fff0ed); border: 1px solid #bdd1d2; border-radius: 22px; padding: 10px; box-shadow: 0 16px 35px rgba(16,36,51,.10); }
    .cg-hero-art svg { display: block; width: 100%; height: auto; }
    .cg-sidebar-wordmark { color: #fff; font-size: 1.38rem; font-weight: 900; letter-spacing: -.06em; }
    .cg-sidebar-wordmark span { color: #55ddd1; }
    .cg-sidebar-wordmark small { color: #ff887e; font-size: .65rem; margin-left: 5px; letter-spacing: .1em; }
    .cg-eyebrow { color: #087f79; letter-spacing: .14em; text-transform: uppercase; font-size: .74rem; font-weight: 800; }
    .cg-hero { color: #536573; font-size: 1.05rem; max-width: 850px; }
    .cg-card { background: #fff; border: 1px solid #d3e1e1; border-radius: 16px; padding: 18px 20px; }
    .cg-result-dark { background: #102433; color: #fff; border-left: 8px solid #ff6b5f; border-radius: 16px; padding: 22px 24px; }
    .cg-result-clear { background: #dff4ee; color: #153b39; border-left: 8px solid #25a994; border-radius: 16px; padding: 22px 24px; }
    .cg-result-dark p, .cg-result-clear p { margin-bottom: 0; opacity: .82; }
    .cg-tag { display: inline-block; background: #d9f5f2; color: #075f5b; border-radius: 999px; padding: 5px 10px; margin: 3px 4px 3px 0; font-size: .85rem; font-weight: 700; }
    .cg-sample { color: #102433; font-size: .82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# SECTION 6 — Give the app three simple sections
st.sidebar.markdown(
    '<div class="cg-sidebar-wordmark">Choice<span>Guard</span><small>AI</small></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown("### Spot the nudge. Keep your choice.")
st.sidebar.caption("A practical checker for online wording.")
page = st.sidebar.radio(
    "Explore",
    ["🔎 Text scanner", "🧭 Pattern guide", "📚 Project story"],
)
st.sidebar.divider()
st.sidebar.caption("Built with a TF-IDF + Linear SVM text model.")

# SECTION 7 — Keep reusable example wording ready for one-click demos
SAMPLE_TEXTS = {
    "⏳ Urgency": "FLASH SALE | LIMITED TIME ONLY Shop Now",
    "📦 Scarcity": "Hurry! Only 2 left in stock",
    "👥 Social proof": "9 people are viewing this item.",
    "🧾 Everyday wording": "Pillowcases & Shams",
}

# SECTION 8 — Show which TF-IDF phrases influence the SVM decision
def get_feature_clues(text, limit=6):
    text_vector = vectorizer.transform([text])
    contributions = text_vector.multiply(classifier.coef_[0]).toarray().ravel()
    feature_names = vectorizer.get_feature_names_out()

    toward_dark = []
    toward_clear = []
    for index, value in enumerate(contributions):
        if value > 0:
            toward_dark.append((feature_names[index], float(value)))
        elif value < 0:
            toward_clear.append((feature_names[index], float(abs(value))))

    toward_dark.sort(key=lambda item: item[1], reverse=True)
    toward_clear.sort(key=lambda item: item[1], reverse=True)
    return toward_dark[:limit], toward_clear[:limit]

# SECTION 9 — Find examples with similar wording in the project dataset
def get_similar_examples(text, limit=3):
    query_vector = vectorizer.transform([text])
    similarity_scores = (reference_vectors @ query_vector.T).toarray().ravel()
    ranked_indices = sorted(
        range(len(similarity_scores)),
        key=lambda index: similarity_scores[index],
        reverse=True,
    )

    matches = []
    for index in ranked_indices:
        if similarity_scores[index] <= 0:
            break
        row = df.iloc[index]
        matches.append(
            {
                "Similar wording": str(row["text"]),
                "Dataset label": "Dark Pattern" if int(row["label"]) == 1 else "Not Dark Pattern",
                "Pattern tag": str(row["Pattern Category"]),
            }
        )
        if len(matches) == limit:
            break
    return matches

# SECTION 10 — Build the interactive text scanner
if page.endswith("Text scanner"):
    hero_copy, hero_visual = st.columns([1.45, 1])
    with hero_copy:
        st.markdown(
            '<div class="cg-wordmark">Choice<span>Guard</span><sup>AI</sup></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<p class="cg-eyebrow">A clearer internet starts with one good question</p>', unsafe_allow_html=True)
        st.title("Before you click, decode the nudge.")
        st.markdown(
            '<p class="cg-hero">Drop in a button, offer, message, or checkout line. ChoiceGuard shows the wording signals it matched and examples that look similar.</p>',
            unsafe_allow_html=True,
        )
    with hero_visual:
        st.markdown(
            """
            <div class="cg-hero-art">
              <svg viewBox="0 0 440 300" role="img" aria-label="Illustration of a digital choice being reviewed">
                <rect x="27" y="24" width="386" height="252" rx="24" fill="#ffffff" stroke="#bdd1d2" stroke-width="2"/>
                <path d="M27 48a24 24 0 0 1 24-24h338a24 24 0 0 1 24 24v25H27z" fill="#102433"/>
                <circle cx="52" cy="49" r="6" fill="#ff6b5f"/><circle cx="73" cy="49" r="6" fill="#25c7bd"/><circle cx="94" cy="49" r="6" fill="#d8e6e8"/>
                <rect x="56" y="99" width="152" height="11" rx="5" fill="#102433"/>
                <rect x="56" y="121" width="267" height="8" rx="4" fill="#d5e1e2"/>
                <rect x="56" y="139" width="230" height="8" rx="4" fill="#d5e1e2"/>
                <rect x="56" y="169" width="326" height="46" rx="12" fill="#fff0ed" stroke="#ff6b5f" stroke-width="2"/>
                <text x="74" y="197" fill="#9b382f" font-size="15" font-family="Arial, sans-serif" font-weight="700">Only 2 left — act now!</text>
                <rect x="56" y="230" width="135" height="30" rx="9" fill="#25c7bd"/>
                <text x="79" y="250" fill="#102433" font-size="12" font-family="Arial, sans-serif" font-weight="700">Review the choice</text>
                <circle cx="354" cy="119" r="31" fill="#e2f7f4" stroke="#25c7bd" stroke-width="2"/>
                <text x="343" y="129" fill="#087f79" font-size="28" font-family="Arial, sans-serif" font-weight="700">?</text>
                <path d="M347 212l13 10 3-11 11-3-27-20z" fill="#ff6b5f" stroke="#102433" stroke-width="2" stroke-linejoin="round"/>
                <path d="M367 219l10 13" stroke="#102433" stroke-width="3" stroke-linecap="round"/>
              </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Quick scans")
    sample_columns = st.columns(4)
    for column, (name, sample_text) in zip(sample_columns, SAMPLE_TEXTS.items()):
        with column:
            if st.button(name, use_container_width=True):
                st.session_state["text_to_check"] = sample_text

    with st.container(border=True):
        website_text = st.text_area(
            "Paste website wording",
            key="text_to_check",
            height=125,
            placeholder="Example: Hurry! Only 2 left in stock.",
        )
        st.caption(f"{len(website_text)} characters · Works with buttons, pop-ups, offers, and checkout wording")
        analyze_clicked = st.button(
            "Scan this wording",
            type="primary",
            use_container_width=True,
        )

    if analyze_clicked:
        if not website_text.strip():
            st.warning("Paste a phrase first, then scan it.")
        else:
            cleaned_text = website_text.strip()
            st.session_state["analyzed_text"] = cleaned_text
            st.session_state["prediction"] = int(model.predict([cleaned_text])[0])

    analyzed_text = st.session_state.get("analyzed_text")
    if analyzed_text and analyzed_text == website_text.strip():
        prediction = st.session_state["prediction"]
        st.divider()

        if prediction == 1:
            st.markdown(
                """
                <div class="cg-result-dark">
                    <div class="cg-eyebrow" style="color:#ff887e">A moment to review</div>
                    <h2>Possible pressure tactic detected</h2>
                    <p>This wording resembles examples labeled Dark Pattern in the project data.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="cg-result-clear">
                    <div class="cg-eyebrow">Looks more like a clear choice</div>
                    <h2>No strong pressure signal found</h2>
                    <p>This wording resembles examples labeled Not Dark Pattern in the project data.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        clue_col, example_col = st.columns([1, 1])
        with clue_col:
            st.markdown("### What influenced the result?")
            st.caption("These word and phrase matches influenced the model's result.")
            dark_clues, clear_clues = get_feature_clues(analyzed_text)
            if dark_clues:
                st.markdown(
                    " ".join(f'<span class="cg-tag">{escape(phrase)}</span>' for phrase, _ in dark_clues),
                    unsafe_allow_html=True,
                )
            else:
                st.write("No strong familiar phrases pushed toward Dark Pattern.")
            if clear_clues:
                st.markdown("**Signals toward a clear choice**")
                st.markdown(
                    " ".join(f'<span class="cg-tag">{escape(phrase)}</span>' for phrase, _ in clear_clues),
                    unsafe_allow_html=True,
                )

        with example_col:
            st.markdown("### See similar examples")
            similar = get_similar_examples(analyzed_text)
            if similar:
                st.dataframe(pd.DataFrame(similar), use_container_width=True, hide_index=True)
            else:
                st.write("No close wording match was found in the project examples.")

        with st.expander("Do a quick choice check"):
            st.write("Use these questions to review the surrounding page:")
            check1 = st.checkbox("Is the timer or low-stock claim explained?")
            check2 = st.checkbox("Can I see and choose the other option easily?")
            check3 = st.checkbox("Are extra costs and renewals shown clearly?")
            if check1 or check2 or check3:
                st.info("Your checks help you review the page context alongside the model's wording signals.")

# SECTION 11 — Explore pattern types in a clickable learning guide
elif page.endswith("Pattern guide"):
    st.markdown('<p class="cg-eyebrow">Decode the design, not just the words</p>', unsafe_allow_html=True)
    st.title("The pattern guide")
    st.markdown(
        '<p class="cg-hero">Choose a pattern to see how it can appear in shopping, subscriptions, travel, and other digital experiences.</p>',
        unsafe_allow_html=True,
    )

    pattern_info = {
        "Urgency": {
            "meaning": "A deadline or countdown pushes you to act immediately.",
            "where": "Flash sales, ticket booking, travel deals, and limited-time subscriptions.",
            "example": "Only 5 minutes left to claim this offer!",
            "ask": "Is the deadline real, clear, and relevant?",
        },
        "Scarcity": {
            "meaning": "A low-stock or low-availability message makes you feel you may miss out.",
            "where": "Shopping stock notices, hotel rooms, event tickets, and popular products.",
            "example": "Hurry! Only 2 left in stock.",
            "ask": "Is the availability information accurate?",
        },
        "Social Proof": {
            "meaning": "Other people's activity or choices are used to influence yours.",
            "where": "Shopping pages, reviews, travel bookings, sign-up pages, and social platforms.",
            "example": "9 people are viewing this item right now.",
            "ask": "Is this activity information genuine and useful?",
        },
        "Misdirection": {
            "meaning": "One choice is made prominent while another is harder to notice.",
            "where": "Cookie pop-ups, subscription sign-ups, checkout screens, and upgrade offers.",
            "example": "A bright Accept button beside a faint Reject option.",
            "ask": "Can I see all choices equally clearly?",
        },
        "Obstruction": {
            "meaning": "A wanted action, such as cancelling or returning, is made unusually difficult.",
            "where": "Subscriptions, memberships, account settings, returns, and support pages.",
            "example": "Joining takes one click, but cancelling requires a call.",
            "ask": "Can I leave in a reasonable number of clear steps?",
        },
        "Sneaking": {
            "meaning": "A cost, item, or renewal is added without being clear at the right moment.",
            "where": "Shopping carts, checkout, free trials, delivery add-ons, and subscriptions.",
            "example": "A paid add-on is already selected, or renewal fees appear late.",
            "ask": "Were charges and renewals clear before I agreed?",
        },
        "Forced Action": {
            "meaning": "Extra steps or personal details are required before you can continue.",
            "where": "Browsing, downloads, newsletter sign-ups, account creation, and onboarding.",
            "example": "Create an account just to view basic information.",
            "ask": "Is this information needed for what I want to do?",
        },
        "Not Dark Pattern": {
            "meaning": "Information and choices are shown clearly, without unfair pressure.",
            "where": "Clear product pages, honest checkout screens, and easy-to-manage subscriptions.",
            "example": "You can unsubscribe at any time in your account settings.",
            "ask": "Can I understand my options and say no easily?",
        },
    }

    pattern_icons = {
        "Urgency": "⏳",
        "Scarcity": "📦",
        "Social Proof": "👥",
        "Misdirection": "🪄",
        "Obstruction": "🚧",
        "Sneaking": "🫥",
        "Forced Action": "🔒",
        "Not Dark Pattern": "✅",
    }
    selected_pattern = st.selectbox(
        "Pick a pattern to explore",
        list(pattern_info.keys()),
        format_func=lambda name: f"{pattern_icons[name]}  {name}",
    )
    details = pattern_info[selected_pattern]
    info_left, info_right = st.columns(2)
    with info_left:
        with st.container(border=True):
            st.markdown("#### What it means")
            st.write(details["meaning"])
            st.markdown("#### Where it can show up")
            st.write(details["where"])
    with info_right:
        with st.container(border=True):
            st.markdown("#### Example")
            st.info(details["example"])
            st.markdown("#### Ask yourself")
            st.write(details["ask"])

    st.caption("The guide teaches categories. The text scanner predicts Dark Pattern or Not Dark Pattern.")

# SECTION 12 — Tell the project story in plain language
else:
    st.markdown('<p class="cg-eyebrow">The idea behind the project</p>', unsafe_allow_html=True)
    st.title("How ChoiceGuard reads website wording")
    st.markdown(
        '<p class="cg-hero">A simple machine-learning project that helps people pause, notice pressure cues, and make a more informed choice.</p>',
        unsafe_allow_html=True,
    )

    step1, step2, step3 = st.columns(3)
    with step1:
        with st.container(border=True):
            st.markdown("### 1 · Read")
            st.write("A user pastes a button, offer, pop-up, or checkout sentence.")
    with step2:
        with st.container(border=True):
            st.markdown("### 2 · Compare")
            st.write("TF-IDF turns words into numbers. Linear SVM compares them with examples it learned.")
    with step3:
        with st.container(border=True):
            st.markdown("### 3 · Explain")
            st.write("The app shows its prediction, influential phrases, and similar examples from the dataset.")

    st.divider()
    st.subheader("What the evaluation tells us")
    metric1, metric2 = st.columns(2)
    metric1.metric("Holdout accuracy", "94.3%")
    metric2.metric("Examples used in evaluation", "472")
    st.write(
        "The score came from examples kept aside during testing. It describes performance on this dataset; "
        "different wording can still be misclassified."
    )
    st.info("ChoiceGuard is a learning and review tool. Always consider the full page and the choices it offers.")

# SECTION 13 — Finish with a minimal product footer
st.divider()
st.caption("ChoiceGuard AI · Spot the nudge. Keep your choice.")



