# TITLE: Train and save the final ChoiceGuard model

# SECTION 1 — Import the tools needed for training and saving
from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# SECTION 2 — Find and load the dataset beside this script
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset.tsv"
MODEL_PATH = PROJECT_DIR / "choiceguard_model.joblib"
df = pd.read_csv(DATASET_PATH, sep="\t")

# SECTION 3 — Choose the text input and correct labels
X = df["text"].astype(str)
y = df["label"].astype(int)

# SECTION 4 — Join text conversion and classification into one model
final_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
    ("classifier", LinearSVC()),
])

# SECTION 5 — Train the final model using all labeled examples
final_model.fit(X, y)

# SECTION 6 — Save the model file for the Streamlit app
joblib.dump(final_model, MODEL_PATH)
print(f"Final model saved to: {MODEL_PATH.name}")
