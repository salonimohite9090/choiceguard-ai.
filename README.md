# ChoiceGuard AI

**A text scanner that helps people spot possible dark patterns in website wording.**

🔗 **Try the live app:** https://choiceguard-ai-saloni.streamlit.app/

ChoiceGuard AI analyzes a short piece of website text, predicts whether it may contain a dark pattern, and shows the words that influenced its prediction. A pattern guide explains common tactics and where they can appear in online shopping and other digital experiences.

## What the app does

- Scan website wording and see a prediction with a confidence score.
- Review highlighted text clues that influenced the model.
- Explore examples from the project dataset that are similar to the text entered.
- Learn about common dark pattern tactics through the pattern guide.

## How it works

The model uses a **TF-IDF + Linear Support Vector Machine (Linear SVM)** text-classification pipeline. TF-IDF turns words into numeric features; the Linear SVM uses those features to classify text as **Dark Pattern** or **Not Dark Pattern**.

The dataset contains 2,356 labeled text examples. The model was evaluated on a held-out test set and achieved **94.3% accuracy** in that evaluation. This score describes that test set; it does not guarantee the same performance on every new website or wording style. The model predicts the binary label and does not predict the dataset's individual pattern categories.

## Run it on your computer

1. Download or clone this repository.
2. Install the packages listed in requirements.txt.
3. Start the app with:

       streamlit run app.py

The repository includes the trained model (choiceguard_model.joblib) and the labeled dataset (dataset.tsv).

## Built with

Python · pandas · scikit-learn · Streamlit
