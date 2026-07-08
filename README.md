# 🌍 LinguaDetect AI

A Machine Learning web app that detects the language of any given text, built with **scikit-learn** and served through a **Streamlit** interface.

---

## 📌 Overview

LinguaDetect AI takes a sentence as input and predicts which of **17 languages** it belongs to, using a TF-IDF character n-gram representation and a tuned **Linear SVM** classifier.

**Supported languages:** English, French, Spanish, Portuguese, Italian, Russian, Swedish, Malayalam, Dutch, Arabic, Turkish, German, Tamil, Danish, Kannada, Greek, Hindi.

---

## 🚀 Features

- Detects language from free-form text input
- Character-level TF-IDF (2–5 n-grams) — works well even on short phrases and non-Latin scripts
- Tuned Linear SVM classifier (~98.6% test accuracy after hyperparameter search)
- Simple, clean Streamlit UI
- Pre-trained model artifacts included — no retraining required to run the app

---

## 🛠️ Tech Stack

| Component        | Tool/Library        |
|-------------------|---------------------|
| Language           | Python              |
| ML Framework       | scikit-learn        |
| Text Vectorization  | TF-IDF (char n-grams)|
| Model               | LinearSVC (SVM)     |
| Web App             | Streamlit           |
| Model Persistence   | joblib              |
| Data Handling        | pandas, numpy      |
| Visualization        | matplotlib         |

---

## 🧠 Model Workflow

The full training workflow lives in [`notebook/Language_Detection.ipynb`](notebook/Language_Detection.ipynb):

1. **Load & clean data** – read `dataset/Language Detection.csv`, drop duplicates, check for nulls
2. **Explore** – inspect class distribution across the 17 languages
3. **Preprocess text** – lowercase, whitespace normalization (`clean_text`)
4. **Encode labels** – `LabelEncoder` on the `Language` column
5. **Vectorize text** – `TfidfVectorizer(analyzer="char", ngram_range=(2,5))`
6. **Train/test split** – 80/20 split (`random_state=42`)
7. **Model comparison** – Logistic Regression, Multinomial Naive Bayes, and SVM were compared
8. **Hyperparameter tuning** – `GridSearchCV` over SVM's `C` (best: `C=0.1`)
9. **Cross-validation** – 5-fold CV to confirm stability
10. **Persist artifacts** – model, vectorizer, and label encoder saved via `joblib`

### 📊 Model Performance

| Algorithm                | Accuracy |
|---------------------------|----------|
| Logistic Regression        | 95.23%   |
| Multinomial Naive Bayes    | 95.23%   |
| Support Vector Machine (SVM)| 96.84%  |
| **SVM (tuned, `C=0.1`)**    | **98.59%** |

5-fold cross-validation average accuracy: **98.52%**

---

## 📂 Project Structure

```
LanguageDetect-AI/
│
├── app.py                          # Streamlit app
├── language_detection_model.pkl    # Trained SVM model
├── tfidf_vectorizer.pkl            # Fitted TF-IDF vectorizer
├── label_encoder.pkl               # Fitted label encoder
│
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── Language Detection.csv
│
├── notebook/
│   └── Language_Detection.ipynb    # Full training workflow
│
├── screenshots/
│   ├── home.png
│   ├── prediction.png
│   └── accuracy.png
│
└── assets/
    └── logo.png                    # (optional)
```

---

## ⚙️ Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/LanguageDetect-AI.git
   cd LanguageDetect-AI
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

5. Open the local URL Streamlit prints (usually `http://localhost:8501`) in your browser.

---

## 🖼️ Screenshots

> Add your app screenshots to the `screenshots/` folder using the filenames below — this section will render them automatically once added.

| Home | Prediction | Accuracy |
|------|------------|----------|
| ![Home](screenshots/home.png) | ![Prediction](screenshots/prediction.png) | ![Accuracy](screenshots/accuracy.png) |

---

## 🔁 Retraining the Model

If you want to retrain on new/updated data:

1. Update `dataset/Language Detection.csv`
2. Run through `notebook/Language_Detection.ipynb`
3. The final cell re-saves `language_detection_model.pkl`, `tfidf_vectorizer.pkl`, and `label_encoder.pkl` — replace the ones in the project root with the new versions

---

## 📄 License

This project is open-source and available for personal and educational use.

---

## 🙋 Author

Built by Kannan.
