# Twitter Sentiment Analysis — NLP

A Natural Language Processing project that performs **multi-class sentiment classification** on Twitter data, comparing a classical TF-IDF + Logistic Regression baseline against an **Embedding-based Neural Network**.

---

## 📌 Project Overview

This project investigates how well machine learning models can classify the sentiment of informal, noisy social media text. Two fundamentally different NLP approaches are compared under identical conditions to determine which generalises better on real-world Twitter data.

**Dataset:** [Twitter Entity Sentiment Analysis (Kaggle)](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) — ~74,000 tweets  
**Task:** Multi-class Classification — Positive, Negative, Neutral, Irrelevant  
**Module:** Natural Language Processing

---

## 🧠 Models Built

### 1. Baseline — TF-IDF + Logistic Regression
- Text cleaned and normalised (lowercasing, URL/mention removal, punctuation stripping)
- TF-IDF vectorisation with bigrams (`ngram_range=(1,2)`, `max_features=10,000`)
- Logistic Regression with `multi_class="auto"`, `max_iter=1000`

### 2. Embedding-Based Neural Network
- Keras `Tokenizer` with vocabulary size of 20,000
- Padded sequences to fixed length of 50 tokens
- Architecture: `Embedding(100-dim)` → `GlobalAveragePooling1D` → `Dense(64, ReLU)` → `Dense(4, Softmax)`
- Trained for 10 epochs with 10% validation split

---

## 📊 Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression | Competitive | Good | Good |
| **Embedding + Neural Network** | **Higher** | **Better** | **Better** |

> ✅ The Embedding model outperformed the TF-IDF baseline overall, showing better semantic understanding of short, informal text.

---

## 🔧 Techniques Used

- **Text Preprocessing** — URL removal, mention stripping, hashtag normalisation, punctuation removal, lowercasing
- **TF-IDF Vectorisation** — Unigrams + Bigrams, document frequency filtering
- **Word Embeddings** — Learned 100-dimensional word vectors from scratch
- **Sequence Padding** — Fixed-length input for neural network compatibility
- **Label Encoding** — Mapping sentiment classes to integers
- **Evaluation** — Accuracy, Precision, Recall, F1-Score (macro & weighted), Confusion Matrix

---

## 📁 Files

```
twitter-sentiment-nlp.ipynb           # Full notebook with code, visualisations, and analysis
twitter_training.csv    # Dataset (download from Kaggle link above)
```

---

## 🚀 How to Run

```bash
# Install dependencies
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn

# Download the dataset from Kaggle:
# https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis
# Place twitter_training.csv in the same folder

# Open the notebook
jupyter notebook twitter-sentiment-nlp.ipynb
```

---

## 📚 Key Findings

1. **Even simple models can be competitive** — the TF-IDF + Logistic Regression baseline performed surprisingly well on this high-dimensional text data.
2. The **Embedding-based neural network** captured richer semantic patterns, leading to higher accuracy and F1-score.
3. **Macro-averaged F1** was prioritised over accuracy to fairly account for class imbalance across the four sentiment categories.
4. Short, informal tweets present unique NLP challenges (abbreviations, slang, missing punctuation) that preprocessing alone cannot fully address.

---

## 🛠️ Tech Stack

`Python` `scikit-learn` `TensorFlow` `Keras` `Pandas` `NumPy` `Matplotlib` `Seaborn`
