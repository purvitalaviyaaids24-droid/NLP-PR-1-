# ✈️ Airline Tweet Sentiment Analyzer

Video Explanation Link : https://drive.google.com/drive/folders/1GHym0TOWu1HIgaXEwVObHUxqJaZKTZC3?usp=sharing

## 📌 Project Overview

The **Airline Tweet Sentiment Analyzer** is an NLP-based project that analyzes customer feedback from airline-related tweets and classifies sentiment into three categories:

- 😊 Positive
- 😐 Neutral
- 😞 Negative

The main objective of this project is to understand customer opinions and feedback using Natural Language Processing and Machine Learning techniques.

## 🎯 Project Objectives

- Analyze airline customer tweets.
- Perform text preprocessing and cleaning.
- Understand different NLP techniques.
- Apply sentiment analysis using multiple approaches.
- Train and evaluate machine learning models.
- Compare different feature extraction techniques.
- Build an interactive web application using Streamlit.

## 📂 Dataset Information

**Dataset Name:** Tweets.csv

- Total Records: 14,640
- Target Column: `airline_sentiment`
- Text Column: `text`
- Sentiment Classes: Positive, Negative, Neutral

The dataset contains customer tweets related to different airlines.

## 🛠️ Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- Gensim (Word2Vec)
- VADER Sentiment
- Streamlit
- Joblib

## ⚙️ Project Workflow

### 1. Data Understanding and EDA
- Loaded the airline tweet dataset.
- Checked missing values and duplicates.
- Analyzed sentiment distribution.
- Visualized airline-wise sentiment.
- Analyzed tweet length distribution.

### 2. Text Preprocessing
- Converted text into lowercase.
- Removed URLs and unnecessary characters.
- Removed punctuation and extra spaces.
- Performed tokenization.
- Removed stop words while preserving important negation words.

### 3. Sentiment Analysis Approaches

Implemented three approaches:

**Heuristic Approach**
- Used predefined positive and negative word lists.
- Identified sentiment using word matching.

**VADER Approach**
- Used VADER sentiment analyzer.
- Classified sentiment using compound scores.

**Machine Learning Approach**
- Trained machine learning models using labelled tweets.
- Compared different feature extraction and classification techniques.

### 4. Feature Extraction

Explored different text representation techniques:

- Bag of Words (BoW)
- TF-IDF
- Unigrams
- Bigrams
- Trigrams

### 5. Word Embeddings – Word2Vec

Implemented two Word2Vec architectures:

- CBOW (Continuous Bag of Words)
- Skip-gram

Also performed:
- Similar word exploration.
- Word similarity analysis.
- PCA visualization.
- Document vector creation.

### 6. Text Classification

Divided the dataset into:

- Training Data: 80%
- Testing Data: 20%

Compared the following models:

1. BoW + Multinomial Naive Bayes
2. BoW + Logistic Regression
3. TF-IDF Unigram + Logistic Regression
4. TF-IDF Bigram + Logistic Regression
5. Word2Vec + Logistic Regression

**Best Performing Model:**

TF-IDF Bigram + Logistic Regression

### 7. POS Tagging

Performed Part-of-Speech tagging using NLTK.

Analyzed:
- Nouns
- Verbs
- Adjectives
- Adverbs

Also compared full-text features with POS-filtered features using Logistic Regression.

### 8. Streamlit Web Application

Developed an interactive web application called **Airline Tweet Sentiment Analyzer**.

Application Features:

- Enter custom airline tweets.
- Select Heuristic, VADER, or ML Model.
- Predict customer sentiment.
- Display prediction results.
- Display ML model class probabilities.
- Explore POS tags.
- Handle empty and invalid inputs.

## 📊 Model Performance

The following results were obtained during model evaluation:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| BoW + Naive Bayes | 76.95% | 66.45% |
| BoW + Logistic Regression | 77.83% | 73.01% |
| TF-IDF Unigram + LR | 76.98% | 72.34% |
| **TF-IDF Bigram + LR** | **78.86%** | **73.69%** |
| Word2Vec + LR | 67.45% | 62.99% |

**Best Model:** TF-IDF Bigram + Logistic Regression

- Accuracy: 78.86%
- Macro F1 Score: 73.69%

Five-fold cross-validation:

- Mean Macro F1: 74.41%
- Standard Deviation: 0.57%

  Screenshots

  <img width="776" height="513" alt="image" src="https://github.com/user-attachments/assets/af924ad2-9e45-4049-9f28-364b64dbf684" />
  <img width="571" height="503" alt="image" src="https://github.com/user-attachments/assets/a7fda9d2-5474-43f0-8e32-94ae365260b0" />
  <img width="1025" height="610" alt="image" src="https://github.com/user-attachments/assets/8729065b-b931-4fca-be09-d359d54d6f9f" />
  <img width="853" height="464" alt="image" src="https://github.com/user-attachments/assets/e3fd77d2-3d8c-484d-afd6-f1d5d97ca436" />
  <img width="582" height="453" alt="image" src="https://github.com/user-attachments/assets/68244994-dbc7-43c5-aba6-ec5ae5487f67" />
  <img width="849" height="537" alt="image" src="https://github.com/user-attachments/assets/294db56f-cfee-45d7-b56e-fcc03d22aee3" />
  <img width="576" height="448" alt="image" src="https://github.com/user-attachments/assets/d0c5c31e-a2eb-469c-a6fb-65f59e526332" />

## 📁 Project Structure

```text
Airline-Sentiment-Analyzer/
│
├── app.py
├── nlp_utils.py
├── sentiment_model.joblib
├── requirements.txt
├── README.md
├── Tweets.csv
├── PR-1(code).ipynb
│
└── screenshots/
    ├── home.png
    ├── positive_prediction.png
    └── negative_prediction.png
```

## 🚀 Installation and Setup

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Open the project folder**

```bash
cd Airline-Sentiment-Analyzer
```

**Step 3: Install required libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the Streamlit application**

```bash
streamlit run app.py
```

**Step 5: Open the application**

```text
http://localhost:8501
```

## 🌐 Deployment

The application can be deployed using Streamlit Community Cloud.

1. Upload the project files to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub repository.
4. Select `app.py` as the main file.
5. Click Deploy.
6. Copy your public application URL.

## 🔍 Limitations

- Sarcasm and complex sentences can be difficult to classify.
- Informal language and spelling mistakes may affect predictions.
- Heuristic sentiment analysis depends on predefined word lists.
- Word2Vec averaging does not preserve word order.
- Predictions may not always represent the exact customer intention.

## 🔮 Future Improvements

- Implement advanced NLP models like BERT.
- Improve sarcasm and negation detection.
- Increase model accuracy through hyperparameter tuning.
- Add more airline-related training data.
- Improve the Streamlit dashboard and user experience.

## 👩‍💻 Author

**Purvi Talaviya**

Project: Airline Tweet Sentiment Analyzer

Domain: Natural Language Processing (NLP) & Machine Learning

---

⭐ If you find this project interesting, feel free to explore and improve it!
