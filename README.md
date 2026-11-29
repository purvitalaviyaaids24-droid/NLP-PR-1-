# NLP-PR-1-

Video Explanation Link : 

Airline Tweet Sentiment Analyzer
A Natural Language Processing (NLP) project that analyzes airline-related tweets and classifies their sentiment as positive, negative, or neutral. The project explores text preprocessing, traditional sentiment approaches, feature extraction, Word2Vec, machine-learning classification, POS tagging, and a Streamlit application.
Project Overview
The goal of this project is to understand customer opinions about airlines from short social-media messages. The notebook follows an end-to-end NLP workflow, from exploring the dataset to training and evaluating models, then preparing a Streamlit interface for interactive predictions.
Dataset
- File: Tweets.csv
- Number of records: 14,640
- Text column: text
- Target column: airline_sentiment
- Sentiment labels: negative, neutral, positive
The dataset also contains airline names and other metadata. The classification task uses the tweet text to predict the airline_sentiment label.
Place Tweets.csv in the project/notebook working directory before running the notebook.

Project Workflow
1. Data Understanding and Exploration
- Loaded the airline tweet dataset with Pandas.
- Checked dataset shape, columns, missing values, duplicates, and sample tweets.
- Explored sentiment counts, sentiment by airline, and tweet-length distribution.
- Reviewed examples of NLP challenges such as negation, sarcasm, slang, emojis, and short ambiguous messages.
2. Text Preprocessing
- Converted text to lowercase.
- Removed URLs, user mentions, numbers, and punctuation.
- Kept hashtag words while removing the # symbol.
- Removed extra whitespace.
- Tokenized text and removed English stop words while retaining negation words such as no, not, and never.
3. Baseline Sentiment Approaches
Explored and evaluated:
- A rule-based heuristic sentiment method using positive and negative word lists, with basic negation handling.
- VADER sentiment analysis using its compound score.
4. Feature Extraction
Studied and applied:
- Bag of Words (BoW)
- TF-IDF
- N-grams (unigrams, bigrams, and trigrams)
The notebook also compares vocabulary size and feature-matrix memory usage for different feature settings.
5. Word Embeddings
Trained Word2Vec models:
- CBOW: predicts a centre word from its surrounding context.
- Skip-gram: predicts surrounding context words from a centre word.
Explored similar words, word similarity, PCA visualization, and document vectors created by averaging word embeddings.
6. Text Classification
Used an 80/20 stratified train-test split:
- Training samples: 11,712
- Testing samples: 2,928
Compared these approaches:
- BoW + Multinomial Naive Bayes
- BoW + Logistic Regression
- TF-IDF unigram + Logistic Regression
- TF-IDF bigram + Logistic Regression
- Word2Vec Skip-gram document vectors + Logistic Regression
The baseline classification pipeline uses TF-IDF with unigrams and bigrams and Logistic Regression.
7. POS Tagging
Used NLTK to identify parts of speech, including nouns, verbs, adjectives, and adverbs. The notebook:
- Tags example airline tweets.
- Demonstrates ambiguous words in different contexts.
- Compares adjective, adverb, and verb proportions across sentiment groups.
- Builds a POS-filtered TF-IDF + Logistic Regression model and compares it with the full-text model.
8. Streamlit Application
The Streamlit app is designed to let a user:
- Enter an airline tweet.
- Choose a sentiment approach: Heuristic, VADER, or ML Model.
- View the predicted sentiment.
- View class probabilities for the ML model.
- Expand a section to view POS tags.
The ML model is saved with Joblib as sentiment_model.joblib. Helper functions are stored in nlp_utils.py.
Model Results
The following are the results recorded in the notebook's test-set evaluation:
Feature approach and classifier	Accuracy	Macro F1
BoW + Naive Bayes	0.7695	0.6645
BoW + Logistic Regression	0.7783	0.7301
TF-IDF unigram + Logistic Regression	0.7698	0.7234
TF-IDF bigram + Logistic Regression	0.7886	0.7369
Word2Vec + Logistic Regression	0.6745	0.6299


The best recorded model was TF-IDF bigram + Logistic Regression, with 78.86% accuracy and a 0.7369 Macro F1-score.

Five-fold stratified cross-validation on the training set for the selected pipeline gave:
- Mean Macro F1: 0.7441
- Standard deviation: 0.0057
The POS-filtered model achieved a Macro F1-score of 0.6470, compared with 0.7369 for the full-text TF-IDF bigram pipeline. In this experiment, filtering the text to selected POS categories reduced performance.

The heuristic and VADER methods recorded Macro F1-scores of 0.5099 and 0.4656 respectively in the notebook evaluation.
Project Structure
A suggested folder structure for running and sharing the application:
Airline-Sentiment-Analyzer/
├── app.py
├── nlp_utils.py
├── sentiment_model.joblib
├── requirements.txt
├── README.md
├── Tweets.csv                 # Needed to rerun the notebook; not needed by app.py
├── PR-1(code).ipynb           # Project notebook
└── screenshots/
    └── app-screenshots.png
Only include files that you have actually created. The notebook and Tweets.csv are needed to reproduce the analysis; the Streamlit app uses the saved model and helper module.
Installation
1. Clone or download this repository.
2. Open a terminal in the project folder.
3. (Recommended) Create and activate a virtual environment.
4. Install the packages listed in requirements.txt.
python -m venv .venv
On Windows:
.venv\Scripts\activate
Install dependencies:
pip install -r requirements.txt
If you are running the notebook from scratch, make sure Tweets.csv is available in the notebook's working directory. The notebook also trains Word2Vec with Gensim, so install it if it is not already present:
pip install gensim
NLTK POS tagging requires the English averaged-perceptron tagger data. If it is not already available, run this once in Python:
import nltk
nltk.download("averaged_perceptron_tagger_eng")
Run the Streamlit App
Make sure these files are in the same folder:
- app.py
- nlp_utils.py
- sentiment_model.joblib
Then run:
python -m streamlit run app.py
Streamlit will show a local URL in the terminal, usually http://localhost:8501. Open that address in a browser.
Deployment
The app can be deployed using Streamlit Community Cloud:
1. Push app.py, nlp_utils.py, sentiment_model.joblib, requirements.txt, and this README to a GitHub repository.
2. Open Streamlit Community Cloud.
3. Connect GitHub and select the repository and branch.
4. Set app.py as the main file.
5. Deploy the application.
Keep the scikit-learn version in requirements.txt compatible with the version used to train and save sentiment_model.joblib.
Limitations
- Sentiment models can misunderstand sarcasm, slang, misspellings, mixed opinions, and airline-specific context.
- The heuristic method depends on a small manually selected word list.
- VADER is a general social-media sentiment tool and may not understand every airline-specific expression.
- Word2Vec document vectors are created by averaging word vectors, which loses word order and some contextual information.
- The POS-filtered experiment performed worse than the full-text model on this test split.
- Predictions are estimates and should not be treated as perfect interpretations of a customer's intent.
Future Improvements
- Add more domain-specific training examples.
- Improve handling of negation, slang, sarcasm, and spelling variations.
- Tune model hyperparameters and evaluate on additional data.
- Explore contextual embedding models such as BERT.
- Add stronger automated tests and monitor prediction quality after deployment.
Technologies Used
- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- NLTK
- Gensim / Word2Vec
- Scikit-learn
- VADER Sentiment
- Streamlit
- Joblib
Author
Purvi Talaviya
