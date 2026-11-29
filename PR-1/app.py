
import streamlit as st
import joblib
import nltk
import pandas as pd
from nltk.tokenize import wordpunct_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nlp_utils import clean_text, heuristic_sentiment

st.set_page_config(page_title="Airline Tweet Sentiment Analyzer")

@st.cache_resource
def load_model():
    return joblib.load("sentiment_model.joblib")

@st.cache_resource
def load_vader():
    return SentimentIntensityAnalyzer()

model = load_model()
vader = load_vader()

st.title("✈️ Airline Tweet Sentiment Analyzer")
st.sidebar.title("About")
st.sidebar.write("Analyze airline customer feedback using NLP.")

text = st.text_area("Enter your airline tweet:")

st.write("### Example Tweets")

c1, c2, c3 = st.columns(3)

if c1.button("Positive"):
    text = "The flight was excellent and the staff was great!"

if c2.button("Negative"):
    text = "My flight was delayed and service was terrible!"

if c3.button("Neutral"):
    text = "My flight is scheduled for tomorrow."

method = st.selectbox(
    "Choose Approach",
    ["Heuristic", "VADER", "ML Model"]
)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter a tweet.")

    elif len(text) > 5000:
        st.warning("Tweet is too long. Enter less than 5000 characters.")

    else:
        cleaned = clean_text(text)

        if not cleaned:
            st.warning("Please enter valid text.")
        else:
            st.write("Cleaned Text:", cleaned)

            if method == "Heuristic":
                result = heuristic_sentiment(cleaned)
                st.write("Prediction:", result)

            elif method == "VADER":
                score = vader.polarity_scores(text)['compound']

                if score >= 0.05:
                    result = 'positive'
                elif score <= -0.05:
                    result = 'negative'
                else:
                    result = 'neutral'

                st.write("Prediction:", result)
                st.write("Compound Score:", score)

            else:
                result = model.predict([cleaned])[0]
                st.write("Prediction:", result)

                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba([cleaned])[0]

                    chart = pd.DataFrame({
                        "Probability": prob
                    }, index=model.classes_)

                    st.bar_chart(chart)

            if str(result).lower() == 'positive':
                st.success("Positive Sentiment")
            elif str(result).lower() == 'negative':
                st.error("Negative Sentiment")
            else:
                st.warning("Neutral Sentiment")

            with st.expander("Show POS Tags"):
                tags = nltk.pos_tag(wordpunct_tokenize(text))
                st.write(tags)
