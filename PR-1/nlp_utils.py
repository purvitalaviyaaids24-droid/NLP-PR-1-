
import re

positive = ['good', 'great', 'excellent', 'happy', 'love', 'best',
            'thanks', 'wonderful', 'amazing']

negative = ['bad', 'worst', 'delayed', 'cancelled', 'rude',
            'poor', 'angry', 'hate', 'terrible']

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def heuristic_sentiment(text):
    words = clean_text(text).split()

    pos = sum(w in positive for w in words)
    neg = sum(w in negative for w in words)

    if pos > neg:
        return 'positive'
    elif neg > pos:
        return 'negative'
    return 'neutral'
