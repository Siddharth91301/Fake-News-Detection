import requests
from bs4 import BeautifulSoup
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

# ── Load model & vectorizer ──────────────────────────────
model  = pickle.load(open('model.pkl', 'rb'))
tfidf  = pickle.load(open('tfidf.pkl', 'rb'))

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ── Clean text ───────────────────────────────────────────
def clean_text(text):
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words
             if w not in stop_words and len(w) > 2]
    return ' '.join(words)

# ── Predict ──────────────────────────────────────────────
def predict(text):
    cleaned    = clean_text(text)
    features   = tfidf.transform([cleaned])
    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]
    label      = '🔴 FAKE' if prediction == 1 else '✅ REAL'
    confidence = round(max(proba) * 100, 2)
    return label, confidence

# ── Fetch headlines from Google News RSS ─────────────────
def fetch_google_news(topic='technology'):
    url = f'https://news.google.com/rss/search?q={topic}&hl=en-US&gl=US&ceid=US:en'
    response = requests.get(url, timeout=10)
    soup     = BeautifulSoup(response.content, 'xml')
    items    = soup.findAll('item')[:10]   # Top 10 headlines

    headlines = []
    for item in items:
        title  = item.title.text
        link   = item.link.text
        headlines.append({'title': title, 'link': link})
    return headlines

# ── Main ─────────────────────────────────────────────────
if __name__ == '__main__':
    topic     = input("Enter news topic to search (e.g. politics, AI, health): ")
    headlines = fetch_google_news(topic)

    print(f"\n📰 Results for: '{topic}'\n")
    print("=" * 70)

    for i, news in enumerate(headlines, 1):
        label, confidence = predict(news['title'])
        print(f"{i}. {news['title']}")
        print(f"   Prediction : {label}  |  Confidence: {confidence}%")
        print(f"   Link       : {news['link']}")
        print()