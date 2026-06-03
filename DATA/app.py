from flask import Flask, request, render_template_string
from scipy.sparse import csr_matrix
import pickle
import re
import nltk
import requests
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)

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
from scipy.sparse import csr_matrix

def predict(text):
    cleaned    = clean_text(text)
    features   = tfidf.transform([cleaned])
    features   = csr_matrix(features)        # ← only new line
    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]
    label      = 'FAKE' if prediction == 1 else 'REAL'
    confidence = round(max(proba) * 100, 2)
    return label, confidence

# ── Fetch from Google News ───────────────────────────────
def fetch_google_news(topic):
    url      = f'https://news.google.com/rss/search?q={topic}&hl=en-US&gl=US&ceid=US:en'
    response = requests.get(url, timeout=10)
    soup     = BeautifulSoup(response.content, 'xml')
    items    = soup.findAll('item')[:10]
    return [{'title': i.title.text, 'link': i.link.text} for i in items]

# ════════════════════════════════════════════════════════
#   HTML TEMPLATES
# ════════════════════════════════════════════════════════

MAIN_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fake News Detector</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', sans-serif;
            background: #0f0f1a; color: #fff;
            min-height: 100vh; display: flex;
            align-items: center; justify-content: center; padding: 20px;
        }
        .container {
            background: #1a1a2e; border-radius: 20px;
            padding: 40px; width: 100%; max-width: 700px;
            box-shadow: 0 0 40px rgba(99,102,241,0.2);
        }
        h1 {
            text-align: center; font-size: 2rem; margin-bottom: 8px;
            background: linear-gradient(135deg, #6366f1, #a855f7);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .subtitle { text-align:center; color:#888; margin-bottom:30px; }
        .nav {
            display: flex; justify-content: center;
            gap: 12px; margin-bottom: 28px;
        }
        .nav a {
            padding: 8px 20px; border-radius: 999px;
            background: #0f0f1a; color: #888;
            text-decoration: none; font-size: 0.9rem;
            border: 2px solid #2a2a4a; transition: all 0.2s;
        }
        .nav a.active, .nav a:hover {
            border-color: #6366f1; color: #fff;
        }
        textarea {
            width: 100%; height: 200px; background: #0f0f1a;
            border: 2px solid #2a2a4a; border-radius: 12px;
            color: #fff; font-size: 1rem; padding: 16px;
            resize: vertical; font-family: 'Segoe UI', sans-serif;
        }
        textarea:focus { outline: none; border-color: #6366f1; }
        textarea::placeholder { color: #555; }
        button {
            width: 100%; padding: 16px; margin-top: 16px;
            background: linear-gradient(135deg, #6366f1, #a855f7);
            color: white; border: none; border-radius: 12px;
            font-size: 1.1rem; font-weight: 600; cursor: pointer;
        }
        button:hover { opacity: 0.9; }
        .result {
            margin-top: 30px; padding: 24px;
            border-radius: 16px; text-align: center;
        }
        .result.fake { background:rgba(239,68,68,0.1); border:2px solid rgba(239,68,68,0.4); }
        .result.real { background:rgba(34,197,94,0.1);  border:2px solid rgba(34,197,94,0.4); }
        .result-emoji  { font-size: 3rem; margin-bottom: 10px; }
        .result-label  { font-size: 1.8rem; font-weight: 700; margin-bottom: 8px; }
        .fake .result-label { color: #ef4444; }
        .real .result-label { color: #22c55e; }
        .confidence-text { color: #aaa; font-size: 0.95rem; margin-bottom: 14px; }
        .bar-bg { background:#0f0f1a; border-radius:999px; height:12px; overflow:hidden; }
        .bar-fill { height:100%; border-radius:999px; }
        .fake .bar-fill { background: linear-gradient(90deg, #ef4444, #f97316); }
        .real .bar-fill { background: linear-gradient(90deg, #22c55e, #10b981); }
    </style>
</head>
<body>
<div class="container">
    <h1>📰 Fake News Detector</h1>
    <p class="subtitle">Paste any news article below and let AI decide</p>

    <div class="nav">
        <a href="/"      class="active">✏️ Paste News</a>
        <a href="/live"           >🌐 Live News</a>
    </div>

    <form method="POST">
        <textarea name="news"
            placeholder="Paste your news article or headline here..."
            required>{{ news_text or '' }}</textarea>
        <button type="submit">🔍 Analyze News</button>
    </form>

    {% if result %}
    <div class="result {{ result | lower }}">
        <div class="result-emoji">{{ '🔴' if result == 'FAKE' else '✅' }}</div>
        <div class="result-label">{{ result }} NEWS</div>
        <div class="confidence-text">Confidence: <strong>{{ confidence }}%</strong></div>
        <div class="bar-bg">
            <div class="bar-fill" style="width: {{ confidence }}%"></div>
        </div>
    </div>
    {% endif %}
</div>
</body>
</html>
"""

LIVE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Live News Checker</title>
    <style>
        * { margin:0; padding:0; box-sizing:border-box; }
        body {
            font-family: 'Segoe UI', sans-serif;
            background: #0f0f1a; color: #fff;
            min-height: 100vh; padding: 30px 20px;
        }
        .container { max-width: 800px; margin: 0 auto; }
        h1 {
            text-align: center; font-size: 2rem; margin-bottom: 8px;
            background: linear-gradient(135deg, #6366f1, #a855f7);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .subtitle { text-align:center; color:#888; margin-bottom:30px; }
        .nav {
            display: flex; justify-content: center;
            gap: 12px; margin-bottom: 28px;
        }
        .nav a {
            padding: 8px 20px; border-radius: 999px;
            background: #0f0f1a; color: #888;
            text-decoration: none; font-size: 0.9rem;
            border: 2px solid #2a2a4a; transition: all 0.2s;
        }
        .nav a.active, .nav a:hover { border-color: #6366f1; color: #fff; }
        .search-box { display:flex; gap:12px; margin-bottom:30px; }
        input {
            flex:1; padding:14px 18px; background:#1a1a2e;
            border:2px solid #2a2a4a; border-radius:12px;
            color:#fff; font-size:1rem;
        }
        input:focus { outline:none; border-color:#6366f1; }
        button {
            padding:14px 28px;
            background:linear-gradient(135deg,#6366f1,#a855f7);
            color:#fff; border:none; border-radius:12px;
            font-size:1rem; font-weight:600; cursor:pointer;
        }
        .card {
            background:#1a1a2e; border-radius:16px;
            padding:20px 24px; margin-bottom:16px;
            border:2px solid #2a2a4a;
        }
        .card.fake { border-color: rgba(239,68,68,0.4); }
        .card.real { border-color: rgba(34,197,94,0.4); }
        .card-title { font-size:1rem; font-weight:600; margin-bottom:10px; }
        .card-meta  { display:flex; align-items:center; gap:16px; flex-wrap:wrap; }
        .badge { padding:4px 14px; border-radius:999px; font-size:0.85rem; font-weight:700; }
        .badge.fake { background:rgba(239,68,68,0.2); color:#ef4444; }
        .badge.real { background:rgba(34,197,94,0.2); color:#22c55e; }
        .conf { color:#888; font-size:0.85rem; }
        .bar-bg { flex:1; background:#0f0f1a; border-radius:999px; height:8px; overflow:hidden; min-width:100px; }
        .bar-fill { height:100%; border-radius:999px; }
        .fake .bar-fill { background:linear-gradient(90deg,#ef4444,#f97316); }
        .real .bar-fill { background:linear-gradient(90deg,#22c55e,#10b981); }
        a.read { color:#6366f1; font-size:0.8rem; text-decoration:none; }
        a.read:hover { text-decoration:underline; }
    </style>
</head>
<body>
<div class="container">
    <h1>🌐 Live News Checker</h1>
    <p class="subtitle">Fetch real headlines and check if they're fake</p>

    <div class="nav">
        <a href="/"    >✏️ Paste News</a>
        <a href="/live" class="active">🌐 Live News</a>
    </div>

    <form method="POST">
        <div class="search-box">
            <input name="topic"
                   placeholder="Enter topic: politics, AI, health..."
                   value="{{ topic }}" required>
            <button type="submit">🔍 Fetch</button>
        </div>
    </form>

    {% for item in results %}
    <div class="card {{ 'fake' if 'FAKE' in item.label else 'real' }}">
        <div class="card-title">{{ item.title }}</div>
        <div class="card-meta">
            <span class="badge {{ 'fake' if 'FAKE' in item.label else 'real' }}">
                {{ '🔴 FAKE' if 'FAKE' in item.label else '✅ REAL' }}
            </span>
            <span class="conf">{{ item.confidence }}%</span>
            <div class="bar-bg">
                <div class="bar-fill" style="width:{{ item.confidence }}%"></div>
            </div>
            <a class="read" href="{{ item.link }}" target="_blank">Read article →</a>
        </div>
    </div>
    {% endfor %}
</div>
</body>
</html>
"""

# ════════════════════════════════════════════════════════
#   ROUTES
# ════════════════════════════════════════════════════════

@app.route('/', methods=['GET', 'POST'])
def home():
    result, confidence, news_text = None, None, None
    if request.method == 'POST':
        news_text          = request.form['news']
        result, confidence = predict(news_text)
    return render_template_string(MAIN_HTML,
                                  result=result,
                                  confidence=confidence,
                                  news_text=news_text)

@app.route('/live', methods=['GET', 'POST'])
def live_news():
    results, topic = [], ''
    if request.method == 'POST':
        topic     = request.form['topic']
        headlines = fetch_google_news(topic)
        for news in headlines:
            label, confidence = predict(news['title'])
            results.append({
                'title':      news['title'],
                'link':       news['link'],
                'label':      label,
                'confidence': confidence
            })
    return render_template_string(LIVE_HTML, results=results, topic=topic)

if __name__ == '__main__':
    app.run(debug=True)