import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import json

API_KEY = "YOUR_NEWSAPI_KEY_HERE"  # <-- put your NewsAPI key here
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA"]


def fetch_headlines(ticker: str):
    query = f"{ticker} stock"
    url = (
        "https://newsapi.org/v2/everything?"
        f"q={query}&language=en&sortBy=publishedAt&pageSize=20&apiKey={API_KEY}"
    )
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    data = r.json()
    return [a["title"] for a in data.get("articles", [])]


def main():
    analyzer = SentimentIntensityAnalyzer()
    scores = {}

    for t in TICKERS:
        print(f"\nFetching news for {t}...")
        try:
            titles = fetch_headlines(t)
            if not titles:
                scores[t] = {"score": 0.0, "label": "Neutral"}
                print("No headlines, defaulting to Neutral.")
                continue

            vals = [analyzer.polarity_scores(h)["compound"] for h in titles]
            avg = sum(vals) / len(vals)
            if avg > 0.1:
                label = "Positive"
            elif avg < -0.1:
                label = "Negative"
            else:
                label = "Neutral"

            scores[t] = {"score": avg, "label": label}
            print(f"{t}: {label} ({avg:.3f})")

        except Exception as e:
            print(f"Error for {t}: {e}")
            scores[t] = {"score": 0.0, "label": "Neutral"}

    with open("news_sentiment.json", "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)

    print("\n✔ Wrote news_sentiment.json")


if __name__ == "__main__":
    main()
