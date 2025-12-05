import yfinance as yf
import pandas as pd
import json
import joblib
from pathlib import Path

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA"]
DAYS_BACK = 90  # history length for charts
PREDICTION_LOG = "prediction_log.csv"


def ensure_1d(df: pd.DataFrame, col_name: str) -> pd.Series:
    col = df[col_name]
    if isinstance(col, pd.DataFrame):
        col = col.iloc[:, 0]
    return pd.Series(col.values, index=df.index)


def calc_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def build_features_for_export(df: pd.DataFrame, feature_cols):
    df = df.copy()
    df["Close"] = ensure_1d(df, "Close").astype(float)

    df["ret_1d"] = df["Close"].pct_change()
    df["ret_3d"] = df["Close"].pct_change(3)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["ret_10d"] = df["Close"].pct_change(10)

    df["volatility_5"] = df["ret_1d"].rolling(5).std()
    df["volatility_10"] = df["ret_1d"].rolling(10).std()

    df["rsi_14"] = calc_rsi(df["Close"], window=14)

    df.dropna(inplace=True)

    feature_df = df[feature_cols]
    latest_features = feature_df.tail(1)

    return df, latest_features


def derive_signal_and_rating(row: pd.Series, prob_up: float):
    """
    Combine technical context + model probability into:
      - human-readable signal text
      - categorical rating: Strong Buy / Buy / Hold / Sell / Strong Sell
    """
    parts = []

    ret_5d = float(row["ret_5d"])
    ret_10d = float(row["ret_10d"])
    vol_10 = float(row["volatility_10"])
    rsi_14 = float(row["rsi_14"])

    # Trend parts
    parts.append("5d momentum up" if ret_5d > 0 else "5d momentum down")
    parts.append("10d trend up" if ret_10d > 0 else "10d trend down")

    # Volatility
    parts.append("high volatility" if vol_10 > 0.03 else "low volatility")

    # RSI zone
    if rsi_14 > 70:
        parts.append("RSI overbought")
    elif rsi_14 < 30:
        parts.append("RSI oversold")
    else:
        parts.append("RSI neutral")

    # Rating from probability
    if prob_up >= 0.65:
        rating = "Strong Buy"
    elif prob_up >= 0.55:
        rating = "Buy"
    elif prob_up <= 0.35:
        rating = "Strong Sell"
    elif prob_up <= 0.45:
        rating = "Sell"
    else:
        rating = "Hold"

    signal_text = f"{rating}: " + ", ".join(parts)
    return signal_text, rating


def main():
    all_data = []
    log_rows = []  # <-- rows for prediction_log.csv

    for ticker in TICKERS:
        print(f"\nFetching {ticker}...")
        df = yf.download(ticker, period=f"{DAYS_BACK}d", interval="1d")
        df.dropna(inplace=True)
        if df.empty:
            print(f"⚠ No data for {ticker}, skipping.")
            continue

        model_path = Path(f"model_{ticker}.pkl")
        if not model_path.exists():
            print(f"⚠ {model_path.name} not found, skipping.")
            continue

        packed = joblib.load(model_path)
        model = packed["model"]
        feature_cols = packed["features"]

        feat_df, latest_feat = build_features_for_export(df, feature_cols)
        df = df.loc[feat_df.index]

        # Prediction
        prob_up = float(model.predict_proba(latest_feat)[0][1])
        direction = "UP" if prob_up >= 0.5 else "DOWN"

        # Signal + rating
        latest_row = feat_df.iloc[-1]
        signal_text, rating = derive_signal_and_rating(latest_row, prob_up)

        # Chart data (OHLC + volume)
        df_tail = df.tail(60)
        dates = [d.strftime("%Y-%m-%d") for d in df_tail.index]
        opens = ensure_1d(df_tail, "Open").astype(float).round(2).tolist()
        highs = ensure_1d(df_tail, "High").astype(float).round(2).tolist()
        lows = ensure_1d(df_tail, "Low").astype(float).round(2).tolist()
        closes = ensure_1d(df_tail, "Close").astype(float).round(2).tolist()
        volumes = ensure_1d(df_tail, "Volume").astype(int).tolist()

        # Prediction date = last available trading day in df
        prediction_date = df.index[-1].strftime("%Y-%m-%d")
        last_close = float(df["Close"].iloc[-1])

        # Add to JSON for dashboard
        stock_entry = {
            "symbol": ticker,
            "prediction": direction,
            "probUp": prob_up,
            "rating": rating,
            "dates": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volumes": volumes,
            "signal": signal_text,
            "sentiment": {
                "score": 0.0,
                "label": "Neutral",
            },
        }
        all_data.append(stock_entry)

        # Add to prediction log
        log_rows.append(
            {
                "date": prediction_date,      # trading day we made the prediction on
                "ticker": ticker,
                "prediction": direction,
                "prob_up": prob_up,
                "last_close": last_close,
            }
        )

    # Write JSON for dashboard
    with open("stock_data.json", "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)

    print(f"\n✅ Wrote stock_data.json with {len(all_data)} stocks")

    # Append to prediction_log.csv (create if missing)
    if log_rows:
        log_df = pd.DataFrame(log_rows)
        try:
            existing = pd.read_csv(PREDICTION_LOG)
            combined = pd.concat([existing, log_df], ignore_index=True)
        except FileNotFoundError:
            combined = log_df

        # Drop duplicates (same date + ticker) keeping latest
        combined = combined.drop_duplicates(subset=["date", "ticker"], keep="last")
        combined.to_csv(PREDICTION_LOG, index=False)
        print(f"📝 Updated {PREDICTION_LOG} with {len(log_rows)} rows")


if __name__ == "__main__":
    main()
