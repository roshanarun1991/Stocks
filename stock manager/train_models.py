import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Magnificent 7 (add more tickers if you want)
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA"]
TRAIN_PERIOD = "3y"  # history length for training


def ensure_close_1d(df: pd.DataFrame) -> pd.Series:
    """
    Force df['Close'] to a simple 1D float Series,
    even if yfinance returns a MultiIndex / wide DataFrame.
    """
    close = df["Close"]
    # If it's a DataFrame with multiple columns, take the first column
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    # Now ensure it's 1D float series
    close = pd.Series(close.astype(float).values, index=df.index)
    return close


def calc_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Simple RSI implementation (no external TA libs)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def build_feature_frame(df: pd.DataFrame):
    """
    Feature set for next-day direction:
      - 1d, 3d, 5d, 10d returns
      - 5d & 10d volatility
      - 14-day RSI
    (No moving-average-based columns to avoid MultiIndex headaches.)
    """

    df = df.copy()

    # Ensure 1D Close
    df["Close"] = ensure_close_1d(df)

    # Returns (percent changes)
    df["ret_1d"] = df["Close"].pct_change()
    df["ret_3d"] = df["Close"].pct_change(3)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["ret_10d"] = df["Close"].pct_change(10)

    # Volatility (rolling std of daily returns)
    df["volatility_5"] = df["ret_1d"].rolling(5).std()
    df["volatility_10"] = df["ret_1d"].rolling(10).std()

    # RSI
    df["rsi_14"] = calc_rsi(df["Close"], window=14)

    # Target: next-day up (1) or down (0)
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # Drop any rows with NaNs (from rolling windows, etc.)
    df.dropna(inplace=True)

    feature_cols = [
        "ret_1d", "ret_3d", "ret_5d", "ret_10d",
        "volatility_5", "volatility_10",
        "rsi_14",
    ]

    X = df[feature_cols]
    y = df["target"]

    return X, y, feature_cols


def train_models():
    for ticker in TICKERS:
        print(f"\n=== Training model for {ticker} ===")
        df = yf.download(ticker, period=TRAIN_PERIOD, interval="1d")
        df.dropna(inplace=True)

        if df.empty:
            print(f"⚠ No data for {ticker}, skipping.")
            continue

        X, y, feature_cols = build_feature_frame(df)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, shuffle=False
        )

        model = RandomForestClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        print(f"{ticker} test accuracy: {acc:.2%}")

        joblib.dump(
            {"model": model, "features": feature_cols},
            f"model_{ticker}.pkl",
        )
        print(f"Saved model_{ticker}.pkl")


if __name__ == "__main__":
    train_models()
    print("\n✔ All models trained.")
