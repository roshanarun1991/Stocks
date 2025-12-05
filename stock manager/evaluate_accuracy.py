import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta


LOG_FILE = "prediction_log.csv"


def get_next_day_direction(ticker: str, pred_date_str: str):
    """
    For a given ticker and prediction date (YYYY-MM-DD),
    fetch close on that date and the next trading day,
    then return ("UP" or "DOWN", actual_next_close).
    """
    pred_date = datetime.strptime(pred_date_str, "%Y-%m-%d").date()
    start = pred_date - timedelta(days=2)
    end = pred_date + timedelta(days=7)  # buffer for weekends/holidays

    df = yf.download(ticker, start=start.isoformat(), end=end.isoformat(), interval="1d")
    if df.empty or "Close" not in df.columns:
        return None, None

    closes = df["Close"]
    # Find index of pred_date in trading days
    trading_days = [d.date() for d in closes.index]
    if pred_date not in trading_days:
        # If we don't find that date (maybe holiday), skip
        return None, None

    idx = trading_days.index(pred_date)
    if idx + 1 >= len(trading_days):
        # No next trading day yet
        return None, None

    close_today = float(closes.iloc[idx])
    close_next = float(closes.iloc[idx + 1])

    direction = "UP" if close_next > close_today else "DOWN"
    return direction, close_next


def main():
    try:
        log_df = pd.read_csv(LOG_FILE)
    except FileNotFoundError:
        print(f"❌ {LOG_FILE} not found. Run export_stock_data.py first.")
        return

    if log_df.empty:
        print("❌ prediction_log.csv is empty.")
        return

    log_df = log_df.copy()
    log_df["actual_dir"] = None
    log_df["actual_next_close"] = None
    log_df["correct"] = None

    print(f"Loaded {len(log_df)} logged predictions.")

    # Evaluate each row
    for idx, row in log_df.iterrows():
        ticker = row["ticker"]
        date_str = row["date"]
        pred_dir = row["prediction"]

        actual_dir, actual_next_close = get_next_day_direction(ticker, date_str)
        if actual_dir is None:
            # Could be weekend / very recent date
            continue

        log_df.at[idx, "actual_dir"] = actual_dir
        log_df.at[idx, "actual_next_close"] = actual_next_close
        log_df.at[idx, "correct"] = int(actual_dir == pred_dir)

    # Drop rows where we couldn't compute actual yet
    evaluated = log_df.dropna(subset=["actual_dir"])
    if evaluated.empty:
        print("No rows have a next trading day yet. Try again tomorrow.")
        return

    # Overall accuracy
    overall_acc = evaluated["correct"].mean()
    print(f"\n🔍 Overall accuracy: {overall_acc:.2%} "
          f"over {len(evaluated)} evaluated predictions.")

    # Per-ticker accuracy
    print("\nPer-ticker accuracy:")
    by_ticker = evaluated.groupby("ticker")["correct"].mean().sort_values(ascending=False)
    for ticker, acc in by_ticker.items():
        count = evaluated[evaluated["ticker"] == ticker].shape[0]
        print(f"  {ticker}: {acc:.2%} over {count} predictions")

    # Save updated log with actuals
    evaluated.to_csv("prediction_log_with_actuals.csv", index=False)
    print("\n📝 Saved prediction_log_with_actuals.csv with actual results.")


if __name__ == "__main__":
    main()
