import io
import json
import os
from datetime import datetime, timezone
import mplfinance as mpf
import numpy as np
import pandas as pd
import requests
from tvDatafeed import TvDatafeed, Interval

CONFIG_FILE = "bot_config.json"
ALERTS_FILE = "last_alerts.json"
STATS_FILE = "weekly_stats.json"
SCOREBOARD_FILE = "scoreboard.txt"

INTERVAL_MAP = {
    "M5": Interval.in_5_minute,
    "M15": Interval.in_15_minute,
    "M30": Interval.in_30_minute,
    "H1": Interval.in_1_hour,
}

DEFAULT_CONFIG = {
    "exchange": "OANDA",
    "pairs": ["XAUUSD", "EURUSD", "USDJPY"],
    "active_pairs": ["XAUUSD", "EURUSD", "USDJPY"],
    "timeframes": ["M5", "M15", "M30", "H1"],
    "active_timeframes": ["M5", "M30", "H1"],
    "notify_entry": True,
    "notify_exit": True,
    "send_chart_image": True,
    "lot_size": 0.01,
    "frama_length": 26,
    "frama_distance": 1.5,
    "ema_length": 200,
    "swing_lookback": 10,
}


def load_json(path, default_val):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default_val


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def calculate_profit_usd(pair, direction, entry_price, exit_price, lots):
    diff = (exit_price - entry_price) if direction == "BUY" else (entry_price - exit_price)
    if "XAU" in pair:
        return diff * 100.0 * lots
    elif "JPY" in pair:
        return (diff * 100000.0 * lots) / exit_price
    else:
        return diff * 100000.0 * lots


def apply_frama_strategy(df, length=26, distance=1.5, ema_period=200, swing_lookback=10):
    if length % 2 != 0:
        length += 1
    half = length // 2

    hl2 = ((df["high"] + df["low"]) / 2.0).values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    frama = np.zeros(n)
    frama[:length] = hl2[:length]

    for i in range(length, n):
        n3 = (np.max(high[i - length + 1 : i + 1]) - np.min(low[i - length + 1 : i + 1])) / length
        n1 = (np.max(high[i - half + 1 : i + 1]) - np.min(low[i - half + 1 : i + 1])) / half
        n2 = (np.max(high[i - length + 1 : i - half + 1]) - np.min(low[i - length + 1 : i - half + 1])) / half

        if n1 > 0 and n2 > 0 and n3 > 0:
            dimen = (np.log(n1 + n2) - np.log(n3)) / np.log(2.0)
        else:
            dimen = 1.0

        alpha = np.clip(np.exp(-4.6 * (dimen - 1.0)), 0.01, 1.0)
        frama[i] = alpha * hl2[i] + (1.0 - alpha) * frama[i - 1]

    df["frama"] = frama
    hl_range = (df["high"] - df["low"]).ewm(span=length, adjust=False).mean()
    df["upper_band"] = df["frama"] + (hl_range * distance)
    df["lower_band"] = df["frama"] - (hl_range * distance)
    df["ema200"] = df["close"].ewm(span=ema_period, adjust=False).mean()

    state = np.zeros(n)
    for i in range(1, n):
        if close[i] > df["upper_band"].iloc[i]:
            state[i] = 1
        elif close[i] < df["lower_band"].iloc[i]:
            state[i] = -1
        else:
            state[i] = state[i - 1]
    df["state"] = state

    df["buy_signal"] = (df["state"] == 1) & (df["state"].shift(1) != 1) & (df["close"] > df["ema200"])
    df["sell_signal"] = (df["state"] == -1) & (df["state"].shift(1) != -1) & (df["close"] < df["ema200"])
    df["exit_long"] = (df["state"] == -1) & (df["state"].shift(1) == 1)
    df["exit_short"] = (df["state"] == 1) & (df["state"].shift(1) == -1)
    df["swing_low"] = df["low"].rolling(swing_lookback).min()
    df["swing_high"] = df["high"].rolling(swing_lookback).max()
    return df


def generate_chart_snapshot(df_slice, exchange, pair, tf_name):
    plot_data = df_slice.tail(70).copy()
    plot_data.set_index("time", inplace=True)
    plot_data.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        },
        inplace=True,
    )

    apds = [
        mpf.make_addplot(plot_data["upper_band"], color="#00e676", width=1.1),
        mpf.make_addplot(plot_data["lower_band"], color="#2979ff", width=1.1),
        mpf.make_addplot(plot_data["ema200"], color="#ff9100", width=1.5),
    ]

    buf = io.BytesIO()
    mpf.plot(
        plot_data,
        type="candle",
        style="nightclouds",
        title=f"{exchange}:{pair} ({tf_name}) - FRAMA Channel + 200 EMA",
        addplot=apds,
        volume=False,
        figsize=(9, 4.5),
        savefig=dict(fname=buf, dpi=120, bbox_inches="tight"),
    )
    buf.seek(0)
    return buf


def send_telegram(token, chat_id, caption, df_slice=None, exchange="", pair="", tf_name="", send_img=True):
    if not token or not chat_id:
        print("Missing Telegram credentials in environment secrets.")
        return
    try:
        if send_img and df_slice is not None:
            img_buf = generate_chart_snapshot(df_slice, exchange, pair, tf_name)
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            r = requests.post(
                url,
                data={"chat_id": chat_id, "caption": caption, "parse_mode": "Markdown"},
                files={"photo": ("chart.png", img_buf, "image/png")},
                timeout=12,
            )
            print("Telegram photo status:", r.status_code)
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            r = requests.post(
                url,
                data={"chat_id": chat_id, "text": caption, "parse_mode": "Markdown"},
                timeout=8,
            )
            print("Telegram text status:", r.status_code)
    except Exception as e:
        print("Telegram send error:", e)


def update_scoreboard(stats):
    trades = stats.get("trades", [])
    closed = [t for t in trades if t.get("status") == "CLOSED"]
    open_trades = [t for t in trades if t.get("status") == "OPEN"]
    total_pnl = sum(t.get("profit_usd", 0.0) for t in trades)
    wins = len([t for t in closed if t.get("profit_usd", 0.0) > 0])
    win_rate = (wins / len(closed) * 100.0) if closed else 0.0

    lines = [
        "=== FRAMA CHANNEL SCOREBOARD ===",
        f"Last Scan (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total Trades: {len(trades)} (Open: {len(open_trades)} | Closed: {len(closed)})",
        f"Closed Win Rate: {win_rate:.1f}%",
        f"Total Profit/Loss (USD): ${total_pnl:+.2f}",
        "================================",
    ]
    with open(SCOREBOARD_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    config = load_json(CONFIG_FILE, DEFAULT_CONFIG)
    last_alerts = load_json(ALERTS_FILE, {})
    stats = load_json(STATS_FILE, {"trades": []})

    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    tg_chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

    exchange = config.get("exchange", "OANDA")
    pairs = config.get("pairs", ["XAUUSD", "EURUSD", "USDJPY"])
    active_pairs = config.get("active_pairs", pairs)
    timeframes = config.get("timeframes", ["M5", "M15", "M30", "H1"])
    active_tfs = config.get("active_timeframes", ["M5", "M30", "H1"])

    notify_entry = config.get("notify_entry", True)
    notify_exit = config.get("notify_exit", True)
    send_img = config.get("send_chart_image", True)
    lot_size = float(config.get("lot_size", 0.01))

    frama_len = int(config.get("frama_length", 26))
    frama_dist = float(config.get("frama_distance", 1.5))
    ema_len = int(config.get("ema_length", 200))
    swing_lb = int(config.get("swing_lookback", 10))

    tv = TvDatafeed()

    for pair in pairs:
        for tf_name in timeframes:
            interval = INTERVAL_MAP.get(tf_name)
            if not interval:
                continue

            try:
                df = tv.get_hist(symbol=pair, exchange=exchange, interval=interval, n_bars=300)
            except Exception as e:
                print(f"Fetch failed for {pair} {tf_name}: {e}")
                continue

            if df is None or len(df) < 210:
                print(f"Insufficient data for {pair} {tf_name}")
                continue

            df = df.reset_index()
            df.rename(columns={"datetime": "time"}, inplace=True)
            df["time"] = pd.to_datetime(df["time"])
            df = apply_frama_strategy(df, frama_len, frama_dist, ema_len, swing_lb)

            closed_bar = df.iloc[-2]
            live_price = float(df.iloc[-1]["close"])
            candle_time_str = str(closed_bar["time"])
            alert_key = f"{pair}_{tf_name}"

            for trade in stats["trades"]:
                if trade["status"] == "OPEN" and trade["pair"] == pair and trade["tf"] == tf_name:
                    if (trade["type"] == "BUY" and closed_bar["exit_long"]) or (
                        trade["type"] == "SELL" and closed_bar["exit_short"]
                    ):
                        exit_px = float(closed_bar["close"])
                        pnl = round(calculate_profit_usd(pair, trade["type"], trade["entry_price"], exit_px, lot_size), 2)
                        trade["status"] = "CLOSED"
                        trade["exit_price"] = exit_px
                        trade["exit_time"] = candle_time_str
                        trade["profit_usd"] = pnl

                        if notify_exit and pair in active_pairs and tf_name in active_tfs:
                            msg = (
                                f"🏁 *EXIT {trade['type']}: {exchange}:{pair} ({tf_name})*\n"
                                f"• Entry: `{trade['entry_price']}`\n"
                                f"• Exit (FRAMA Flip): `{exit_px}`\n"
                                f"• Est. Profit ({lot_size} lot): `${pnl:+.2f}`\n"
                                f"• Time: `{candle_time_str}`"
                            )
                            send_telegram(msg, tg_token, tg_chat_id, df, exchange, pair, tf_name, send_img)
                    else:
                        trade["profit_usd"] = round(
                            calculate_profit_usd(pair, trade["type"], trade["entry_price"], live_price, lot_size), 2
                        )

            sig_type = None
            sl_val = None
            if closed_bar["buy_signal"]:
                sig_type = "BUY"
                sl_val = float(closed_bar["swing_low"])
            elif closed_bar["sell_signal"]:
                sig_type = "SELL"
                sl_val = float(closed_bar["swing_high"])

            if sig_type and last_alerts.get(alert_key) != candle_time_str:
                last_alerts[alert_key] = candle_time_str
                entry_px = float(closed_bar["close"])
                decimals = 2 if "XAU" in pair else 5
                sl_rounded = round(sl_val, decimals)
                ema_rounded = round(float(closed_bar["ema200"]), decimals)

                stats["trades"].append(
                    {
                        "time": candle_time_str,
                        "pair": pair,
                        "tf": tf_name,
                        "type": sig_type,
                        "entry_price": entry_px,
                        "stop_loss": sl_rounded,
                        "exit_price": None,
                        "exit_time": None,
                        "status": "OPEN",
                        "profit_usd": 0.0,
                    }
                )

                if notify_entry and pair in active_pairs and tf_name in active_tfs:
                    emoji = "🟢" if sig_type == "BUY" else "🔴"
                    msg = (
                        f"{emoji} *{sig_type} ENTRY: {exchange}:{pair} ({tf_name})*\n"
                        f"• Entry Price: `{entry_px}`\n"
                        f"• Swing Stop Loss: `{sl_rounded}`\n"
                        f"• 200 EMA Filter: `{ema_rounded}`\n"
                        f"• Time: `{candle_time_str}`"
                    )
                    send_telegram(msg, tg_token, tg_chat_id, df, exchange, pair, tf_name, send_img)

    save_json(ALERTS_FILE, last_alerts)
    save_json(STATS_FILE, stats)
    update_scoreboard(stats)
    print("FRAMA scan completed successfully.")


if __name__ == "__main__":
    main()
