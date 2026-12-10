import base64
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
from tvDatafeed import TvDatafeed, Interval

st.set_page_config(page_title="Mersinggun FRAMA Scanner", layout="wide")

CONFIG_FILE = "bot_config.json"
STATS_FILE = "weekly_stats.json"
SCOREBOARD_FILE = "scoreboard.txt"

PAIRS = ["XAUUSD", "EURUSD", "USDJPY"]
TIMEFRAMES = {
    "M5": Interval.in_5_minute,
    "M15": Interval.in_15_minute,
    "M30": Interval.in_30_minute,
    "H1": Interval.in_1_hour,
}


def load_json(path, default_val):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default_val


def push_config_to_github(new_config):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(new_config, f, indent=2)

    gh_token = st.secrets.get("GITHUB_TOKEN", "")
    gh_repo = st.secrets.get("GITHUB_REPO", "")
    if not gh_token or not gh_repo:
        return False, "Saved locally. Add GITHUB_TOKEN & GITHUB_REPO to Streamlit Secrets to sync cloud scanner."

    api_url = f"https://api.github.com/repos/{gh_repo}/contents/{CONFIG_FILE}"
    headers = {"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json"}

    get_resp = requests.get(api_url, headers=headers, timeout=8)
    sha = get_resp.json().get("sha") if get_resp.status_code == 200 else None

    content_b64 = base64.b64encode(json.dumps(new_config, indent=2).encode("utf-8")).decode("utf-8")
    payload = {"message": "Update bot_config.json from Streamlit dashboard", "content": content_b64}
    if sha:
        payload["sha"] = sha

    put_resp = requests.put(api_url, headers=headers, json=payload, timeout=8)
    if put_resp.status_code in (200, 201):
        return True, "Synced to GitHub! Background scanner will use these settings."
    return False, f"GitHub sync error: {put_resp.text}"


@st.cache_resource
def get_tv():
    return TvDatafeed()


def apply_frama_strategy(df, length=26, distance=1.5, ema_period=200):
    if length % 2 != 0:
        length += 1
    half = length // 2
    hl2 = ((df["high"] + df["low"]) / 2.0).values
    high, low, close = df["high"].values, df["low"].values, df["close"].values
    n = len(df)
    frama = np.zeros(n)
    frama[:length] = hl2[:length]

    for i in range(length, n):
        n3 = (np.max(high[i - length + 1 : i + 1]) - np.min(low[i - length + 1 : i + 1])) / length
        n1 = (np.max(high[i - half + 1 : i + 1]) - np.min(low[i - half + 1 : i + 1])) / half
        n2 = (np.max(high[i - length + 1 : i - half + 1]) - np.min(low[i - length + 1 : i - half + 1])) / half
        dimen = (np.log(n1 + n2) - np.log(n3)) / np.log(2.0) if (n1 > 0 and n2 > 0 and n3 > 0) else 1.0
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
    return df


config = load_json(CONFIG_FILE, {})
stats = load_json(STATS_FILE, {"trades": []})

st.sidebar.header("1. Notification Preferences")
notify_entry = st.sidebar.checkbox("Notify on ENTRY Signals", value=config.get("notify_entry", True))
notify_exit = st.sidebar.checkbox("Notify on EXIT Signals (FRAMA Flip)", value=config.get("notify_exit", True))
send_img = st.sidebar.checkbox("Attach Chart Image in Telegram", value=config.get("send_chart_image", True))

active_pairs = st.sidebar.multiselect("Pairs to Notify", PAIRS, default=config.get("active_pairs", PAIRS))
active_tfs = st.sidebar.multiselect(
    "Timeframes to Notify", list(TIMEFRAMES.keys()), default=config.get("active_timeframes", ["M5", "M30", "H1"])
)
exchange = st.sidebar.selectbox(
    "TradingView Exchange",
    ["OANDA", "FX_IDC", "FOREXCOM", "CAPITALCOM"],
    index=["OANDA", "FX_IDC", "FOREXCOM", "CAPITALCOM"].index(config.get("exchange", "OANDA")),
)
lot_size = st.sidebar.number_input("Lot Size per Trade", 0.01, 50.0, float(config.get("lot_size", 0.01)), 0.01)

if st.sidebar.button("Save Preferences to Scanner"):
    updated_cfg = {
        "exchange": exchange,
        "pairs": PAIRS,
        "active_pairs": active_pairs,
        "timeframes": list(TIMEFRAMES.keys()),
        "active_timeframes": active_tfs,
        "notify_entry": notify_entry,
        "notify_exit": notify_exit,
        "send_chart_image": send_img,
        "lot_size": lot_size,
        "frama_length": config.get("frama_length", 26),
        "frama_distance": config.get("frama_distance", 1.5),
        "ema_length": config.get("ema_length", 200),
        "swing_lookback": config.get("swing_lookback", 10),
    }
    ok, msg = push_config_to_github(updated_cfg)
    if ok:
        st.sidebar.success(msg)
    else:
        st.sidebar.info(msg)

st.sidebar.header("2. Live Graph Inspector")
chart_pair = st.sidebar.selectbox("Inspect Pair", PAIRS, index=0)
chart_tf = st.sidebar.selectbox("Inspect Timeframe", list(TIMEFRAMES.keys()), index=0)

st.title("Mersinggun — FRAMA Channel Multi-TF Dashboard")

st.subheader(f"1. Live TradingView Verification: {exchange}:{chart_pair} ({chart_tf})")
tv = get_tv()
try:
    raw_df = tv.get_hist(symbol=chart_pair, exchange=exchange, interval=TIMEFRAMES[chart_tf], n_bars=260)
except Exception:
    raw_df = None

if raw_df is not None and len(raw_df) >= 210:
    df = raw_df.reset_index().rename(columns={"datetime": "time"})
    df["time"] = pd.to_datetime(df["time"])
    df = apply_frama_strategy(
        df,
        length=config.get("frama_length", 26),
        distance=config.get("frama_distance", 1.5),
        ema_period=config.get("ema_length", 200),
    )
    plot_df = df.tail(120)
    last_bar = plot_df.iloc[-2]
    fmt = ".2f" if "XAU" in chart_pair else ".5f"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Closed Price", f"{last_bar['close']:{fmt}}")
    c2.metric("FRAMA Upper", f"{last_bar['upper_band']:{fmt}}")
    c3.metric("FRAMA Lower", f"{last_bar['lower_band']:{fmt}}")
    c4.metric("200 EMA", f"{last_bar['ema200']:{fmt}}")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.8, 0.2])
    fig.add_trace(go.Candlestick(x=plot_df["time"], open=plot_df["open"], high=plot_df["high"], low=plot_df["low"], close=plot_df["close"], name=chart_pair), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["time"], y=plot_df["upper_band"], line=dict(color="#00e676", width=1.5), name="FRAMA Upper"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["time"], y=plot_df["lower_band"], line=dict(color="#2979ff", width=1.5), fill="tonexty", fillcolor="rgba(41, 121, 255, 0.08)", name="FRAMA Lower"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["time"], y=plot_df["ema200"], line=dict(color="#ff9100", width=2), name="200 EMA"), row=1, col=1)

    buys = plot_df[plot_df["buy_signal"]]
    sells = plot_df[plot_df["sell_signal"]]
    fig.add_trace(go.Scatter(x=buys["time"], y=buys["low"], mode="markers", marker=dict(symbol="triangle-up", size=14, color="#00ff00"), name="BUY"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sells["time"], y=sells["high"], mode="markers", marker=dict(symbol="triangle-down", size=14, color="#ff1744"), name="SELL"), row=1, col=1)
    fig.add_trace(go.Bar(x=plot_df["time"], y=plot_df["volume"], marker_color="rgba(150,150,150,0.4)", name="Volume"), row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, template="plotly_dark", height=580, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Loading TradingView chart data... click Rerun if guest rate limit occurred.")

st.subheader("2. Scanner Scoreboard & Profit Per Trade")
if os.path.exists(SCOREBOARD_FILE):
    with open(SCOREBOARD_FILE, "r", encoding="utf-8") as f:
        st.code(f.read())

trades = stats.get("trades", [])
if trades:
    trades_df = pd.DataFrame(trades)
    st.metric("Total Session Profit / Loss (USD)", f"${trades_df['profit_usd'].sum():,.2f}")
    st.dataframe(trades_df, use_container_width=True, hide_index=True)
else:
    st.info("No trades logged yet. Trigger a manual run in GitHub Actions to initialize.")
