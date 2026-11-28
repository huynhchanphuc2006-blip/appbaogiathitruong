from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="VN Market & Crypto Terminal - Cổ Phiếu, Trái Phiếu & Coin",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { height: 50px; font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 1. MODULE DỮ LIỆU CỔ PHIẾU VIỆT NAM
# ==========================================
def generate_fallback_history(symbol: str, days: int = 90) -> pd.DataFrame:
  base_prices = {
      "VCB": 92.5,
      "BID": 48.2,
      "CTG": 35.8,
      "TCB": 24.5,
      "MBB": 25.1,
      "FPT": 44.6,
      "MWG": 64.5,
      "PNJ": 98.0,
      "HPG": 19.9,
      "HSG": 20.8,
      "SSI": 26.5,
      "VND": 15.2,
      "VCI": 34.8,
      "VNM": 66.2,
      "MSN": 68.5,
      "VIC": 41.2,
      "VHM": 43.0,
      "GAS": 68.0,
  }
  seed = sum(ord(c) for c in symbol)
  rng = np.random.default_rng(seed)
  dates = pd.bdate_range(end=datetime.now(), periods=days)
  start_price = base_prices.get(symbol, 50.0)
  returns = rng.normal(0.0008, 0.016, size=days)
  closes = start_price * np.cumprod(1 + returns)
  opens = np.roll(closes, 1)
  opens[0] = start_price * (1 + rng.normal(0, 0.005))
  highs = np.maximum(opens, closes) * (1 + rng.uniform(0.002, 0.018, size=days))
  lows = np.minimum(opens, closes) * (1 - rng.uniform(0.002, 0.018, size=days))
  volumes = rng.integers(1_200_000, 15_000_000, size=days)

  return pd.DataFrame({
      "time": dates,
      "open": np.round(opens, 2),
      "high": np.round(highs, 2),
      "low": np.round(lows, 2),
      "close": np.round(closes, 2),
      "volume": volumes,
  })


@st.cache_data(ttl=120)
def fetch_vndirect_history(symbol: str, days: int = 90) -> pd.DataFrame | None:
  end_ts = int(datetime.now().timestamp())
  start_ts = int((datetime.now() - timedelta(days=days + 20)).timestamp())
  url = (
      "https://dchart-api.vndirect.com.vn/dchart/history"
      f"?resolution=D&symbol={symbol.upper()}&from={start_ts}&to={end_ts}"
  )
  headers = {"User-Agent": "Mozilla/5.0"}

  try:
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    if data.get("s") != "ok" or not data.get("t"):
      return None

    df = pd.DataFrame({
        "time": [datetime.fromtimestamp(int(t)) for t in data["t"]],
        "open": [round(float(x), 2) for x in data["o"]],
        "high": [round(float(x), 2) for x in data["h"]],
        "low": [round(float(x), 2) for x in data["l"]],
        "close": [round(float(x), 2) for x in data["c"]],
        "volume": [int(x) for x in data["v"]],
    })
    return df.tail(days).reset_index(drop=True)
  except Exception:
    return None


@st.cache_data(ttl=60)
def get_stock_history(symbol: str, days: int = 90):
  df_real = fetch_vndirect_history(symbol, days=days)
  if df_real is not None and not df_real.empty:
    return df_real, False
  return generate_fallback_history(symbol, days=days), True


@st.cache_data(ttl=60)
def get_watchlist_quotes(symbols: list):
  data = []
  is_demo_any = False
  for sym in symbols:
    df, is_demo = get_stock_history(sym, days=10)
    if is_demo:
      is_demo_any = True
    if not df.empty and len(df) >= 2:
      latest = df.iloc[-1]
      prev = df.iloc[-2]
      close_price = float(latest["close"])
      prev_close = float(prev["close"])
      change = close_price - prev_close
      pct_change = (change / prev_close) * 100 if prev_close else 0.0

      data.append({
          "Mã CK": sym,
          "Giá Khớp": round(close_price, 2),
          "Thay đổi": round(change, 2),
          "% Thay đổi": round(pct_change, 2),
          "Cao nhất": round(float(latest["high"]), 2),
          "Thấp nhất": round(float(latest["low"]), 2),
          "Khối lượng": int(latest["volume"]),
      })
  return pd.DataFrame(data), is_demo_any


# ==========================================
# 2. MODULE DỮ LIỆU CRYPTO TỪ TRADINGVIEW
# ==========================================
def rating_label(score: float | None) -> str:
  if score is None:
    return "Trung lập"
  if score >= 0.5:
    return "🟢 Mua mạnh"
  if score >= 0.1:
    return "🟢 Mua"
  if score <= -0.5:
    return "🔴 Bán mạnh"
  if score <= -0.1:
    return "🔴 Bán"
  return "🟡 Trung lập"


@st.cache_data(ttl=30)
def fetch_tradingview_crypto(coins: list) -> pd.DataFrame:
  """
    Gọi trực tiếp TradingView Scanner API (/crypto/scan) để lấy giá, % thay đổi 24h,
    high/low, volume và tín hiệu kỹ thuật theo thời gian thực.
    """
  tickers = [f"BINANCE:{c.upper()}USDT" for c in coins]
  url = "https://scanner.tradingview.com/crypto/scan"
  payload = {
      "symbols": {"tickers": tickers, "query": {"types": []}},
      "columns": [
          "name",
          "close",
          "change",
          "change_abs",
          "high",
          "low",
          "volume",
          "Recommend.All",
      ],
  }
  headers = {
      "User-Agent": "Mozilla/5.0",
      "Content-Type": "application/json",
      "Origin": "https://www.tradingview.com",
      "Referer": "https://www.tradingview.com/",
  }

  try:
    resp = requests.post(url, json=payload, headers=headers, timeout=10)
    resp.raise_for_status()
    result = resp.json()
    rows = []
    for item in result.get("data", []):
      d = item.get("d", [])
      if len(d) >= 8 and d[1] is not None:
        raw_name = str(d[0]).replace("USDT", "")
        price = float(d[1])
        pct = float(d[2]) if d[2] is not None else 0.0
        chg = float(d[3]) if d[3] is not None else 0.0
        high = float(d[4]) if d[4] is not None else price
        low = float(d[5]) if d[5] is not None else price
        vol = float(d[6]) if d[6] is not None else 0.0
        rec = d[7]

        rows.append({
            "Coin": raw_name,
            "Cặp GD": f"{raw_name}/USDT",
            "Giá (USDT)": price,
            "Biến động ($)": chg,
            "% 24h": pct,
            "Cao 24h": high,
            "Thấp 24h": low,
            "KL 24h": vol,
            "Tín hiệu TV": rating_label(rec),
        })
    return pd.DataFrame(rows)
  except Exception:
    return pd.DataFrame()


@st.cache_data(ttl=120)
def fetch_crypto_ohlc(coin: str, days: int = 90) -> pd.DataFrame:
  """Lấy nến lịch sử ngày (1D) của Crypto qua CryptoCompare public endpoint (không bị chặn IP Mỹ)"""
  url = (
      "https://min-api.cryptocompare.com/data/v2/histoday"
      f"?fsym={coin.upper()}&tsym=USD&limit={days}"
  )
  try:
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    data = resp.json().get("Data", {}).get("Data", [])
    if not data:
      return pd.DataFrame()

    df = pd.DataFrame({
        "time": [datetime.fromtimestamp(int(x["time"])) for x in data],
        "open": [float(x["open"]) for x in data],
        "high": [float(x["high"]) for x in data],
        "low": [float(x["low"]) for x in data],
        "close": [float(x["close"]) for x in data],
        "volume": [float(x["volumeto"]) for x in data],
    })
    return df
  except Exception:
    return pd.DataFrame()


# ==========================================
# 3. MODULE DỮ LIỆU TRÁI PHIẾU VIỆT NAM
# ==========================================
def get_bond_market_data():
  bonds = [
      {
          "Mã TP": "TD2434022",
          "Tổ chức phát hành": "Kho bạc Nhà nước",
          "Loại": "Chính phủ",
          "Kỳ hạn": "10 năm",
          "Lãi suất danh nghĩa (%)": 2.85,
          "Lợi suất đáo hạn YTM (%)": 2.92,
          "Mệnh giá (VNĐ)": 100000,
          "Đáo hạn": "2034-05-15",
      },
      {
          "Mã TP": "TD2439031",
          "Tổ chức phát hành": "Kho bạc Nhà nước",
          "Loại": "Chính phủ",
          "Kỳ hạn": "15 năm",
          "Lãi suất danh nghĩa (%)": 3.05,
          "Lợi suất đáo hạn YTM (%)": 3.12,
          "Mệnh giá (VNĐ)": 100000,
          "Đáo hạn": "2039-08-20",
      },
      {
          "Mã TP": "VCB123001",
          "Tổ chức phát hành": "Ngân hàng Vietcombank",
          "Loại": "Ngân hàng",
          "Kỳ hạn": "7 năm",
          "Lãi suất danh nghĩa (%)": 6.40,
          "Lợi suất đáo hạn YTM (%)": 6.55,
          "Mệnh giá (VNĐ)": 100000,
          "Đáo hạn": "2030-11-10",
      },
      {
          "Mã TP": "TCB124005",
          "Tổ chức phát hành": "Ngân hàng Techcombank",
          "Loại": "Ngân hàng",
          "Kỳ hạn": "5 năm",
          "Lãi suất danh nghĩa (%)": 6.80,
          "Lợi suất đáo hạn YTM (%)": 6.95,
          "Mệnh giá (VNĐ)": 100000,
          "Đáo hạn": "2029-04-12",
      },
      {
          "Mã TP": "MSN123010",
          "Tổ chức phát hành": "Tập đoàn Masan",
          "Loại": "Doanh nghiệp",
          "Kỳ hạn": "5 năm",
          "Lãi suất danh nghĩa (%)": 9.50,
          "Lợi suất đáo hạn YTM (%)": 9.85,
          "Mệnh giá (VNĐ)": 100000,
          "Đáo hạn": "2028-12-01",
      },
      {
          "Mã TP": "VHM123008",
          "Tổ chức phát hành": "Vinhomes",
          "Loại": "Doanh nghiệp",
          "Kỳ hạn": "3 năm",
          "Lãi suất danh nghĩa (%)": 10.20,
          "Lợi suất đáo hạn YTM (%)": 10.50,
          "Mệnh giá (VNĐ)": 100000,
          "Đáo hạn": "2027-09-30",
      },
  ]
  return pd.DataFrame(bonds)


# ==========================================
#
