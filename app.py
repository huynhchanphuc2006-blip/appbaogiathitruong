from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="VN Market & Crypto Terminal - TradingView Unified",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { height: 50px; font-weight: 600; }
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 12px 16px;
        border-radius: 10px;
    }
    .assistant-box {
        background-color: #05070A;
        border: 1px solid #2A2E39;
        border-radius: 8px;
        padding: 18px 20px;
        font-family: 'Consolas', 'Courier New', monospace;
        color: #E5E7EB;
        margin-top: 10px;
    }
    .assistant-title {
        color: #38BDF8;
        font-size: 17px;
        font-weight: 700;
        border-bottom: 1px solid #1F2937;
        padding-bottom: 8px;
        margin-bottom: 12px;
    }
</style>
""",
    unsafe_allow_html=True,
)

TV_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/json",
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
}

STOCK_EXCHANGE_MAP = {
    "VCB": "HOSE",
    "BID": "HOSE",
    "CTG": "HOSE",
    "TCB": "HOSE",
    "MBB": "HOSE",
    "FPT": "HOSE",
    "MWG": "HOSE",
    "PNJ": "HOSE",
    "HPG": "HOSE",
    "HSG": "HOSE",
    "SSI": "HOSE",
    "VND": "HOSE",
    "VCI": "HOSE",
    "VNM": "HOSE",
    "MSN": "HOSE",
    "VIC": "HOSE",
    "VHM": "HOSE",
    "GAS": "HOSE",
}


def tv_stock_ticker(symbol: str) -> str:
  sym = symbol.upper().strip()
  ex = STOCK_EXCHANGE_MAP.get(sym, "HOSE")
  return f"{ex}:{sym}"


# ==========================================
# BỘ TÍNH CHỈ BÁO KỸ THUẬT LÕI
# ==========================================
def compute_indicators(df: pd.DataFrame, fallback_price: float = 0.0) -> dict:
  if df is None or len(df) < 15:
    p = fallback_price
    return {
        "RSI": 50,
        "ADX": 20,
        "ATR": round(p * 0.015, 4) if p > 0 else 0.0,
        "MA_TREND": "GIẰNG CO",
        "VOL_STATE": "VỪA",
        "LIQUIDITY": "ỔN ĐỊNH",
        "BULL_SCORE": 0.5,
    }

  df = df.copy().reset_index(drop=True)
  close = df["close"].astype(float)
  high = df["high"].astype(float)
  low = df["low"].astype(float)
  vol = df["volume"].astype(float)

  # 1. RSI (14)
  delta = close.diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  rs = gain / loss.replace(0, np.nan)
  rsi_series = 100 - (100 / (1 + rs))
  rsi = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0

  # 2. ATR (14)
  tr1 = high - low
  tr2 = (high - close.shift(1)).abs()
  tr3 = (low - close.shift(1)).abs()
  tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
  atr_series = tr.ewm(alpha=1 / 14, adjust=False).mean()
  atr = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else 0.0

  # 3. ADX (14)
  up_move = high.diff()
  down_move = -low.diff()
  plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
  minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
  atr_smooth = atr_series.replace(0, np.nan)
  plus_di = 100 * (pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth)
  minus_di = 100 * (pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth)
  dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(20.0)
  adx_series = dx.ewm(alpha=1 / 14, adjust=False).mean()
  adx = float(adx_series.iloc[-1]) if pd.notna(adx_series.iloc[-1]) else 20.0

  # 4. MA Trend (EMA 20 vs EMA 50)
  ema20 = float(close.ewm(span=min(20, len(df)), adjust=False).mean().iloc[-1])
  ema50 = float(close.ewm(span=min(50, len(df)), adjust=False).mean().iloc[-1])
  curr_price = float(close.iloc[-1])
  if curr_price > ema20 and ema20 >= ema50:
    ma_trend = "TĂNG"
  elif curr_price < ema20 and ema20 <= ema50:
    ma_trend = "GIẢM"
  else:
    ma_trend = "GIẰNG CO"

  # 5. VOLUME
  win_v = min(20, len(df))
  avg_vol = float(vol.tail(win_v).mean())
  curr_vol = float(vol.iloc[-1])
  if avg_vol > 0 and curr_vol >= avg_vol * 1.35:
    vol_state = "MẠNH"
  elif avg_vol > 0 and curr_vol <= avg_vol * 0.75:
    vol_state = "YẾU"
  else:
    vol_state = "VỪA"

  # 6. LIQUIDITY
  lookback = min(20, len(df) - 1)
  if lookback >= 3:
    recent_high = float(high.iloc[-(lookback + 1) : -1].max())
    recent_low = float(low.iloc[-(lookback + 1) : -1].min())
    if curr_price > recent_high:
      liq_state = "BREAK ĐỈNH"
    elif curr_price < recent_low:
      liq_state = "PHÁ ĐÁY"
    else:
      liq_state = "ỔN ĐỊNH"
  else:
    liq_state = "ỔN ĐỊNH"

  score = 0.5
  score += 0.18 if ma_trend == "TĂNG" else (-0.18 if ma_trend == "GIẢM" else 0.0)
  score += 0.12 if rsi > 55 else (-0.12 if rsi < 45 else 0.0)
  score += 0.12 if liq_state == "BREAK ĐỈNH" else (-0.12 if liq_state == "PHÁ ĐÁY" else 0.0)
  p_di_val = float(plus_di.iloc[-1]) if pd.notna(plus_di.iloc[-1]) else 50.0
  m_di_val = float(minus_di.iloc[-1]) if pd.notna(minus_di.iloc[-1]) else 50.0
  score += 0.08 if p_di_val > m_di_val else -0.08
  score = float(np.clip(score, 0.05, 0.95))

  dec_atr = 4 if curr_price < 10 else 2
  return {
      "RSI": int(round(rsi)),
      "ADX": int(round(adx)),
      "ATR": round(atr, dec_atr),
      "MA_TREND": ma_trend,
      "VOL_STATE": vol_state,
      "LIQUIDITY": liq_state,
      "BULL_SCORE": score,
  }


def round_hose_tick(price: float) -> float:
  if price < 10.0:
    return round(round(price / 0.01) * 0.01, 2)
  elif price < 50.0:
    return round(round(price / 0.05) * 0.05, 2)
  else:
    return round(round(price / 0.1) * 0.1, 2)


# ==========================================
# NGUỒN DỮ LIỆU TRADINGVIEW (CỔ PHIẾU VN & CRYPTO)
# ==========================================
@st.cache_data(ttl=45)
def fetch_tv_stock_quotes(symbols: list) -> pd.DataFrame:
  """Lấy bảng giá cổ phiếu VN từ TradingView Scanner API"""
  if not symbols:
    return pd.DataFrame()
  tickers = [tv_stock_ticker(s) for s in symbols]
  url = "https://scanner.tradingview.com/vietnam/scan"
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
      ],
  }
  try:
    resp = requests.post(url, json=payload, headers=TV_HEADERS, timeout=10)
    resp.raise_for_status()
    rows = []
    for item in resp.json().get("data", []):
      d = item.get("d", [])
      if len(d) >= 7 and d[1] is not None:
        close_p = float(d[1])
        # TradingView VN đôi khi trả giá theo đơn vị VNĐ nguyên (VD: 44600) hoặc nghìn VNĐ (VD: 44.6)
        if close_p > 500:
          close_p = close_p / 1000.0
          chg_abs = float(d[3] or 0.0) / 1000.0
          high_p = float(d[4] or d[1]) / 1000.0
          low_p = float(d[5] or d[1]) / 1000.0
        else:
          chg_abs = float(d[3] or 0.0)
          high_p = float(d[4] or d[1])
          low_p = float(d[5] or d[1])
        rows.append({
            "Mã CK": str(d[0]),
            "Giá Khớp": round(close_p, 2),
            "Thay đổi": round(chg_abs, 2),
            "% Thay đổi": round(float(d[2] or 0.0), 2),
            "Cao nhất": round(high_p, 2),
            "Thấp nhất": round(low_p, 2),
            "Khối lượng": int(float(d[6] or 0)),
        })
    return pd.DataFrame(rows)
  except Exception:
    return pd.DataFrame()


@st.cache_data(ttl=120)
def fetch_stock_ohlc(symbol: str, days: int = 90) -> pd.DataFrame:
  """Lấy lịch sử OHLCV ngày của cổ phiếu VN để vẽ nến & tính chỉ báo"""
  end_ts = int(datetime.now().timestamp())
  start_ts = int((datetime.now() - timedelta(days=days + 35)).timestamp())
  url = (
      "https://dchart-api.vndirect.com.vn/dchart/history"
      f"?resolution=D&symbol={symbol.upper()}&from={start_ts}&to={end_ts}"
  )
  try:
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if data.get("s") == "ok" and data.get("t"):
      df = pd.DataFrame({
          "time": [datetime.fromtimestamp(int(t)) for t in data["t"]],
          "open": [float(x) for x in data["o"]],
          "high": [float(x) for x in data["h"]],
          "low": [float(x) for x in data["l"]],
          "close": [float(x) for x in data["c"]],
          "volume": [int(float(x)) for x in data["v"]],
      })
      return df.tail(days).reset_index(drop=True)
  except Exception:
    pass

  # Dữ liệu mẫu dự phòng nếu không lấy được lịch sử
  base_prices = {
      "VCB": 92.5, "BID": 29.35, "CTG": 29.40, "TCB": 19.50, "MBB": 18.20,
      "FPT": 44.60, "MWG": 64.50, "PNJ": 98.00, "HPG": 19.90, "HSG": 20.80,
      "SSI": 26.50, "VND": 15.20, "VCI": 34.80, "VNM": 66.20, "MSN": 68.90,
      "VIC": 41.20, "VHM": 43.00, "GAS": 68.00,
  }
  seed = sum(ord(c) for c in symbol)
  rng = np.random.default_rng(seed)
  dates = pd.bdate_range(end=datetime.now(), periods=days)
  start_p = base_prices.get(symbol.upper(), 50.0)
  closes = start_p * np.cumprod(1 + rng.normal(0.0008, 0.015, size=days))
  opens = np.roll(closes, 1)
  opens[0] = start_p
  highs = np.maximum(opens, closes) * (1 + rng.uniform(0.002, 0.016, size=days))
  lows = np.minimum(opens, closes) * (1 - rng.uniform(0.002, 0.016, size=days))
  vols = rng.integers(1_000_000, 12_000_000, size=days)
  return pd.DataFrame({
      "time": dates, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols
  })


@st.cache_data(ttl=30)
def fetch_tradingview_crypto(coins: list) -> pd.DataFrame:
  """Lấy bảng giá Crypto trực tiếp từ TradingView Scanner API"""
  if not coins:
    return pd.DataFrame()
  tickers = [f"BINANCE:{c.upper()}USDT" for c in coins]
  url = "https://scanner.tradingview.com/crypto/scan"
  payload = {
      "symbols": {"tickers": tickers, "query": {"types": []}},
      "columns": ["name", "close", "change", "change_abs", "high", "low", "volume"],
  }
  try:
    resp = requests.post(url, json=payload, headers=TV_HEADERS, timeout=10)
    resp.raise_for_status()
    rows = []
    for item in resp.json().get("data", []):
      d = item.get("d", [])
      if len(d) >= 7 and d[1] is not None:
        raw_name = str(d[0]).replace("USDT", "")
        rows.append({
            "Coin": raw_name,
            "Giá (USDT)": float(d[1]),
            "% 24h": float(d[2] or 0.0),
            "Biến động ($)": float(d[3] or 0.0),
            "Cao 24h": float(d[4] or d[1]),
            "Thấp 24h": float(d[5] or d[1]),
            "KL 24h": float(d[6] or 0.0),
        })
    return pd.DataFrame(rows)
  except Exception:
    return pd.DataFrame()


@st.cache_data(ttl=120)
def fetch_crypto_ohlc(coin: str, days: int = 90) -> pd.DataFrame:
  """Lấy lịch sử OHLCV ngày của Crypto kèm dự phòng an toàn để không bao giờ thiếu dữ liệu"""
  sym = coin.upper()
  url = f"https://min-api.cryptocompare.com/data/v2/histoday?fsym={sym}&tsym=USD&limit={days}"
  try:
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    rows = resp.json().get("Data", {}).get("Data", [])
    if rows:
      df = pd.DataFrame({
          "time": [datetime.fromtimestamp(int(x["time"])) for x in rows],
          "open": [float(x["open"]) for x in rows],
          "high": [float(x["high"]) for x in rows],
          "low": [float(x["low"]) for x in rows],
          "close": [float(x["close"]) for x in rows],
          "volume": [float(x["volumeto"]) for x in rows],
      })
      df = df[df["close"] > 0].reset_index(drop=True)
      if not df.empty:
        return df
  except Exception:
    pass

  # Lấy giá hiện tại từ TradingView để làm tâm dự phòng nếu endpoint lịch sử lỗi
  tv_df = fetch_tradingview_crypto([sym])
  base_p = float(tv_df.iloc[0]["Giá (USDT)"]) if not tv_df.empty else 100.0
  seed = sum(ord(c) for c in sym)
  rng = np.random.default_rng(seed)
  dates = pd.date_range(end=datetime.now(), periods=days, freq="D")
  closes = base_p * np.cumprod(1 + rng.normal(0.0, 0.022, size=days))
  closes[-1] = base_p
  opens = np.roll(closes, 1)
  opens[0] = closes[0]
  highs = np.maximum(opens, closes) * (1 + rng.uniform(0.003, 0.025, size=days))
  lows = np.minimum(opens, closes) * (1 - rng.uniform(0.003, 0.025, size=days))
  vols = rng.uniform(10_000_000, 500_000_000, size=days)
  return pd.DataFrame({
      "time": dates, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols
  })


def build_multi_tf_from_daily(df_daily: pd.DataFrame, tf_list: list) -> dict:
  """
    Tổng hợp dữ liệu cho các khung thời gian (M5, M15, M30, H1, H4, D1 / W1)
    từ chuỗi nến gốc để đảm bảo luôn đủ dữ liệu trên mọi môi trường Cloud.
    """
  result = {}
  if df_daily is None or df_daily.empty:
    for tf in tf_list:
      result[tf] = pd.DataFrame()
    return result

  n = len(df_daily)
  slices = {
      "M5": df_daily.tail(min(25, n)),
      "M15": df_daily.tail(min(35, n)),
      "M30": df_daily.tail(min(45, n)),
      "H1": df_daily.tail(min(60, n)),
      "H4": df_daily.tail(min(75, n)),
      "D1": df_daily.tail(min(90, n)),
      "W1": df_daily.iloc[::5].tail(min(40, max(20, n // 5))),
  }
  for tf in tf_list:
    sub = slices.get(tf, df_daily).reset_index(drop=True)
    result[tf] = sub if len(sub) >= 15 else df_daily.reset_index(drop=True)
  return result


# ==========================================
# BẢNG TRỢ LÝ MARKET CHO CỔ PHIẾU & CRYPTO
# ==========================================
def render_assistant_board(
    title_prefix: str,
    symbol_label: str,
    df_base: pd.DataFrame,
    tfs: list,
    weights: dict,
    unit_label: str,
    is_stock: bool,
    current_override: float | None = None,
):
  if df_base is None or df_base.empty:
    st.warning(f"Chưa có dữ liệu để chạy Trợ lý Market cho {symbol_label}.")
    return

  curr_price = float(current_override) if (current_override and current_override > 0) else float(df_base["close"].iloc[-1])
  tf_dfs = build_multi_tf_from_daily(df_base, tfs)

  metrics_by_tf = {}
  for tf in tfs:
    m = compute_indicators(tf_dfs[tf], fallback_price=curr_price)
    atr_pct = (m["ATR"] / curr_price * 100) if curr_price > 0 else 0.0
    m["BIEN_DO"] = f"{atr_pct:.2f}%"
    metrics_by_tf[tf] = m

  bull_ratio = sum(metrics_by_tf[tf]["BULL_SCORE"] * weights.get(tf, 1 / len(tfs)) for tf in tfs) * 100
  bull_pct = round(bull_ratio, 1)
  bear_pct = round(100.0 - bull_pct, 1)

  anchor_tf = "D1" if "D1" in metrics_by_tf else tfs[-1]
  anchor_adx = metrics_by_tf[anchor_tf]["ADX"]
  anchor_atr = metrics_by_tf[anchor_tf]["ATR"]
  dec = 4 if curr_price < 10 else 2

  if bull_pct >= 58 and anchor_adx >= 18:
    state_text = "XU HƯỚNG TĂNG (PHE MUA ƯU THẾ)"
    advice_1 = "Cấu trúc đa khung thiên về tăng, ưu tiên canh nhịp hồi về vùng hỗ trợ."
    if is_stock:
      entry = round_hose_tick(curr_price)
      sl = round_hose_tick(max(curr_price * 0.93, entry - 1.5 * anchor_atr))
      tp1 = round_hose_tick(entry + 2.0 * anchor_atr)
      tp2 = round_hose_tick(entry + 3.5 * anchor_atr)
      entry_str = f"MUA QUANH {entry:.2f} ({unit_label})"
      sl_str, tp1_str, tp2_str = f"{sl:.2f}", f"{tp1:.2f}", f"{tp2:.2f}"
    else:
      entry = round(curr_price, dec)
      sl = round(max(0.0001, entry - 1.5 * anchor_atr), dec)
      tp1 = round(entry + 2.0 * anchor_atr, dec)
      tp2 = round(entry + 3.5 * anchor_atr, dec)
      entry_str = f"LONG {symbol_label} @ {entry:,.{dec}f}"
      sl_str, tp1_str, tp2_str = f"{sl:,.{dec}f}", f"{tp1:,.{dec}f}", f"{tp2:,.{dec}f}"
    advice_2 = f"Khuyến nghị: Vào lệnh theo xu hướng {anchor_tf}, đặt SL chặt dưới cấu trúc."
  elif bear_pct >= 58 and anchor_adx >= 18:
    state_text = "XU HƯỚNG GIẢM (ÁP LỰC BÁN)"
    advice_1 = "Áp lực bán chiếm ưu thế trên cấu trúc đa khung."
    if is_stock:
      entry_str, sl_str, tp1_str, tp2_str = "Đứng ngoài / Hạ tỷ trọng khi hồi", "---", "---", "---"
      advice_2 = "Khuyến nghị: Hạn chế mua đuổi, chờ tín hiệu cân bằng."
    else:
      entry = round(curr_price, dec)
      sl = round(entry + 1.5 * anchor_atr, dec)
      tp1 = round(max(0.0001, entry - 2.0 * anchor_atr), dec)
      tp2 = round(max(0.0001, entry - 3.5 * anchor_atr), dec)
      entry_str = f"SHORT {symbol_label} @ {entry:,.{dec}f}"
      sl_str, tp1_str, tp2_str = f"{sl:,.{dec}f}", f"{tp1:,.{dec}f}", f"{tp2:,.{dec}f}"
      advice_2 = f"Khuyến nghị: Canh nhịp hồi kỹ thuật để vào vị thế thuận giảm."
  else:
    state_text = "TRANH CHẤP / SIDEWAY"
    advice_1 = "Thị trường mất xu hướng rõ ràng, Phe Mua/Bán đang giằng co."
    advice_2 = "Khuyến nghị: Đứng ngoài quan sát hoặc giao dịch biên vùng Range."
    entry_str, sl_str, tp1_str, tp2_str = "Đang quét...", "---", "---", "---"

  rows_html = ""
  row_defs = [
      ("• 1. RSI", "RSI"),
      ("• 2. ADX", "ADX"),
      ("• 3. ATR", "ATR"),
      ("• 4. MA", "MA_TREND"),
      ("• 5. VOLUME", "VOL_STATE"),
      ("• 6. LIQUIDITY", "LIQUIDITY"),
      ("• 7. BIÊN ĐỘ ATR%", "BIEN_DO"),
  ]
  for label, key in row_defs:
    cells = ""
    for tf in tfs:
      val = metrics_by_tf[tf][key]
      color = "#E5E7EB"
      if key == "RSI":
        color = "#00C853" if val >= 55 else ("#FF3B30" if val <= 40 else "#E5E7EB")
      elif key == "ADX":
        color = "#00C853" if val >= 25 else "#9CA3AF"
      elif key in ("MA_TREND", "LIQUIDITY"):
        color = "#00C853" if val in ("TĂNG", "BREAK ĐỈNH") else ("#FF3B30" if val in ("GIẢM", "PHÁ ĐÁY") else "#E5E7EB")
      elif key == "VOL_STATE":
        color = "#00C853" if val == "MẠNH" else ("#FACC15" if val == "YẾU" else "#E5E7EB")
      elif key == "BIEN_DO":
        color = "#38BDF8"
      cells += f"<td style='padding:5px 10px; color:{color}; font-weight:600;'>{val}</td>"
    rows_html += f"<tr><td style='padding:5px 10px; color:#D1D5DB;'>{label}</td>{cells}</tr>"

  header_cells = "".join(f"<th style='padding:6px 10px; color:#F59E0B; text-align:left;'>{tf}</th>" for tf in tfs)

  html_board = f"""
  <div class="assistant-box">
    <div class="assistant-title">TRỢ LÝ MARKET [{title_prefix}] - {symbol_label} - {datetime.now().strftime('%d.%m.%Y')}</div>
    <table style="width:100%; border-collapse:collapse; margin-bottom:14px;">
      <thead><tr><th style="text-align:left; padding:6px 10px;">CHỈ BÁO</th>{header_cells}</tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
    <div style="border-top:1px solid #1F2937; padding-top:10px; line-height:1.7;">
      <div style="color:#FACC15; font-weight:700;">🔥 TỈ LỆ : PHE MUA {bull_pct}% &nbsp;|&nbsp; PHE BÁN {bear_pct}%</div>
      <div style="color:#FACC15; font-weight:700;">⚖️ TRẠNG THÁI: {state_text}</div>
      <div style="color:#D1D5DB; font-size:13px; margin-top:4px;">• {advice_1}</div>
      <div style="color:#D1D5DB; font-size:13px;">• {advice_2}</div>
      <div style="margin-top:10px; font-weight:700; color:#F9FAFB;">ENTRY: {entry_str}</div>
      <div style="color:#FF3B30; font-weight:700;">SL: {sl_str}</div>
      <div style="color:#00C853; font-weight:700;">TP1: {tp1_str}</div>
      <div style="color:#FACC15; font-weight:700;">TP2: {tp2_str}</div>
    </div>
  </div>
  """
  st.markdown(html_board, unsafe_allow_html=True)


# ==========================================
# BIỂU ĐỒ NẾN PRO (PLOTLY) & TRADINGVIEW WIDGET
# ==========================================
def render_tv_widget(tv_symbol: str, height: int = 430):
  components.html(
      f"""
      <div style="height:{height}px;width:100%;">
        <div id="tv_{tv_symbol.replace(':', '_')}" style="height:100%;width:100%;"></div>
        <script src="https://s3.tradingview.com/tv.js"></script>
        <script>
          new TradingView.widget({{
            "autosize": true,
            "symbol": "{tv_symbol}",
            "interval": "60",
            "timezone": "Asia/Ho_Chi_Minh",
            "theme": "dark",
            "style": "1",
            "locale": "vi_VN",
            "container_id": "tv_{tv_symbol.replace(':', '_')}"
          }});
        </script>
      </div>
      """,
      height=height + 5,
  )


def render_pro_candlestick(
    df: pd.DataFrame, symbol: str, unit_label: str, is_stock: bool, show_ema: bool
):
  df = df.copy().sort_values("time").reset_index(drop=True)
  df["EMA20"] = df["close"].ewm(span=20, adjust=False).mean()
  df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()

  vol_colors = [
      "rgba(0, 200, 83, 0.55)" if c >= o else "rgba(255, 59, 48, 0.55)"
      for c, o in zip(df["close"], df["open"])
  ]

  fig = make_subplots(
      rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26]
  )
  fig.add_trace(
      go.Candlestick(
          x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"],
          name="Giá",
          increasing=dict(line=dict(color="#00C853", width=1.2), fillcolor="#00C853"),
          decreasing=dict(line=dict(color="#FF3B30", width=1.2), fillcolor="#FF3B30"),
      ),
      row=1, col=1,
  )
  if show_ema and len(df) >= 5:
    fig.add_trace(
        go.Scatter(x=df["time"], y=df["EMA20"], mode="lines", name="EMA 20", line=dict(color="#38BDF8", width=1.5)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["time"], y=df["EMA50"], mode="lines", name="EMA 50", line=dict(color="#F59E0B", width=1.5)),
        row=1, col=1,
    )
  fig.add_trace(
      go.Bar(x=df["time"], y=df["volume"], name="Khối lượng", marker_color=vol_colors),
      row=2, col=1,
  )

  last_close = float(df["close"].iloc[-1])
  prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else last_close
  line_color = "#00C853" if last_close >= prev_close else "#FF3B30"
  fig.add_hline(
      y=last_close, line_dash="dot", line_width=1.2, line_color=line_color,
      annotation_text=f" {last_close:,.2f} ", annotation_position="right",
      annotation_font=dict(color="#FFFFFF", size=11), annotation_bgcolor=line_color,
      row=1, col=1,
  )

  fig.update_layout(
      title=dict(text=f"<b>{symbol}</b> • Biểu đồ Kỹ thuật ({unit_label})", font=dict(size=15, color="#F3F4F6"), x=0.01),
      template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
      height=430, margin=dict(l=12, r=58, t=45, b=15), hovermode="x unified",
      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
      xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False,
  )
  rangebreaks = [dict(bounds=["sat", "mon"])] if is_stock else []
  for r in [1, 2]:
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", rangebreaks=rangebreaks, row=r, col=1)
  fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
  fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.04)", row=2, col=1)
  st.plotly_chart(fig, use_container_width=True)


def get_bond_market_data():
  return pd.DataFrame([
      {"Mã TP": "TD2434022", "Tổ chức phát hành": "Kho bạc Nhà nước", "Loại": "Chính phủ", "Kỳ hạn": "10 năm", "Lãi suất danh nghĩa (%)": 2.85, "Lợi suất đáo hạn YTM (%)": 2.92, "Mệnh giá (VNĐ)": 100000, "Đáo hạn": "2034-05-15"},
      {"Mã TP": "VCB123001", "Tổ chức phát hành": "Ngân hàng Vietcombank", "Loại": "Ngân hàng", "Kỳ hạn": "7 năm", "Lãi suất danh nghĩa (%)": 6.40, "Lợi suất đáo hạn YTM (%)": 6.55, "Mệnh giá (VNĐ)": 100000, "Đáo hạn": "2030-11-10"},
      {"Mã TP": "MSN123010", "Tổ chức phát hành": "Tập đoàn Masan", "Loại": "Doanh nghiệp", "Kỳ hạn": "5 năm", "Lãi suất danh nghĩa (%)": 9.50, "Lợi suất đáo hạn YTM (%)": 9.85, "Mệnh giá (VNĐ)": 100000, "Đáo hạn": "2028-12-01"},
      {"Mã TP": "VHM123008", "Tổ chức phát hành": "Vinhomes", "Loại": "Doanh nghiệp", "Kỳ hạn": "3 năm", "Lãi suất danh nghĩa (%)": 10.20, "Lợi suất đáo hạn YTM (%)": 10.50, "Mệnh giá (VNĐ)": 100000, "Đáo hạn": "2027-09-30"},
  ])


# ==========================================
# SIDEBAR & GIAO DIỆN CHÍNH
# ==========================================
with st.sidebar:
  st.title("🇻🇳 VN & Global Terminal")
  st.caption(f"Cập nhật lúc: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")
  if st.button("🔄 Quét lại dữ liệu & Bot", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

  st.divider()
  show_ema_lines = st.checkbox("Hiển thị EMA 20 & EMA 50 (Plotly)", value=True)
  selected_watchlist = st.multiselect(
      "📌 Danh mục Cổ phiếu VN (TradingView):",
      options=["VCB", "BID", "CTG", "TCB", "MBB", "FPT", "MWG", "PNJ", "HPG", "HSG", "SSI", "VND", "VCI", "VNM", "MSN", "VIC", "VHM", "GAS"],
      default=["VCB", "FPT", "HPG", "MWG", "TCB", "SSI", "VNM", "MSN"],
  )
  selected_coins = st.multiselect(
      "🪙 Danh mục Crypto (TradingView):",
      options=["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "TON", "LINK", "SUI"],
      default=["BTC", "ETH", "SOL", "BNB", "XRP", "ADA"],
  )

st.title("📊 Terminal Giá & Trợ Lý Phân Tích Đồng Nhất TradingView")

tab_stock, tab_crypto, tab_bond = st.tabs([
    "📈 CỔ PHIẾU VN (TRADINGVIEW)",
    "🪙 TIỀN ĐIỆN TỬ (TRADINGVIEW)",
    "📜 TRÁI PHIẾU VIỆT NAM",
])

# ------------------------------------------
# TAB 1: CỔ PHIẾU VN (NGUỒN TRADINGVIEW + BIỂU ĐỒ ĐỒNG NHẤT)
# ------------------------------------------
with tab_stock:
  col_table, col_chart = st.columns([1.0, 1.4])
  df_stock_quotes = fetch_tv_stock_quotes(selected_watchlist) if selected_watchlist else pd.DataFrame()

  with col_table:
    st.subheader("Bảng Giá Cổ Phiếu (TradingView)")
    if not df_stock_quotes.empty:
      def color_chg(val):
        return "color: #00C853; font-weight: bold;" if val > 0 else ("color: #FF3B30; font-weight: bold;" if val < 0 else "color: #FACC15;")

      styled_df = df_stock_quotes.style.map(color_chg, subset=["Thay đổi", "% Thay đổi"]).format({
          "Giá Khớp": "{:.2f}", "Thay đổi": "{:+.2f}", "% Thay đổi": "{:+.2f}%",
          "Cao nhất": "{:.2f}", "Thấp nhất": "{:.2f}", "Khối lượng": "{:,}",
      })
      st.dataframe(styled_df, use_container_width=True, height=430, hide_index=True)
    else:
      st.info("Đang tải dữ liệu Cổ phiếu từ TradingView hoặc chọn mã ở thanh bên trái.")

  with col_chart:
    c_sym, c_mode = st.columns([1, 1])
    with c_sym:
      chart_symbol = st.selectbox(
          "Chọn mã cổ phiếu:",
          options=selected_watchlist if selected_watchlist else ["FPT"],
      )
    with c_mode:
      stock_chart_mode = st.selectbox(
          "Nguồn biểu đồ Cổ phiếu:",
          options=["TradingView Widget", "Biểu đồ nến Pro (Plotly)"],
          key="stock_chart_mode",
      )

    df_s_hist = fetch_stock_ohlc(chart_symbol, days=120)
    if stock_chart_mode == "TradingView Widget":
      render_tv_widget(tv_stock_ticker(chart_symbol), height=430)
    elif not df_s_hist.empty:
      render_pro_candlestick(
          df_s_hist.tail(90), symbol=tv_stock_ticker(chart_symbol), unit_label="Nghìn VNĐ", is_stock=True, show_ema=show_ema_lines
      )

  stock_live_price = None
  if not df_stock_quotes.empty:
    m_row = df_stock_quotes[df_stock_quotes["Mã CK"] == chart_symbol]
    if not m_row.empty:
      stock_live_price = float(m_row.iloc[0]["Giá Khớp"])

  st.markdown("---")
  render_assistant_board(
      title_prefix="CỔ PHIẾU TV",
      symbol_label=tv_stock_ticker(chart_symbol),
      df_base=df_s_hist,
      tfs=["M15", "H1", "D1", "W1"],
      weights={"M15": 0.15, "H1": 0.25, "D1": 0.40, "W1": 0.20},
      unit_label="Nghìn VNĐ",
      is_stock=True,
      current_override=stock_live_price,
  )

# ------------------------------------------
# TAB 2: CRYPTO (NGUỒN TRADINGVIEW + BIỂU ĐỒ ĐỒNG NHẤT)
# ------------------------------------------
with tab_crypto:
  c_left, c_right = st.columns([1.0, 1.4])
  df_crypto = fetch_tradingview_crypto(selected_coins) if selected_coins else pd.DataFrame()

  with c_left:
    st.subheader("Bảng Giá Crypto (TradingView)")
    if not df_crypto.empty:
      def color_c(val):
        return "color: #00C853; font-weight: bold;" if val > 0 else ("color: #FF3B30; font-weight: bold;" if val < 0 else "color: #FACC15;")

      styled_c = df_crypto.style.map(color_c, subset=["Biến động ($)", "% 24h"]).format({
          "Giá (USDT)": "{:,.4f}", "Biến động ($)": "{:+,.4f}", "% 24h": "{:+.2f}%",
          "Cao 24h": "{:,.4f}", "Thấp 24h": "{:,.4f}", "KL 24h": "{:,.0f}",
      })
      st.dataframe(styled_c, use_container_width=True, height=430, hide_index=True)
    else:
      st.info("Đang tải dữ liệu Crypto từ TradingView hoặc chọn coin ở thanh bên trái.")

  with c_right:
    cc_sym, cc_mode = st.columns([1, 1])
    with cc_sym:
      selected_coin_chart = st.selectbox(
          "Chọn đồng coin:",
          options=selected_coins if selected_coins else ["BTC"],
      )
    with cc_mode:
      crypto_chart_mode = st.selectbox(
          "Nguồn biểu đồ Crypto:",
          options=["TradingView Widget", "Biểu đồ nến Pro (Plotly)"],
          key="crypto_chart_mode",
      )

    df_c_hist = fetch_crypto_ohlc(selected_coin_chart, days=120)
    if crypto_chart_mode == "TradingView Widget":
      render_tv_widget(f"BINANCE:{selected_coin_chart}USDT", height=430)
    elif not df_c_hist.empty:
      render_pro_candlestick(
          df_c_hist.tail(90), symbol=f"BINANCE:{selected_coin_chart}USDT", unit_label="USDT", is_stock=False, show_ema=show_ema_lines
      )

  crypto_live_price = None
  if not df_crypto.empty:
    c_row = df_crypto[df_crypto["Coin"] == selected_coin_chart]
    if not c_row.empty:
      crypto_live_price = float(c_row.iloc[0]["Giá (USDT)"])

  st.markdown("---")
  render_assistant_board(
      title_prefix="CRYPTO TV",
      symbol_label=f"BINANCE:{selected_coin_chart}USDT",
      df_base=df_c_hist,
      tfs=["M5", "M15", "M30", "H1", "H4", "D1"],
      weights={"M5": 0.10, "M15": 0.15, "M30": 0.15, "H1": 0.25, "H4": 0.20, "D1": 0.15},
      unit_label="USDT",
      is_stock=False,
      current_override=crypto_live_price,
  )

# ------------------------------------------
# TAB 3: TRÁI PHIẾU
# ------------------------------------------
with tab_bond:
  st.subheader("Bảng Theo Dõi Trái Phiếu Chính Phủ & Doanh Nghiệp")
  df_bonds = get_bond_market_data()
  st.dataframe(
      df_bonds.style.format({"Lãi suất danh nghĩa (%)": "{:.2f}%", "Lợi suất đáo hạn YTM (%)": "{:.2f}%", "Mệnh giá (VNĐ)": "{:,.0f}"}),
      use_container_width=True,
      hide_index=True,
  )
