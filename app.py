from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="VN Market & Crypto Terminal - Trợ Lý Market Đa Khung",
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


# ==========================================
# BỘ TÍNH CHỈ BÁO KỸ THUẬT LÕI (RSI, ADX, ATR, MA, VOLUME, LIQUIDITY)
# ==========================================
def compute_indicators(df: pd.DataFrame) -> dict:
  """Tính toán 6 chỉ số cốt lõi từ DataFrame OHLCV cho 1 khung thời gian"""
  if df is None or len(df) < 20:
    return {
        "RSI": 50.0,
        "ADX": 20.0,
        "ATR": 0.0,
        "MA_TREND": "SIDEWAY",
        "VOL_STATE": "VỪA",
        "LIQUIDITY": "ỔN ĐỊNH",
        "BULL_SCORE": 0.5,
    }

  df = df.copy().reset_index(drop=True)
  close = df["close"]
  high = df["high"]
  low = df["low"]
  vol = df["volume"]

  # 1. RSI (14)
  delta = close.diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  rs = gain / loss.replace(0, np.nan)
  rsi = float((100 - (100 / (1 + rs))).iloc[-1])
  if np.isnan(rsi):
    rsi = 50.0

  # 2. ATR (14)
  tr1 = high - low
  tr2 = (high - close.shift(1)).abs()
  tr3 = (low - close.shift(1)).abs()
  tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
  atr = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

  # 3. ADX (14)
  up_move = high.diff()
  down_move = -low.diff()
  plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
  minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
  atr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
  plus_di = 100 * (pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth)
  minus_di = 100 * (pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth)
  dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(20.0)
  adx = float(dx.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

  # 4. MA Trend (EMA 20 vs EMA 50)
  ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
  ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
  curr_price = float(close.iloc[-1])
  if curr_price > ema20 and ema20 >= ema50:
    ma_trend = "TĂNG"
  elif curr_price < ema20 and ema20 <= ema50:
    ma_trend = "GIẢM"
  else:
    ma_trend = "GIẰNG CO"

  # 5. VOLUME (So sánh với trung bình 20 nến)
  avg_vol = float(vol.tail(20).mean())
  curr_vol = float(vol.iloc[-1])
  if avg_vol > 0 and curr_vol >= avg_vol * 1.35:
    vol_state = "MẠNH"
  elif avg_vol > 0 and curr_vol <= avg_vol * 0.75:
    vol_state = "YẾU"
  else:
    vol_state = "VỪA"

  # 6. LIQUIDITY (Quét đỉnh/đáy 20 phiên gần nhất)
  recent_high = float(high.iloc[-21:-1].max())
  recent_low = float(low.iloc[-21:-1].min())
  if curr_price > recent_high:
    liq_state = "BREAK ĐỈNH"
  elif curr_price < recent_low:
    liq_state = "PHÁ ĐÁY"
  else:
    liq_state = "ỔN ĐỊNH"

  # Tính điểm phe Mua (0.0 -> 1.0) cho khung này
  score = 0.5
  score += 0.18 if ma_trend == "TĂNG" else (-0.18 if ma_trend == "GIẢM" else 0.0)
  score += 0.12 if rsi > 55 else (-0.12 if rsi < 45 else 0.0)
  score += 0.12 if liq_state == "BREAK ĐỈNH" else (-0.12 if liq_state == "PHÁ ĐÁY" else 0.0)
  if plus_di.iloc[-1] > minus_di.iloc[-1]:
    score += 0.08
  else:
    score -= 0.08
  score = float(np.clip(score, 0.05, 0.95))

  return {
      "RSI": round(rsi),
      "ADX": round(adx),
      "ATR": round(atr, 2),
      "MA_TREND": ma_trend,
      "VOL_STATE": vol_state,
      "LIQUIDITY": liq_state,
      "BULL_SCORE": score,
  }


def round_hose_tick(price: float) -> float:
  """Làm tròn bước giá chuẩn sở HOSE"""
  if price < 10.0:
    return round(round(price / 0.01) * 0.01, 2)
  elif price < 50.0:
    return round(round(price / 0.05) * 0.05, 2)
  else:
    return round(round(price / 0.1) * 0.1, 2)


# ==========================================
# ENGINE 1: TRỢ LÝ MARKET CHO CỔ PHIẾU VIỆT NAM
# ==========================================
@st.cache_data(ttl=120)
def fetch_vndirect_tf(symbol: str, resolution: str = "D", bars: int = 120) -> pd.DataFrame | None:
  """Lấy dữ liệu đa khung thời gian cổ phiếu VN (15, 60, D, W)"""
  days_back = {"15": 15, "60": 45, "D": 220, "W": 900}.get(resolution, 200)
  end_ts = int(datetime.now().timestamp())
  start_ts = int((datetime.now() - timedelta(days=days_back)).timestamp())
  url = (
      "https://dchart-api.vndirect.com.vn/dchart/history"
      f"?resolution={resolution}&symbol={symbol.upper()}&from={start_ts}&to={end_ts}"
  )
  try:
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
    resp.raise_for_status()
    data = resp.json()
    if data.get("s") != "ok" or not data.get("t"):
      return None
    df = pd.DataFrame({
        "time": [datetime.fromtimestamp(int(t)) for t in data["t"]],
        "open": [float(x) for x in data["o"]],
        "high": [float(x) for x in data["h"]],
        "low": [float(x) for x in data["l"]],
        "close": [float(x) for x in data["c"]],
        "volume": [int(x) for x in data["v"]],
    })
    return df.tail(bars).reset_index(drop=True)
  except Exception:
    return None


def render_stock_assistant_board(symbol: str, df_daily: pd.DataFrame):
  """
    CƠ CHẾ 1 (CỔ PHIẾU VN):
    - Khung thời gian: M15 | H1 | D1 | W1 (Bỏ M1 vì CK khớp lệnh theo phiên)
    - Dòng 7 thay Spread bằng Biên độ dao động ATR% (so với trần ±7% HOSE)
    - Entry/SL/TP làm tròn đúng bước giá sàn HOSE
    """
  tf_map = {"M15": "15", "H1": "60", "D1": "D", "W1": "W"}
  weights = {"M15": 0.15, "H1": 0.25, "D1": 0.40, "W1": 0.20}

  metrics_by_tf = {}
  curr_price = float(df_daily["close"].iloc[-1])

  for label, res in tf_map.items():
    df_tf = df_daily if res == "D" else fetch_vndirect_tf(symbol, resolution=res, bars=100)
    if df_tf is None or len(df_tf) < 20:
      df_tf = df_daily
    m = compute_indicators(df_tf)
    atr_pct = round((m["ATR"] / curr_price) * 100, 2) if curr_price > 0 else 0.0
    m["BIEN_DO"] = f"{atr_pct:.2f}%"
    metrics_by_tf[label] = m

  # Tổng hợp tỉ lệ Phe Mua / Phe Bán có trọng số ưu tiên D1 & H1
  bull_ratio = sum(metrics_by_tf[tf]["BULL_SCORE"] * weights[tf] for tf in tf_map) * 100
  bull_pct = round(bull_ratio, 1)
  bear_pct = round(100.0 - bull_pct, 1)

  d1_adx = metrics_by_tf["D1"]["ADX"]
  d1_atr = metrics_by_tf["D1"]["ATR"]

  if bull_pct >= 62 and d1_adx >= 22:
    state_text = "XU HƯỚNG TĂNG (DÒNG TIỀN VÀO)"
    advice_1 = "Cấu trúc H1-D1 đồng thuận tăng, ưu tiên canh nhịp chỉnh về EMA20."
    advice_2 = "Khuyến nghị: Mua thăm dò vùng hỗ trợ, gia tăng khi vượt đỉnh phiên."
    entry = round_hose_tick(curr_price)
    sl = round_hose_tick(max(curr_price * 0.93, entry - 1.5 * d1_atr))
    tp1 = round_hose_tick(entry + 2.0 * d1_atr)
    tp2 = round_hose_tick(entry + 3.5 * d1_atr)
    entry_str = f"MUA QUANH {entry:.2f} (nghìn VNĐ)"
    sl_str, tp1_str, tp2_str = f"{sl:.2f}", f"{tp1:.2f}", f"{tp2:.2f}"
  elif bear_pct >= 62 and d1_adx >= 22:
    state_text = "XU HƯỚNG GIẢM (ÁP LỰC BÁN)"
    advice_1 = "Giá nằm dưới cụm MA chủ đạo, dòng tiền suy yếu."
    advice_2 = "Khuyến nghị: Cơ cấu hạ tỷ trọng ở nhịp hồi kỹ thuật, chưa bắt đáy sớm."
    entry_str, sl_str, tp1_str, tp2_str = "Đứng ngoài (Cơ sở không Short)", "---", "---", "---"
  else:
    state_text = "TÍCH LŨY / SIDEWAY ĐI NGANG"
    advice_1 = "Thị trường mất xu hướng rõ ràng, Phe Mua/Bán đang giằng co."
    advice_2 = "Khuyến nghị: Đứng ngoài quan sát cấu trúc mới hoặc đánh biên hỗ trợ/kháng cự."
    entry_str, sl_str, tp1_str, tp2_str = "Đang quét vùng tích lũy...", "---", "---", "---"

  # Bảng HTML phong cách MT5
  tfs = ["M15", "H1", "D1", "W1"]
  rows_html = ""
  row_defs = [
      ("• 1. RSI", "RSI"),
      ("• 2. ADX", "ADX"),
      ("• 3. ATR (Nghìn)", "ATR"),
      ("• 4. MA (EMA20/50)", "MA_TREND"),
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
      cells += f"<td style='padding:5px 12px; color:{color}; font-weight:600;'>{val}</td>"
    rows_html += f"<tr><td style='padding:5px 12px; color:#D1D5DB;'>{label}</td>{cells}</tr>"

  header_cells = "".join(f"<th style='padding:6px 12px; color:#F59E0B; text-align:left;'>{tf}</th>" for tf in tfs)

  html_board = f"""
  <div class="assistant-box">
    <div class="assistant-title">TRỢ LÝ MARKET [CỔ PHIẾU VN] - {symbol} - {datetime.now().strftime('%d.%m.%Y')}</div>
    <table style="width:100%; border-collapse:collapse; margin-bottom:14px;">
      <thead><tr><th style="text-align:left; padding:6px 12px;">CHỈ BÁO</th>{header_cells}</tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
    <div style="border-top:1px solid #1F2937; padding-top:10px; line-height:1.7;">
      <div style="color:#FACC15; font-weight:700;">🔥 TỈ LỆ : PHE MUA {bull_pct}% &nbsp;|&nbsp; PHE BÁN {bear_pct}%</div>
      <div style="color:#FACC15; font-weight:700;">⚖️ TRẠNG THÁI: {state_text}</div>
      <div style="color:#D1D5DB; font-size:13px; margin-top:4px;">• {advice_1}</div>
      <div style="color:#D1D5DB; font-size:13px;">• {advice_2}</div>
      <div style="color:#D1D5DB; font-size:13px;">• Quản trị vốn: Tối đa 15-20% NAV/mã, tuân thủ cắt lỗ khi thủng hỗ trợ.</div>
      <div style="margin-top:10px; font-weight:700; color:#F9FAFB;">ENTRY: {entry_str}</div>
      <div style="color:#FF3B30; font-weight:700;">SL: {sl_str}</div>
      <div style="color:#00C853; font-weight:700;">TP1: {tp1_str}</div>
      <div style="color:#FACC15; font-weight:700;">TP2: {tp2_str}</div>
    </div>
  </div>
  """
  st.markdown(html_board, unsafe_allow_html=True)


# ==========================================
# ENGINE 2: TRỢ LÝ MARKET CHO TIỀN ĐIỆN TỬ (CRYPTO 24/7)
# ==========================================
@st.cache_data(ttl=60)
def fetch_crypto_multi_tf(coin: str) -> dict:
  """
    CƠ CHẾ 2 (CRYPTO 24/7):
    Lấy dữ liệu nến đa khung thời gian (Phút, Giờ, Ngày) từ CryptoCompare
    để tổng hợp thành 6 khung M5, M15, M30, H1, H4, D1 giống bảng MT5.
    """
  base = "https://min-api.cryptocompare.com/data/v2"
  sym = coin.upper()

  def _load(endpoint: str, limit: int, agg: int = 1):
    try:
      r = requests.get(f"{base}/{endpoint}?fsym={sym}&tsym=USD&limit={limit}&aggregate={agg}", timeout=8)
      rows = r.json().get("Data", {}).get("Data", [])
      if not rows:
        return pd.DataFrame()
      return pd.DataFrame({
          "time": [datetime.fromtimestamp(int(x["time"])) for x in rows],
          "open": [float(x["open"]) for x in rows],
          "high": [float(x["high"]) for x in rows],
          "low": [float(x["low"]) for x in rows],
          "close": [float(x["close"]) for x in rows],
          "volume": [float(x["volumeto"]) for x in rows],
      })
    except Exception:
      return pd.DataFrame()

  return {
      "M5": _load("histominute", 80, agg=5),
      "M15": _load("histominute", 80, agg=15),
      "M30": _load("histominute", 80, agg=30),
      "H1": _load("histohour", 80, agg=1),
      "H4": _load("histohour", 80, agg=4),
      "D1": _load("histoday", 90, agg=1),
  }


def render_crypto_assistant_board(coin: str):
  """
    CƠ CHẾ 2 (TIỀN SỐ 24/7):
    - Đầy đủ 6 khung M5 | M15 | M30 | H1 | H4 | D1
    - Dòng 7 hiển thị VOLATILITY 24H (%) & Ước tính độ trượt giá
    - Hỗ trợ cả 2 chiều LONG và SHORT kèm ENTRY / SL / TP1 / TP2 theo ATR H1
    """
  tf_data = fetch_crypto_multi_tf(coin)
  tfs = ["M5", "M15", "M30", "H1", "H4", "D1"]
  weights = {"M5": 0.10, "M15": 0.15, "M30": 0.15, "H1": 0.25, "H4": 0.20, "D1": 0.15}

  metrics_by_tf = {}
  curr_price = 0.0
  for tf in tfs:
    df_tf = tf_data.get(tf, pd.DataFrame())
    if not df_tf.empty:
      curr_price = float(df_tf["close"].iloc[-1])
    m = compute_indicators(df_tf)
    vol_pct = round((m["ATR"] / curr_price) * 100, 2) if curr_price > 0 else 0.0
    m["SPREAD_VOL"] = f"{vol_pct:.2f}%"
    metrics_by_tf[tf] = m

  if curr_price <= 0:
    st.warning("Chưa đủ dữ liệu đa khung để chạy Trợ lý Market Crypto.")
    return

  bull_ratio = sum(metrics_by_tf[tf]["BULL_SCORE"] * weights[tf] for tf in tfs) * 100
  bull_pct = round(bull_ratio, 1)
  bear_pct = round(100.0 - bull_pct, 1)

  h1_adx = metrics_by_tf["H1"]["ADX"]
  h1_atr = metrics_by_tf["H1"]["ATR"]
  dec = 4 if curr_price < 10 else 2

  if bull_pct >= 60 and h1_adx >= 22:
    state_text = "XU HƯỚNG TĂNG (LONG THUẬN XU HƯỚNG)"
    advice_1 = "Đa khung M15-H4 đồng thuận tăng, lực mua chủ động chiếm ưu thế."
    advice_2 = "Khuyến nghị: Canh Long khi giá retest EMA20 khung M15/H1."
    entry = round(curr_price, dec)
    sl = round(entry - 1.5 * h1_atr, dec)
    tp1 = round(entry + 2.0 * h1_atr, dec)
    tp2 = round(entry + 3.5 * h1_atr, dec)
    entry_str = f"LONG {coin}/USDT @ {entry:,.{dec}f}"
    sl_str, tp1_str, tp2_str = f"{sl:,.{dec}f}", f"{tp1:,.{dec}f}", f"{tp2:,.{dec}f}"
  elif bear_pct >= 60 and h1_adx >= 22:
    state_text = "XU HƯỚNG GIẢM (SHORT THUẬN XU HƯỚNG)"
    advice_1 = "Phe Bán kiểm soát cấu trúc H1-H4, áp lực xả gia tăng."
    advice_2 = "Khuyến nghị: Canh Short tại nhịp hồi chạm kháng cự động EMA20."
    entry = round(curr_price, dec)
    sl = round(entry + 1.5 * h1_atr, dec)
    tp1 = round(entry - 2.0 * h1_atr, dec)
    tp2 = round(entry - 3.5 * h1_atr, dec)
    entry_str = f"SHORT {coin}/USDT @ {entry:,.{dec}f}"
    sl_str, tp1_str, tp2_str = f"{sl:,.{dec}f}", f"{tp1:,.{dec}f}", f"{tp2:,.{dec}f}"
  else:
    state_text = "TRANH CHẤP / SIDEWAY"
    advice_1 = "Thị trường mất xu hướng, Phe Mua/Bán đang giằng co."
    advice_2 = "Khuyến nghị: Đứng ngoài quan sát cấu trúc mới."
    entry_str, sl_str, tp1_str, tp2_str = "Đang quét...", "---", "---", "---"

  rows_html = ""
  row_defs = [
      ("• 1. RSI", "RSI"),
      ("• 2. ADX", "ADX"),
      ("• 3. ATR ($)", "ATR"),
      ("• 4. MA", "MA_TREND"),
      ("• 5. VOLUME", "VOL_STATE"),
      ("• 6. LIQUIDITY", "LIQUIDITY"),
      ("• 7. BIẾN ĐỘNG ATR%", "SPREAD_VOL"),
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
      elif key == "SPREAD_VOL":
        color = "#FF3B30"
      cells += f"<td style='padding:5px 10px; color:{color}; font-weight:600;'>{val}</td>"
    rows_html += f"<tr><td style='padding:5px 10px; color:#D1D5DB;'>{label}</td>{cells}</tr>"

  header_cells = "".join(f"<th style='padding:6px 10px; color:#F59E0B; text-align:left;'>{tf}</th>" for tf in tfs)

  html_board = f"""
  <div class="assistant-box">
    <div class="assistant-title">TRỢ LÝ MARKET [CRYPTO 24/7] - {coin}USDT - {datetime.now().strftime('%d.%m.%Y')}</div>
    <table style="width:100%; border-collapse:collapse; margin-bottom:14px;">
      <thead><tr><th style="text-align:left; padding:6px 10px;">CHỈ BÁO</th>{header_cells}</tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
    <div style="border-top:1px solid #1F2937; padding-top:10px; line-height:1.7;">
      <div style="color:#FACC15; font-weight:700;">🔥 TỈ LỆ : PHE MUA {bull_pct}% &nbsp;|&nbsp; PHE BÁN {bear_pct}%</div>
      <div style="color:#FACC15; font-weight:700;">⚖️ TRẠNG THÁI: {state_text}</div>
      <div style="color:#D1D5DB; font-size:13px; margin-top:4px;">• {advice_1}</div>
      <div style="color:#D1D5DB; font-size:13px;">• {advice_2}</div>
      <div style="color:#D1D5DB; font-size:13px;">• Chỉ giao dịch Scalping tại biên của vùng Range khi ADX &lt; 22.</div>
      <div style="margin-top:10px; font-weight:700; color:#F9FAFB;">ENTRY: {entry_str}</div>
      <div style="color:#FF3B30; font-weight:700;">SL: {sl_str}</div>
      <div style="color:#00C853; font-weight:700;">TP1: {tp1_str}</div>
      <div style="color:#FACC15; font-weight:700;">TP2: {tp2_str}</div>
    </div>
  </div>
  """
  st.markdown(html_board, unsafe_allow_html=True)


# ==========================================
# BIỂU ĐỒ NẾN PRO (PLOTLY)
# ==========================================
def render_pro_candlestick(
    df: pd.DataFrame, symbol: str, unit_label: str = "Nghìn VNĐ", is_stock: bool = True, show_ema: bool = True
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
          x=df["time"],
          open=df["open"],
          high=df["high"],
          low=df["low"],
          close=df["close"],
          name="Giá",
          increasing=dict(line=dict(color="#00C853", width=1.2), fillcolor="#00C853"),
          decreasing=dict(line=dict(color="#FF3B30", width=1.2), fillcolor="#FF3B30"),
      ),
      row=1,
      col=1,
  )

  if show_ema and len(df) >= 5:
    fig.add_trace(
        go.Scatter(x=df["time"], y=df["EMA20"], mode="lines", name="EMA 20", line=dict(color="#38BDF8", width=1.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["time"], y=df["EMA50"], mode="lines", name="EMA 50", line=dict(color="#F59E0B", width=1.5)),
        row=1,
        col=1,
    )

  fig.add_trace(
      go.Bar(x=df["time"], y=df["volume"], name="Khối lượng", marker_color=vol_colors),
      row=2,
      col=1,
  )

  last_close = float(df["close"].iloc[-1])
  prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else last_close
  line_color = "#00C853" if last_close >= prev_close else "#FF3B30"

  fig.add_hline(
      y=last_close,
      line_dash="dot",
      line_width=1.2,
      line_color=line_color,
      annotation_text=f" {last_close:,.2f} ",
      annotation_position="right",
      annotation_font=dict(color="#FFFFFF", size=11),
      annotation_bgcolor=line_color,
      row=1,
      col=1,
  )

  fig.update_layout(
      title=dict(text=f"<b>{symbol}</b> • Biểu đồ Kỹ thuật ({unit_label})", font=dict(size=15, color="#F3F4F6"), x=0.01),
      template="plotly_dark",
      paper_bgcolor="#0E1117",
      plot_bgcolor="#0E1117",
      height=430,
      margin=dict(l=12, r=58, t=45, b=15),
      hovermode="x unified",
      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
      xaxis_rangeslider_visible=False,
      xaxis2_rangeslider_visible=False,
  )

  rangebreaks = [dict(bounds=["sat", "mon"])] if is_stock else []
  for r in [1, 2]:
    fig.update_xaxes(
        showgrid=True, gridcolor="rgba(255,255,255,0.06)", rangebreaks=rangebreaks, row=r, col=1
    )
  fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
  fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.04)", row=2, col=1)

  st.plotly_chart(fig, use_container_width=True)


# ==========================================
# DỮ LIỆU BẢNG GIÁ & TRÁI PHIẾU
# ==========================================
def generate_fallback_history(symbol: str, days: int = 90) -> pd.DataFrame:
  base_prices = {
      "VCB": 92.5, "BID": 29.35, "CTG": 29.40, "TCB": 19.50, "MBB": 18.20,
      "FPT": 44.60, "MWG": 64.50, "PNJ": 98.00, "HPG": 19.90, "HSG": 20.80,
      "SSI": 26.50, "VND": 15.20, "VCI": 34.80, "VNM": 66.20, "MSN": 68.90,
      "VIC": 41.20, "VHM": 43.00, "GAS": 68.00,
  }
  seed = sum(ord(c) for c in symbol)
  rng = np.random.default_rng(seed)
  dates = pd.bdate_range(end=datetime.now(), periods=days)
  start_price = base_prices.get(symbol, 50.0)
  closes = start_price * np.cumprod(1 + rng.normal(0.0008, 0.015, size=days))
  opens = np.roll(closes, 1)
  opens[0] = start_price
  highs = np.maximum(opens, closes) * (1 + rng.uniform(0.002, 0.016, size=days))
  lows = np.minimum(opens, closes) * (1 - rng.uniform(0.002, 0.016, size=days))
  volumes = rng.integers(1_200_000, 15_000_000, size=days)
  return pd.DataFrame({"time": dates, "open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes})


@st.cache_data(ttl=60)
def get_stock_history(symbol: str, days: int = 90):
  df_real = fetch_vndirect_tf(symbol, resolution="D", bars=days)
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
      latest, prev = df.iloc[-1], df.iloc[-2]
      close_price, prev_close = float(latest["close"]), float(prev["close"])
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


@st.cache_data(ttl=30)
def fetch_tradingview_crypto(coins: list) -> pd.DataFrame:
  tickers = [f"BINANCE:{c.upper()}USDT" for c in coins]
  url = "https://scanner.tradingview.com/crypto/scan"
  payload = {
      "symbols": {"tickers": tickers, "query": {"types": []}},
      "columns": ["name", "close", "change", "change_abs", "high", "low", "volume"],
  }
  try:
    resp = requests.post(url, json=payload, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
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
  url = f"https://min-api.cryptocompare.com/data/v2/histoday?fsym={coin.upper()}&tsym=USD&limit={days}"
  try:
    data = requests.get(url, timeout=10).json().get("Data", {}).get("Data", [])
    return pd.DataFrame({
        "time": [datetime.fromtimestamp(int(x["time"])) for x in data],
        "open": [float(x["open"]) for x in data],
        "high": [float(x["high"]) for x in data],
        "low": [float(x["low"]) for x in data],
        "close": [float(x["close"]) for x in data],
        "volume": [float(x["volumeto"]) for x in data],
    })
  except Exception:
    return pd.DataFrame()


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
  show_ema_lines = st.checkbox("Hiển thị EMA 20 & EMA 50", value=True)
  selected_watchlist = st.multiselect(
      "📌 Danh mục Cổ phiếu VN:",
      options=["VCB", "BID", "CTG", "TCB", "MBB", "FPT", "MWG", "PNJ", "HPG", "HSG", "SSI", "VND", "VCI", "VNM", "MSN", "VIC", "VHM", "GAS"],
      default=["VCB", "FPT", "HPG", "MWG", "TCB", "SSI", "VNM", "MSN"],
  )
  selected_coins = st.multiselect(
      "🪙 Danh mục Crypto (TradingView):",
      options=["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "TON", "LINK", "SUI"],
      default=["BTC", "ETH", "SOL", "BNB", "XRP", "ADA"],
  )

st.title("📊 Terminal Giá & Trợ Lý Phân Tích Đa Khung Thời Gian")

tab_stock, tab_crypto, tab_bond = st.tabs([
    "📈 CỔ PHIẾU VN & TRỢ LÝ MARKET",
    "🪙 TIỀN ĐIỆN TỬ & TRỢ LÝ MARKET",
    "📜 TRÁI PHIẾU VIỆT NAM",
])

# ------------------------------------------
# TAB 1: CỔ PHIẾU + ENGINE 1
# ------------------------------------------
with tab_stock:
  col_table, col_chart = st.columns([1.0, 1.4])
  with col_table:
    st.subheader("Bảng Giá Trực Tuyến (Nghìn VNĐ)")
    if selected_watchlist:
      df_quotes, _ = get_watchlist_quotes(selected_watchlist)
      if not df_quotes.empty:
        def color_chg(val):
          return "color: #00C853; font-weight: bold;" if val > 0 else ("color: #FF3B30; font-weight: bold;" if val < 0 else "color: #FACC15;")

        styled_df = df_quotes.style.map(color_chg, subset=["Thay đổi", "% Thay đổi"]).format({
            "Giá Khớp": "{:.2f}", "Thay đổi": "{:+.2f}", "% Thay đổi": "{:+.2f}%",
            "Cao nhất": "{:.2f}", "Thấp nhất": "{:.2f}", "Khối lượng": "{:,}",
        })
        st.dataframe(styled_df, use_container_width=True, height=430, hide_index=True)

  with col_chart:
    c_sym, c_days = st.columns([1, 1])
    with c_sym:
      chart_symbol = st.selectbox("Chọn mã cổ phiếu phân tích:", options=selected_watchlist if selected_watchlist else ["FPT"])
    with c_days:
      timeframe = st.selectbox("Khung nến biểu đồ:", options=[30, 90, 180], index=1, format_func=lambda x: f"{x} phiên gần nhất")

    df_hist, _ = get_stock_history(chart_symbol, days=timeframe)
    if not df_hist.empty:
      render_pro_candlestick(df_hist, symbol=chart_symbol, unit_label="Nghìn VNĐ", is_stock=True, show_ema=show_ema_lines)

  st.markdown("---")
  render_stock_assistant_board(chart_symbol, df_hist)

# ------------------------------------------
# TAB 2: CRYPTO + ENGINE 2
# ------------------------------------------
with tab_crypto:
  c_left, c_right = st.columns([1.0, 1.4])
  with c_left:
    st.subheader("Bảng Giá Crypto (TradingView)")
    if selected_coins:
      df_crypto = fetch_tradingview_crypto(selected_coins)
      if not df_crypto.empty:
        def color_c(val):
          return "color: #00C853; font-weight: bold;" if val > 0 else ("color: #FF3B30; font-weight: bold;" if val < 0 else "color: #FACC15;")

        styled_c = df_crypto.style.map(color_c, subset=["Biến động ($)", "% 24h"]).format({
            "Giá (USDT)": "{:,.4f}", "Biến động ($)": "{:+,.4f}", "% 24h": "{:+.2f}%",
            "Cao 24h": "{:,.4f}", "Thấp 24h": "{:,.4f}", "KL 24h": "{:,.0f}",
        })
        st.dataframe(styled_c, use_container_width=True, height=430, hide_index=True)

  with c_right:
    cc_sym, cc_mode = st.columns([1, 1])
    with cc_sym:
      selected_coin_chart = st.selectbox("Chọn đồng coin phân tích:", options=selected_coins if selected_coins else ["BTC"])
    with cc_mode:
      chart_engine = st.selectbox("Biểu đồ:", options=["Biểu đồ nến Pro (Plotly)", "TradingView Widget"])

    if chart_engine == "TradingView Widget":
      components.html(
          f"""
          <div style="height:430px;width:100%;">
            <div id="tv_chart" style="height:100%;width:100%;"></div>
            <script src="https://s3.tradingview.com/tv.js"></script>
            <script>
              new TradingView.widget({{
                "autosize": true, "symbol": "BINANCE:{selected_coin_chart}USDT",
                "interval": "60", "timezone": "Asia/Ho_Chi_Minh", "theme": "dark",
                "style": "1", "locale": "vi_VN", "container_id": "tv_chart"
              }});
            </script>
          </div>
          """,
          height=435,
      )
    else:
      df_c_hist = fetch_crypto_ohlc(selected_coin_chart, days=90)
      if not df_c_hist.empty:
        render_pro_candlestick(df_c_hist, symbol=f"{selected_coin_chart}/USDT", unit_label="USDT", is_stock=False, show_ema=show_ema_lines)

  st.markdown("---")
  render_crypto_assistant_board(selected_coin_chart)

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
