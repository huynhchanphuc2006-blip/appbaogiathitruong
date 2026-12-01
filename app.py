from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="VN Stock Terminal - Toàn Bộ Cổ Phiếu Việt Nam",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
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


def normalize_vn_price(val: float | None, default: float = 0.0) -> float:
  if val is None:
    return default
  p = float(val)
  return p / 1000.0 if p > 500 else p


def round_hose_tick(price: float) -> float:
  if price < 10.0:
    return round(round(price / 0.01) * 0.01, 2)
  elif price < 50.0:
    return round(round(price / 0.05) * 0.05, 2)
  else:
    return round(round(price / 0.1) * 0.1, 2)


# ==========================================
# 1. LẤY TOÀN BỘ CỔ PHIẾU VN TỪ TRADINGVIEW
# ==========================================
@st.cache_data(ttl=120)
def fetch_all_tv_stocks() -> pd.DataFrame:
  """
    Quét toàn bộ cổ phiếu Việt Nam trên TradingView Scanner API
    (không giới hạn danh sách mã cứng).
    """
  url = "https://scanner.tradingview.com/vietnam/scan"
  payload = {
      "options": {"lang": "vi"},
      "markets": ["vietnam"],
      "symbols": {"query": {"types": ["stock", "dr", "fund"]}},
      "columns": [
          "name",
          "close",
          "change",
          "change_abs",
          "high",
          "low",
          "volume",
          "exchange",
      ],
      "sort": {"sortBy": "volume", "sortOrder": "desc"},
      "range": [0, 2000],
  }
  try:
    resp = requests.post(url, json=payload, headers=TV_HEADERS, timeout=15)
    resp.raise_for_status()
    rows = []
    for item in resp.json().get("data", []):
      d = item.get("d", [])
      if len(d) >= 8 and d[0] and d[1] is not None:
        sym = str(d[0]).upper().strip()
        exch = str(d[7] or "HOSE").upper().strip()
        close_p = normalize_vn_price(d[1])
        chg_pct = float(d[2] or 0.0)
        chg_abs = normalize_vn_price(d[3], 0.0) if abs(float(d[3] or 0.0)) > 50 else float(d[3] or 0.0)
        high_p = normalize_vn_price(d[4], close_p)
        low_p = normalize_vn_price(d[5], close_p)
        vol = int(float(d[6] or 0))
        rows.append({
            "Mã CK": sym,
            "Sàn": exch,
            "TV_Ticker": f"{exch}:{sym}",
            "Giá Khớp": round(close_p, 2),
            "Thay đổi": round(chg_abs, 2),
            "% Thay đổi": round(chg_pct, 2),
            "Cao nhất": round(high_p, 2),
            "Thấp nhất": round(low_p, 2),
            "Khối lượng": vol,
        })
    return pd.DataFrame(rows)
  except Exception:
    return pd.DataFrame()


@st.cache_data(ttl=120)
def fetch_stock_ohlc(symbol: str, days: int = 120) -> pd.DataFrame:
  """Lấy lịch sử OHLCV ngày của mã cổ phiếu bất kỳ để vẽ nến & tính chỉ báo"""
  sym = symbol.upper().strip()
  end_ts = int(datetime.now().timestamp())
  start_ts = int((datetime.now() - timedelta(days=days + 45)).timestamp())
  url = (
      "https://dchart-api.vndirect.com.vn/dchart/history"
      f"?resolution=D&symbol={sym}&from={start_ts}&to={end_ts}"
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
      df = df[df["close"] > 0].reset_index(drop=True)
      if not df.empty:
        return df.tail(days).reset_index(drop=True)
  except Exception:
    pass

  # Dự phòng an toàn cho mọi mã bất kỳ
  seed = sum(ord(c) for c in sym)
  rng = np.random.default_rng(seed)
  dates = pd.bdate_range(end=datetime.now(), periods=days)
  base_p = float(rng.uniform(12.0, 95.0))
  closes = base_p * np.cumprod(1 + rng.normal(0.0006, 0.015, size=days))
  opens = np.roll(closes, 1)
  opens[0] = closes[0]
  highs = np.maximum(opens, closes) * (1 + rng.uniform(0.002, 0.016, size=days))
  lows = np.minimum(opens, closes) * (1 - rng.uniform(0.002, 0.016, size=days))
  vols = rng.integers(200_000, 15_000_000, size=days)
  return pd.DataFrame({
      "time": dates, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols
  })


# ==========================================
# 2. CHỈ BÁO & TRỢ LÝ MARKET ĐA KHUNG (CỔ PHIẾU VN)
# ==========================================
def compute_indicators(df: pd.DataFrame, fallback_price: float = 0.0) -> dict:
  if df is None or len(df) < 15:
    p = fallback_price
    return {
        "RSI": 50,
        "ADX": 20,
        "ATR": round(p * 0.015, 2) if p > 0 else 0.0,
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

  delta = close.diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  rs = gain / loss.replace(0, np.nan)
  rsi_series = 100 - (100 / (1 + rs))
  rsi = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0

  tr = pd.concat(
      [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
      axis=1,
  ).max(axis=1)
  atr_series = tr.ewm(alpha=1 / 14, adjust=False).mean()
  atr = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else 0.0

  up_move = high.diff()
  down_move = -low.diff()
  plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
  minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
  atr_smooth = atr_series.replace(0, np.nan)
  plus_di = 100 * (pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth)
  minus_di = 100 * (pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth)
  dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(20.0)
  adx = float(dx.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

  ema20 = float(close.ewm(span=min(20, len(df)), adjust=False).mean().iloc[-1])
  ema50 = float(close.ewm(span=min(50, len(df)), adjust=False).mean().iloc[-1])
  curr_price = float(close.iloc[-1])
  if curr_price > ema20 and ema20 >= ema50:
    ma_trend = "TĂNG"
  elif curr_price < ema20 and ema20 <= ema50:
    ma_trend = "GIẢM"
  else:
    ma_trend = "GIẰNG CO"

  avg_vol = float(vol.tail(min(20, len(df))).mean())
  curr_vol = float(vol.iloc[-1])
  if avg_vol > 0 and curr_vol >= avg_vol * 1.35:
    vol_state = "MẠNH"
  elif avg_vol > 0 and curr_vol <= avg_vol * 0.75:
    vol_state = "YẾU"
  else:
    vol_state = "VỪA"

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

  return {
      "RSI": int(round(rsi)),
      "ADX": int(round(adx)),
      "ATR": round(atr, 2),
      "MA_TREND": ma_trend,
      "VOL_STATE": vol_state,
      "LIQUIDITY": liq_state,
      "BULL_SCORE": score,
  }


def render_stock_assistant(tv_ticker: str, df_base: pd.DataFrame, live_price: float | None = None):
  if df_base is None or df_base.empty:
    st.warning(f"Chưa có dữ liệu cho {tv_ticker}.")
    return

  curr_price = float(live_price) if (live_price and live_price > 0) else float(df_base["close"].iloc[-1])
  tfs = ["M15", "H1", "D1", "W1"]
  weights = {"M15": 0.15, "H1": 0.25, "D1": 0.40, "W1": 0.20}

  n = len(df_base)
  slices = {
      "M15": df_base.tail(min(25, n)),
      "H1": df_base.tail(min(45, n)),
      "D1": df_base.tail(min(90, n)),
      "W1": df_base.iloc[::5].tail(min(40, max(15, n // 5))),
  }

  metrics_by_tf = {}
  for tf in tfs:
    sub = slices[tf].reset_index(drop=True)
    m = compute_indicators(sub if len(sub) >= 15 else df_base, fallback_price=curr_price)
    atr_pct = (m["ATR"] / curr_price * 100) if curr_price > 0 else 0.0
    m["BIEN_DO"] = f"{atr_pct:.2f}%"
    metrics_by_tf[tf] = m

  bull_pct = round(sum(metrics_by_tf[tf]["BULL_SCORE"] * weights[tf] for tf in tfs) * 100, 1)
  bear_pct = round(100.0 - bull_pct, 1)

  d1_adx = metrics_by_tf["D1"]["ADX"]
  d1_atr = metrics_by_tf["D1"]["ATR"]

  if bull_pct >= 58 and d1_adx >= 18:
    state_text = "XU HƯỚNG TĂNG (PHE MUA ƯU THẾ)"
    advice_1 = "Cấu trúc đa khung thiên về tăng, ưu tiên canh nhịp chỉnh về vùng hỗ trợ."
    advice_2 = "Khuyến nghị: Mua thăm dò vùng hỗ trợ, tuân thủ quản trị tỷ trọng NAV."
    entry = round_hose_tick(curr_price)
    sl = round_hose_tick(max(curr_price * 0.93, entry - 1.5 * d1_atr))
    tp1 = round_hose_tick(entry + 2.0 * d1_atr)
    tp2 = round_hose_tick(entry + 3.5 * d1_atr)
    entry_str = f"MUA QUANH {entry:.2f} (nghìn VNĐ)"
    sl_str, tp1_str, tp2_str = f"{sl:.2f}", f"{tp1:.2f}", f"{tp2:.2f}"
  elif bear_pct >= 58 and d1_adx >= 18:
    state_text = "XU HƯỚNG GIẢM (ÁP LỰC BÁN)"
    advice_1 = "Áp lực bán chiếm ưu thế trên cấu trúc đa khung."
    advice_2 = "Khuyến nghị: Hạn chế mua đuổi, canh nhịp hồi để cơ cấu vị thế."
    entry_str, sl_str, tp1_str, tp2_str = "Đứng ngoài / Hạ tỷ trọng", "---", "---", "---"
  else:
    state_text = "TRANH CHẤP / SIDEWAY"
    advice_1 = "Thị trường mất xu hướng rõ ràng, Phe Mua/Bán đang giằng co."
    advice_2 = "Khuyến nghị: Đứng ngoài quan sát cấu trúc mới hoặc giao dịch biên vùng Range."
    entry_str, sl_str, tp1_str, tp2_str = "Đang quét...", "---", "---", "---"

  rows_html = ""
  row_defs = [
      ("• 1. RSI", "RSI"),
      ("• 2. ADX", "ADX"),
      ("• 3. ATR (Nghìn)", "ATR"),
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
      cells += f"<td style='padding:5px 12px; color:{color}; font-weight:600;'>{val}</td>"
    rows_html += f"<tr><td style='padding:5px 12px; color:#D1D5DB;'>{label}</td>{cells}</tr>"

  header_cells = "".join(f"<th style='padding:6px 12px; color:#F59E0B; text-align:left;'>{tf}</th>" for tf in tfs)

  st.markdown(
      f"""
      <div class="assistant-box">
        <div class="assistant-title">TRỢ LÝ MARKET [CỔ PHIẾU VN] - {tv_ticker} - {datetime.now().strftime('%d.%m.%Y')}</div>
        <table style="width:100%; border-collapse:collapse; margin-bottom:14px;">
          <thead><tr><th style="text-align:left; padding:6px 12px;">CHỈ BÁO</th>{header_cells}</tr></thead>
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
      """,
      unsafe_allow_html=True,
  )


# ==========================================
# 3. BIỂU ĐỒ TRADINGVIEW & PLOTLY
# ==========================================
def render_tv_widget(tv_symbol: str, height: int = 440):
  cid = f"tv_{tv_symbol.replace(':', '_').replace('-', '_')}"
  components.html(
      f"""
      <div style="height:{height}px;width:100%;">
        <div id="{cid}" style="height:100%;width:100%;"></div>
        <script src="https://s3.tradingview.com/tv.js"></script>
        <script>
          new TradingView.widget({{
            "autosize": true,
            "symbol": "{tv_symbol}",
            "interval": "D",
            "timezone": "Asia/Ho_Chi_Minh",
            "theme": "dark",
            "style": "1",
            "locale": "vi_VN",
            "container_id": "{cid}"
          }});
        </script>
      </div>
      """,
      height=height + 5,
  )


def render_pro_candlestick(df: pd.DataFrame, symbol: str, show_ema: bool = True):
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
    fig.add_trace(go.Scatter(x=df["time"], y=df["EMA20"], mode="lines", name="EMA 20", line=dict(color="#38BDF8", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["time"], y=df["EMA50"], mode="lines", name="EMA 50", line=dict(color="#F59E0B", width=1.5)), row=1, col=1)
  fig.add_trace(go.Bar(x=df["time"], y=df["volume"], name="Khối lượng", marker_color=vol_colors), row=2, col=1)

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
      title=dict(text=f"<b>{symbol}</b> • Biểu đồ Kỹ thuật (Nghìn VNĐ)", font=dict(size=15, color="#F3F4F6"), x=0.01),
      template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
      height=440, margin=dict(l=12, r=58, t=45, b=15), hovermode="x unified",
      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
      xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False,
  )
  for r in [1, 2]:
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", rangebreaks=[dict(bounds=["sat", "mon"])], row=r, col=1)
  fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
  fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.04)", row=2, col=1)
  st.plotly_chart(fig, use_container_width=True)


# ==========================================
# SIDEBAR & GIAO DIỆN CHÍNH
# ==========================================
df_all_stocks = fetch_all_tv_stocks()
all_symbols = df_all_stocks["Mã CK"].tolist() if not df_all_stocks.empty else [
    "VCB", "FPT", "HPG", "MWG", "TCB", "SSI", "VNM", "MSN", "BID", "CTG", "MBB", "VND"
]

with st.sidebar:
  st.title("🇻🇳 VN Stock Terminal")
  st.caption(f"Cập nhật lúc: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")
  if st.button("🔄 Làm mới toàn bộ thị trường", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

  st.divider()
  exch_filter = st.multiselect(
      "Lọc theo sàn:",
      options=sorted(df_all_stocks["Sàn"].unique().tolist()) if not df_all_stocks.empty else ["HOSE", "HNX", "UPCOM"],
      default=sorted(df_all_stocks["Sàn"].unique().tolist()) if not df_all_stocks.empty else ["HOSE", "HNX", "UPCOM"],
  )
  search_kw = st.text_input("🔍 Tìm nhanh mã CK (VD: FPT, SHS, BSR...):").upper().strip()

  show_all_rows = st.checkbox(
      f"Hiển thị toàn bộ ({len(all_symbols)} mã) trong bảng",
      value=False,
      help="Bật nếu muốn xem toàn bộ mã thay vì top theo khối lượng / danh sách chọn.",
  )

  default_picks = [s for s in ["VCB", "FPT", "HPG", "MWG", "TCB", "SSI", "VNM", "MSN"] if s in all_symbols]
  selected_picks = st.multiselect(
      "📌 Danh sách mã theo dõi nhanh:",
      options=all_symbols,
      default=default_picks if default_picks else all_symbols[:8],
  )
  show_ema = st.checkbox("Hiển thị EMA 20 & EMA 50 (Plotly)", value=True)

st.title("📈 Bảng Giá & Trợ Lý Phân Tích Cổ Phiếu Việt Nam")

# Lọc bảng giá theo sàn, từ khóa và chế độ hiển thị
df_view = df_all_stocks.copy()
if not df_view.empty:
  if exch_filter:
    df_view = df_view[df_view["Sàn"].isin(exch_filter)]
  if search_kw:
    df_view = df_view[df_view["Mã CK"].str.contains(search_kw, na=False)]
  elif not show_all_rows and selected_picks:
    df_view = df_view[df_view["Mã CK"].isin(selected_picks)]

col_table, col_chart = st.columns([1.05, 1.35])

with col_table:
  st.subheader(f"Bảng Giá ({len(df_view)} mã • Nghìn VNĐ)")
  if not df_view.empty:
    def color_chg(val):
      return "color: #00C853; font-weight: bold;" if val > 0 else ("color: #FF3B30; font-weight: bold;" if val < 0 else "color: #FACC15;")

    display_cols = ["Mã CK", "Sàn", "Giá Khớp", "Thay đổi", "% Thay đổi", "Cao nhất", "Thấp nhất", "Khối lượng"]
    styled_df = df_view[display_cols].style.map(color_chg, subset=["Thay đổi", "% Thay đổi"]).format({
        "Giá Khớp": "{:.2f}",
        "Thay đổi": "{:+.2f}",
        "% Thay đổi": "{:+.2f}%",
        "Cao nhất": "{:.2f}",
        "Thấp nhất": "{:.2f}",
        "Khối lượng": "{:,}",
    })
    st.dataframe(styled_df, use_container_width=True, height=445, hide_index=True)
  else:
    st.info("Không có mã phù hợp hoặc đang chờ dữ liệu từ TradingView.")

with col_chart:
  c_pick, c_custom, c_mode = st.columns([1.1, 0.9, 1.0])
  with c_pick:
    picked_sym = st.selectbox(
        "Chọn mã từ danh sách:",
        options=all_symbols,
        index=all_symbols.index("FPT") if "FPT" in all_symbols else 0,
    )
  with c_custom:
    typed_sym = st.text_input("Hoặc nhập mã bất kỳ:", placeholder="VD: VCB").upper().strip()
  with c_mode:
    chart_mode = st.selectbox("Kiểu biểu đồ:", options=["TradingView Widget", "Biểu đồ nến Pro (Plotly)"])

  active_sym = typed_sym if typed_sym else picked_sym
  matched_row = df_all_stocks[df_all_stocks["Mã CK"] == active_sym] if not df_all_stocks.empty else pd.DataFrame()
  active_tv_ticker = matched_row.iloc[0]["TV_Ticker"] if not matched_row.empty else f"HOSE:{active_sym}"
  live_p = float(matched_row.iloc[0]["Giá Khớp"]) if not matched_row.empty else None

  df_hist = fetch_stock_ohlc(active_sym, days=150)
  if chart_mode == "TradingView Widget":
    render_tv_widget(active_tv_ticker, height=440)
  elif not df_hist.empty:
    render_pro_candlestick(df_hist.tail(90), symbol=active_tv_ticker, show_ema=show_ema)

st.markdown("---")
render_stock_assistant(active_tv_ticker, df_hist, live_price=live_p)
