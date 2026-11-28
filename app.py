from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="VN Market & Crypto Terminal - Bảng Giá & Biểu Đồ Chuyên Sâu",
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
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# HÀM THIẾT KẾ BIỂU ĐỒ NẾN SẮC NÉT (PRO CHART)
# ==========================================
def render_pro_candlestick(
    df: pd.DataFrame,
    symbol: str,
    unit_label: str = "Nghìn VNĐ",
    is_stock: bool = True,
    show_ema: bool = True,
):
  """
    Vẽ biểu đồ nến 2 tầng (Giá + Khối lượng) chuẩn giao diện TradingView:
    - Tầng 1 (75%): Nến Nhật sắc nét + EMA 20 / EMA 50 + Đường giá hiện tại
    - Tầng 2 (25%): Cột khối lượng đồng bộ màu tăng/giảm
    """
  df = df.copy().sort_values("time").reset_index(drop=True)
  df["EMA20"] = df["close"].ewm(span=20, adjust=False).mean()
  df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()

  # Màu cột khối lượng theo nến tăng/giảm
  vol_colors = [
      "rgba(0, 200, 83, 0.55)"
      if c >= o
      else "rgba(255, 59, 48, 0.55)"
      for c, o in zip(df["close"], df["open"])
  ]

  fig = make_subplots(
      rows=2,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.04,
      row_heights=[0.74, 0.26],
  )

  # 1. Biểu đồ Nến Nhật
  fig.add_trace(
      go.Candlestick(
          x=df["time"],
          open=df["open"],
          high=df["high"],
          low=df["low"],
          close=df["close"],
          name="Giá",
          increasing=dict(
              line=dict(color="#00C853", width=1.2), fillcolor="#00C853"
          ),
          decreasing=dict(
              line=dict(color="#FF3B30", width=1.2), fillcolor="#FF3B30"
          ),
      ),
      row=1,
      col=1,
  )

  # 2. Đường xu hướng EMA 20 & EMA 50
  if show_ema and len(df) >= 5:
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["EMA20"],
            mode="lines",
            name="EMA 20",
            line=dict(color="#38BDF8", width=1.5),
            hovertemplate="EMA 20: %{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["EMA50"],
            mode="lines",
            name="EMA 50",
            line=dict(color="#F59E0B", width=1.5),
            hovertemplate="EMA 50: %{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

  # 3. Cột Khối lượng giao dịch
  fig.add_trace(
      go.Bar(
          x=df["time"],
          y=df["volume"],
          name="Khối lượng",
          marker_color=vol_colors,
          hovertemplate="KL: %{y:,.0f}<extra></extra>",
      ),
      row=2,
      col=1,
  )

  # 4. Đường kẻ ngang đánh dấu mức giá đóng cửa mới nhất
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
      annotation_font=dict(color="#FFFFFF", size=11, family="Inter, sans-serif"),
      annotation_bgcolor=line_color,
      row=1,
      col=1,
  )

  # 5. Tinh chỉnh Layout sắc nét, font chữ rõ ràng, bỏ khoảng trống cuối tuần cho CK
  fig.update_layout(
      title=dict(
          text=f"<b>{symbol}</b> • Biểu đồ Kỹ thuật & Khối lượng ({unit_label})",
          font=dict(size=15, color="#F3F4F6", family="Inter, sans-serif"),
          x=0.01,
          y=0.97,
      ),
      template="plotly_dark",
      paper_bgcolor="#0E1117",
      plot_bgcolor="#0E1117",
      height=460,
      margin=dict(l=12, r=58, t=48, b=16),
      hovermode="x unified",
      hoverlabel=dict(
          bgcolor="#161B22",
          bordercolor="#30363D",
          font=dict(size=12, color="#F9FAFB", family="Inter, sans-serif"),
      ),
      legend=dict(
          orientation="h",
          yanchor="bottom",
          y=1.01,
          xanchor="right",
          x=1.0,
          font=dict(size=11, color="#D1D5DB"),
          bgcolor="rgba(0,0,0,0)",
      ),
      xaxis_rangeslider_visible=False,
      xaxis2_rangeslider_visible=False,
  )

  # Tùy chỉnh trục X & Crosshair
  rangebreaks = [dict(bounds=["sat", "mon"])] if is_stock else []
  for r in [1, 2]:
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(255, 255, 255, 0.06)",
        zeroline=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="rgba(255, 255, 255, 0.35)",
        spikethickness=1,
        spikedash="dash",
        rangebreaks=rangebreaks,
        tickfont=dict(size=11, color="#9CA3AF"),
        row=r,
        col=1,
    )

  # Tùy chỉnh trục Y (đặt bên phải giống TradingView để dễ soi giá hiện tại)
  fig.update_yaxes(
      side="right",
      showgrid=True,
      gridcolor="rgba(255, 255, 255, 0.06)",
      zeroline=False,
      showspikes=True,
      spikemode="across",
      spikecolor="rgba(255, 255, 255, 0.35)",
      spikethickness=1,
      spikedash="dash",
      tickfont=dict(size=11, color="#9CA3AF"),
      title_text=unit_label,
      title_font=dict(size=11, color="#9CA3AF"),
      row=1,
      col=1,
  )
  fig.update_yaxes(
      side="right",
      showgrid=True,
      gridcolor="rgba(255, 255, 255, 0.04)",
      zeroline=False,
      tickfont=dict(size=10, color="#6B7280"),
      title_text="KL",
      title_font=dict(size=10, color="#6B7280"),
      row=2,
      col=1,
  )

  st.plotly_chart(
      fig,
      use_container_width=True,
      config={
          "displayModeBar": True,
          "displaylogo": False,
          "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
          "toImageButtonOptions": {
              "format": "png",
              "filename": f"chart_{symbol}",
              "scale": 3,  # Xuất ảnh độ phân giải cao 3x (Retina)
          },
      },
  )


# ==========================================
# 1. MODULE DỮ LIỆU CỔ PHIẾU VIỆT NAM
# ==========================================
def generate_fallback_history(symbol: str, days: int = 90) -> pd.DataFrame:
  base_prices = {
      "VCB": 92.5,
      "BID": 29.35,
      "CTG": 29.40,
      "TCB": 19.50,
      "MBB": 18.20,
      "FPT": 44.60,
      "MWG": 64.50,
      "PNJ": 98.00,
      "HPG": 19.90,
      "HSG": 20.80,
      "SSI": 26.50,
      "VND": 15.20,
      "VCI": 34.80,
      "VNM": 66.20,
      "MSN": 68.90,
      "VIC": 41.20,
      "VHM": 43.00,
      "GAS": 68.00,
  }
  seed = sum(ord(c) for c in symbol)
  rng = np.random.default_rng(seed)
  dates = pd.bdate_range(end=datetime.now(), periods=days)
  start_price = base_prices.get(symbol, 50.0)
  returns = rng.normal(0.0008, 0.015, size=days)
  closes = start_price * np.cumprod(1 + returns)
  opens = np.roll(closes, 1)
  opens[0] = start_price * (1 + rng.normal(0, 0.005))
  highs = np.maximum(opens, closes) * (1 + rng.uniform(0.002, 0.016, size=days))
  lows = np.minimum(opens, closes) * (1 - rng.uniform(0.002, 0.016, size=days))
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
  start_ts = int((datetime.now() - timedelta(days=days + 30)).timestamp())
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
    return "🟡 Trung lập"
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
# SIDEBAR: ĐIỀU KHIỂN
# ==========================================
with st.sidebar:
  st.title("🇻🇳 VN & Global Terminal")
  st.caption(f"Cập nhật lúc: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")

  if st.button("🔄 Làm mới dữ liệu ngay", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

  st.divider()
  st.subheader("🎨 Tùy chọn Biểu đồ")
  show_ema_lines = st.checkbox("Hiển thị đường EMA 20 & EMA 50", value=True)

  st.divider()
  st.subheader("📌 Danh mục Cổ phiếu VN")
  default_watchlist = ["VCB", "FPT", "HPG", "MWG", "TCB", "SSI", "VNM", "MSN"]
  selected_watchlist = st.multiselect(
      "Chọn mã cổ phiếu:",
      options=[
          "VCB",
          "BID",
          "CTG",
          "TCB",
          "MBB",
          "FPT",
          "MWG",
          "PNJ",
          "HPG",
          "HSG",
          "SSI",
          "VND",
          "VCI",
          "VNM",
          "MSN",
          "VIC",
          "VHM",
          "GAS",
      ],
      default=default_watchlist,
  )

  st.divider()
  st.subheader("🪙 Danh mục Crypto (TradingView)")
  default_coins = ["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX"]
  selected_coins = st.multiselect(
      "Chọn đồng coin theo dõi:",
      options=[
          "BTC",
          "ETH",
          "SOL",
          "BNB",
          "XRP",
          "ADA",
          "DOGE",
          "AVAX",
          "TON",
          "LINK",
          "DOT",
          "SUI",
          "NEAR",
          "LTC",
      ],
      default=default_coins,
  )

  st.divider()
  st.subheader("🔔 Cảnh báo mục tiêu giá CK")
  alert_symbol = st.selectbox(
      "Chọn mã theo dõi",
      options=selected_watchlist if selected_watchlist else ["SSI"],
  )
  target_price = st.number_input(
      "Giá mục tiêu (nghìn VNĐ)", min_value=1.0, value=30.0, step=0.5
  )

# ==========================================
# GIAO DIỆN CHÍNH
# ==========================================
st.title("📊 Bảng Giá Cổ Phiếu, Trái Phiếu & Tiền Điện Tử (TradingView)")

df_crypto_top = fetch_tradingview_crypto(["BTC", "ETH"])
btc_val, btc_delta = "N/A", None
eth_val, eth_delta = "N/A", None
if not df_crypto_top.empty:
  btc_row = df_crypto_top[df_crypto_top["Coin"] == "BTC"]
  eth_row = df_crypto_top[df_crypto_top["Coin"] == "ETH"]
  if not btc_row.empty:
    btc_val = f"${btc_row.iloc[0]['Giá (USDT)']:,.2f}"
    btc_delta = f"{btc_row.iloc[0]['% 24h']:+.2f}%"
  if not eth_row.empty:
    eth_val = f"${eth_row.iloc[0]['Giá (USDT)']:,.2f}"
    eth_delta = f"{eth_row.iloc[0]['% 24h']:+.2f}%"

col1, col2, col3, col4 = st.columns(4)
with col1:
  st.metric(
      label="VN-INDEX (Tham chiếu)", value="1,653.90", delta="+24.22 (+1.49%)"
  )
with col2:
  st.metric(label="Lợi suất TPCP 10Y", value="2.92%", delta="+0.03%")
with col3:
  st.metric(label="BTC/USDT (TradingView)", value=btc_val, delta=btc_delta)
with col4:
  st.metric(label="ETH/USDT (TradingView)", value=eth_val, delta=eth_delta)

st.markdown("---")

tab_stock, tab_crypto, tab_bond = st.tabs([
    "📈 CỔ PHIẾU VIỆT NAM",
    "🪙 TIỀN ĐIỆN TỬ (TRADINGVIEW)",
    "📜 TRÁI PHIẾU (CHÍNH PHỦ & DN)",
])

# ------------------------------------------
# TAB 1: CỔ PHIẾU VIỆT NAM
# ------------------------------------------
with tab_stock:
  col_table, col_chart = st.columns([1.05, 1.35])

  with col_table:
    st.subheader("Bảng Giá Trực Tuyến (Đơn vị: Nghìn VNĐ)")
    if selected_watchlist:
      df_quotes, is_demo = get_watchlist_quotes(selected_watchlist)
      if is_demo:
        st.caption("ℹ️ Đang hiển thị dữ liệu dự phòng cho một số/toàn bộ mã.")

      if not df_quotes.empty:
        alert_row = df_quotes[df_quotes["Mã CK"] == alert_symbol]
        if not alert_row.empty:
          curr_p = alert_row.iloc[0]["Giá Khớp"]
          if curr_p >= target_price:
            st.success(
                f"🎯 CẢNH BÁO: Mã **{alert_symbol}** đã đạt giá **{curr_p}**"
                f" (Mục tiêu: {target_price})!"
            )

        def color_change(val):
          if val > 0:
            return "color: #00C853; font-weight: bold;"
          elif val < 0:
            return "color: #FF3B30; font-weight: bold;"
          return "color: #FFD60A;"

        styled_df = df_quotes.style.map(
            color_change, subset=["Thay đổi", "% Thay đổi"]
        ).format({
            "Giá Khớp": "{:.2f}",
            "Thay đổi": "{:+.2f}",
            "% Thay đổi": "{:+.2f}%",
            "Cao nhất": "{:.2f}",
            "Thấp nhất": "{:.2f}",
            "Khối lượng": "{:,}",
        })
        st.dataframe(
            styled_df, use_container_width=True, height=470, hide_index=True
        )
    else:
      st.info("Vui lòng chọn ít nhất 1 mã cổ phiếu ở thanh bên trái.")

  with col_chart:
    c_sym, c_days = st.columns([1, 1])
    with c_sym:
      chart_symbol = st.selectbox(
          "Chọn mã xem biểu đồ:",
          options=selected_watchlist if selected_watchlist else ["SSI"],
      )
    with c_days:
      timeframe = st.selectbox(
          "Khung thời gian:",
          options=[30, 90, 180, 365],
          index=1,
          format_func=lambda x: f"{x} ngày gần nhất",
      )

    df_hist, _ = get_stock_history(chart_symbol, days=timeframe)
    if not df_hist.empty:
      render_pro_candlestick(
          df_hist,
          symbol=chart_symbol,
          unit_label="Nghìn VNĐ",
          is_stock=True,
          show_ema=show_ema_lines,
      )

# ------------------------------------------
# TAB 2: CRYPTO TỪ TRADINGVIEW
# ------------------------------------------
with tab_crypto:
  c_left, c_right = st.columns([1.05, 1.35])

  with c_left:
    st.subheader("Bảng Giá Crypto (TradingView / Binance)")
    if selected_coins:
      df_crypto = fetch_tradingview_crypto(selected_coins)
      if not df_crypto.empty:

        def color_crypto(val):
          if val > 0:
            return "color: #00C853; font-weight: bold;"
          elif val < 0:
            return "color: #FF3B30; font-weight: bold;"
          return "color: #FFD60A;"

        styled_crypto = df_crypto.style.map(
            color_crypto, subset=["Biến động ($)", "% 24h"]
        ).format({
            "Giá (USDT)": "{:,.4f}",
            "Biến động ($)": "{:+,.4f}",
            "% 24h": "{:+.2f}%",
            "Cao 24h": "{:,.4f}",
            "Thấp 24h": "{:,.4f}",
            "KL 24h": "{:,.0f}",
        })
        st.dataframe(
            styled_crypto, use_container_width=True, height=470, hide_index=True
        )
      else:
        st.warning("Không thể kết nối tới TradingView Scanner lúc này.")
    else:
      st.info("Vui lòng chọn ít nhất 1 đồng coin ở thanh bên trái.")

  with c_right:
    cc_sym, cc_mode = st.columns([1, 1])
    with cc_sym:
      selected_coin_chart = st.selectbox(
          "Chọn đồng coin:",
          options=selected_coins if selected_coins else ["BTC"],
      )
    with cc_mode:
      chart_engine = st.selectbox(
          "Kiểu biểu đồ:",
          options=[
              "Biểu đồ nến Pro (Plotly + Volume + EMA)",
              "TradingView Widget (Trực tiếp)",
          ],
      )

    if chart_engine == "TradingView Widget (Trực tiếp)":
      tv_widget_html = f"""
      <div class="tradingview-widget-container" style="height:460px;width:100%;">
        <div id="tradingview_crypto_chart" style="height:100%;width:100%;"></div>
        <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
        <script type="text/javascript">
        new TradingView.widget({{
          "autosize": true,
          "symbol": "BINANCE:{selected_coin_chart}USDT",
          "interval": "60",
          "timezone": "Asia/Ho_Chi_Minh",
          "theme": "dark",
          "style": "1",
          "locale": "vi_VN",
          "enable_publishing": false,
          "hide_top_toolbar": false,
          "save_image": false,
          "container_id": "tradingview_crypto_chart"
        }});
        </script>
      </div>
      """
      components.html(tv_widget_html, height=465)
    else:
      df_c_hist = fetch_crypto_ohlc(selected_coin_chart, days=90)
      if not df_c_hist.empty:
        render_pro_candlestick(
            df_c_hist,
            symbol=f"{selected_coin_chart}/USDT",
            unit_label="USDT",
            is_stock=False,
            show_ema=show_ema_lines,
        )

# ------------------------------------------
# TAB 3: TRÁI PHIẾU VIỆT NAM
# ------------------------------------------
with tab_bond:
  st.subheader("Bảng Theo Dõi Trái Phiếu Chính Phủ & Doanh Nghiệp")
  df_bonds = get_bond_market_data()

  col_filter1, _ = st.columns([1, 2])
  with col_filter1:
    bond_type_filter = st.multiselect(
        "Lọc theo nhóm phát hành:",
        options=df_bonds["Loại"].unique(),
        default=df_bonds["Loại"].unique(),
    )

  filtered_bonds = df_bonds[df_bonds["Loại"].isin(bond_type_filter)]
  st.dataframe(
      filtered_bonds.style.format({
          "Lãi suất danh nghĩa (%)": "{:.2f}%",
          "Lợi suất đáo hạn YTM (%)": "{:.2f}%",
          "Mệnh giá (VNĐ)": "{:,.0f}",
      }),
      use_container_width=True,
      hide_index=True,
  )

  st.markdown("#### 🧮 Công cụ ước tính dòng tiền Trái phiếu")
  if not filtered_bonds.empty:
    calc_col1, calc_col2, calc_col3 = st.columns(3)
    with calc_col1:
      selected_bond_code = st.selectbox(
          "Chọn mã trái phiếu:", options=filtered_bonds["Mã TP"]
      )
    with calc_col2:
      bond_qty = st.number_input(
          "Số lượng trái phiếu nắm giữ:", min_value=1, value=100, step=10
      )

    bond_info = filtered_bonds[
        filtered_bonds["Mã TP"] == selected_bond_code
    ].iloc[0]
    total_principal = bond_qty * bond_info["Mệnh giá (VNĐ)"]
    annual_coupon = total_principal * (
        bond_info["Lãi suất danh nghĩa (%)"] / 100
    )

    with calc_col3:
      st.metric(
          label=f"Tiền lãi nhận hàng năm ({bond_info['Tổ chức phát hành']})",
          value=f"{annual_coupon:,.0f} VNĐ",
          delta=f"Vốn gốc: {total_principal:,.0f} VNĐ",
      )
