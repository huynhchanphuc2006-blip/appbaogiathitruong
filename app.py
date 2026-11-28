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
# SIDEBAR: ĐIỀU KHIỂN
# ==========================================
with st.sidebar:
  st.title("🇻🇳 VN & Global Terminal")
  st.caption(f"Cập nhật lúc: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")

  if st.button("🔄 Làm mới dữ liệu ngay", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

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

# Lấy nhanh giá BTC & ETH để hiển thị trên thanh chỉ số trên cùng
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
      label="VN-INDEX (Tham chiếu)", value="1,285.40", delta="+8.25 (+0.65%)"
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
  col_table, col_chart = st.columns([1.1, 1.3])

  with col_table:
    st.subheader("Bảng Giá Trực Tuyến (Đơn vị: Nghìn VNĐ)")
    if selected_watchlist:
      df_quotes, is_demo = get_watchlist_quotes(selected_watchlist)
      if is_demo:
        st.caption(
            "ℹ️ Đang dùng dữ liệu mô phỏng dự phòng cho một số/toàn bộ mã."
        )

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
            return "color: #00C805; font-weight: bold;"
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
            styled_df, use_container_width=True, height=420, hide_index=True
        )
    else:
      st.info("Vui lòng chọn ít nhất 1 mã cổ phiếu ở thanh bên trái.")

  with col_chart:
    st.subheader("Biểu Đồ Phân Tích Kỹ Thuật")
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
      fig = go.Figure(
          data=[
              go.Candlestick(
                  x=df_hist["time"],
                  open=df_hist["open"],
                  high=df_hist["high"],
                  low=df_hist["low"],
                  close=df_hist["close"],
                  increasing_line_color="#00C805",
                  decreasing_line_color="#FF3B30",
                  name=chart_symbol,
              )
          ]
      )
      fig.update_layout(
          title=f"Biểu đồ nến Nhật - {chart_symbol}",
          yaxis_title="Giá (Nghìn VNĐ)",
          xaxis_rangeslider_visible=False,
          template="plotly_dark",
          height=400,
          margin=dict(l=10, r=10, t=40, b=10),
      )
      st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------
# TAB 2: CRYPTO TỪ TRADINGVIEW
# ------------------------------------------
with tab_crypto:
  c_left, c_right = st.columns([1.15, 1.25])

  with c_left:
    st.subheader("Bảng Giá Crypto (Nguồn: TradingView / Binance)")
    if selected_coins:
      df_crypto = fetch_tradingview_crypto(selected_coins)
      if not df_crypto.empty:

        def color_crypto(val):
          if val > 0:
            return "color: #00C805; font-weight: bold;"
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
            styled_crypto, use_container_width=True, height=430, hide_index=True
        )
      else:
        st.warning("Không thể kết nối tới TradingView Scanner lúc này.")
    else:
      st.info("Vui lòng chọn ít nhất 1 đồng coin ở thanh bên trái.")

  with c_right:
    st.subheader("Biểu Đồ Nến Crypto")
    cc_sym, cc_mode = st.columns([1, 1])
    with cc_sym:
      selected_coin_chart = st.selectbox(
          "Chọn đồng coin:",
          options=selected_coins if selected_coins else ["BTC"],
      )
    with cc_mode:
      chart_engine = st.selectbox(
          "Kiểu hiển thị biểu đồ:",
          options=["TradingView Widget (Trực tiếp)", "Biểu đồ nến Plotly"],
      )

    if chart_engine == "TradingView Widget (Trực tiếp)":
      tv_widget_html = f"""
      <div class="tradingview-widget-container" style="height:410px;width:100%;">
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
      components.html(tv_widget_html, height=420)
    else:
      df_c_hist = fetch_crypto_ohlc(selected_coin_chart, days=90)
      if not df_c_hist.empty:
        fig_c = go.Figure(
            data=[
                go.Candlestick(
                    x=df_c_hist["time"],
                    open=df_c_hist["open"],
                    high=df_c_hist["high"],
                    low=df_c_hist["low"],
                    close=df_c_hist["close"],
                    increasing_line_color="#00C805",
                    decreasing_line_color="#FF3B30",
                    name=f"{selected_coin_chart}/USDT",
                )
            ]
        )
        fig_c.update_layout(
            title=f"Biểu đồ nến ngày - {selected_coin_chart}/USDT",
            yaxis_title="Giá (USDT)",
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            height=410,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_c, use_container_width=True)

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
