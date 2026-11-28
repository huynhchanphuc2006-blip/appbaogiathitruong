import time
from datetime import datetime, timedelta
import pandas as pd
import streamlit as st

# Cấu hình trang (Phải đặt ở dòng đầu tiên của Streamlit)
st.set_page_config(
    page_title="VN Market Terminal - Bảng Giá Cổ Phiếu & Trái Phiếu",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import an toàn cho Plotly
try:
  import plotly.graph_objects as go

  PLOTLY_AVAILABLE = True
except ImportError:
  go = None
  PLOTLY_AVAILABLE = False

# Import thư viện dữ liệu chứng khoán Việt Nam (hỗ trợ cả vnstock3 và vnstock)
VNSTOCK_MODE = None
try:
  from vnstock3 import Vnstock

  VNSTOCK_MODE = "vnstock3"
except ImportError:
  try:
    from vnstock import Vnstock as VnstockLegacy

    VNSTOCK_MODE = "vnstock"
  except ImportError:
    VNSTOCK_MODE = None

# ==========================================
# CSS TÙY CHỈNH CHO GIAO DIỆN TÀI CHÍNH
# ==========================================
st.markdown(
    """
<style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        font-weight: 600;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# HÀM LẤY DỮ LIỆU (CÓ CACHE ĐỂ TỐI ƯU TỐC ĐỘ)
# ==========================================
@st.cache_data(ttl=60)
def get_stock_history(symbol: str, days: int = 90):
  """Lấy dữ liệu lịch sử giá cổ phiếu"""
  if VNSTOCK_MODE is None:
    return pd.DataFrame()

  end_date = datetime.now().strftime("%Y-%m-%d")
  start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

  try:
    if VNSTOCK_MODE == "vnstock3":
      stock = Vnstock().stock(symbol=symbol, source="VCI")
      df = stock.quote.history(start=start_date, end=end_date, interval="1D")
    else:
      df = VnstockLegacy().stock(symbol=symbol, source="VCI").quote.history(
          start=start_date, end=end_date, interval="1D"
      )
    return df if df is not None else pd.DataFrame()
  except Exception as e:
    st.error(f"Lỗi tải dữ liệu mã {symbol}: {e}")
    return pd.DataFrame()


@st.cache_data(ttl=30)
def get_watchlist_quotes(symbols: list):
  """Lấy bảng giá tổng hợp cho danh sách mã cổ phiếu"""
  data = []
  for sym in symbols:
    df = get_stock_history(sym, days=7)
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
  return pd.DataFrame(data)


def get_bond_market_data():
  """Dữ liệu tham chiếu thị trường Trái phiếu Việt Nam"""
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
# SIDEBAR: ĐIỀU KHIỂN & CẤU HÌNH
# ==========================================
with st.sidebar:
  st.title("🇻🇳 VN Market Pro")
  st.caption(f"Cập nhật lúc: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")

  if st.button("🔄 Làm mới dữ liệu ngay", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

  st.divider()

  st.subheader("📌 Danh mục theo dõi")
  default_watchlist = ["VCB", "FPT", "HPG", "MWG", "TCB", "SSI", "VNM", "MSN"]
  selected_watchlist = st.multiselect(
      "Chọn các mã hiển thị trên bảng giá:",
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

  st.subheader("🔔 Cảnh báo mục tiêu giá")
  alert_symbol = st.selectbox(
      "Chọn mã theo dõi",
      options=selected_watchlist if selected_watchlist else ["FPT"],
  )
  target_price = st.number_input(
      "Giá mục tiêu (nghìn VNĐ)", min_value=1.0, value=130.0, step=0.5
  )
  st.info(
      f"Hệ thống sẽ đánh dấu nổi bật khi **{alert_symbol}** chạm mốc"
      f" **{target_price:,.2f}**."
  )

# ==========================================
# GIAO DIỆN CHÍNH (MAIN DASHBOARD)
# ==========================================
st.title("📊 Hệ Thống Theo Dõi Giá Cổ Phiếu & Trái Phiếu Việt Nam")

if not PLOTLY_AVAILABLE:
  st.warning(
      "⚠️ Chưa cài `plotly`. Hãy thêm `plotly` vào `requirements.txt` để bật"
      " biểu đồ nến đầy đủ; tạm thời hiển thị biểu đồ đường cơ bản."
  )

if VNSTOCK_MODE is None:
  st.warning(
      "⚠️ Thư viện `vnstock3` / `vnstock` chưa được cài đặt. Hãy thêm vào"
      " `requirements.txt` để tải dữ liệu thực tế."
  )

col1, col2, col3, col4 = st.columns(4)
with col1:
  st.metric(
      label="VN-INDEX (Tham chiếu)", value="1,285.40", delta="+8.25 (+0.65%)"
  )
with col2:
  st.metric(label="VN30-INDEX", value="1,342.15", delta="+11.40 (+0.86%)")
with col3:
  st.metric(label="HNX-INDEX", value="238.90", delta="-0.45 (-0.19%)")
with col4:
  st.metric(label="Lợi suất TPCP 10Y", value="2.92%", delta="+0.03%")

st.markdown("---")

tab_stock, tab_bond = st.tabs([
    "📈 THỊ TRƯỜNG CỔ PHIẾU (HOSE / HNX)",
    "📜 THỊ TRƯỜNG TRÁI PHIẾU (CHÍNH PHỦ & DN)",
])

with tab_stock:
  col_table, col_chart = st.columns([1.1, 1.3])

  with col_table:
    st.subheader("Bảng Giá Trực Tuyến (Đơn vị: Nghìn VNĐ)")
    if selected_watchlist and VNSTOCK_MODE is not None:
      df_quotes = get_watchlist_quotes(selected_watchlist)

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
        st.info("Đang tải dữ liệu hoặc thị trường ngoài giờ giao dịch...")
    else:
      st.info(
          "Vui lòng chọn ít nhất 1 mã cổ phiếu ở thanh bên trái và kiểm tra thư"
          " viện dữ liệu."
      )

  with col_chart:
    st.subheader("Biểu Đồ Phân Tích Kỹ Thuật")
    c_sym, c_days = st.columns([1, 1])
    with c_sym:
      chart_symbol = st.selectbox(
          "Chọn mã xem biểu đồ:",
          options=selected_watchlist if selected_watchlist else ["FPT"],
      )
    with c_days:
      timeframe = st.selectbox(
          "Khung thời gian:",
          options=[30, 90, 180, 365],
          index=1,
          format_func=lambda x: f"{x} ngày gần nhất",
      )

    if VNSTOCK_MODE is not None:
      df_hist = get_stock_history(chart_symbol, days=timeframe)
      if not df_hist.empty:
        if PLOTLY_AVAILABLE:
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
              height=380,
              margin=dict(l=10, r=10, t=40, b=10),
          )
          st.plotly_chart(fig, use_container_width=True)
        else:
          st.line_chart(df_hist.set_index("time")["close"], height=380)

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
