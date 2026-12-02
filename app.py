from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="VN Sector AI Bot - Phân Tích Ngành & BCTC Cả Năm",
    page_icon="🏦",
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
    .bot-box {
        background-color: #070B12;
        border: 1px solid #2A3548;
        border-radius: 10px;
        padding: 18px 22px;
        color: #E5E7EB;
        margin-top: 8px;
    }
    .bot-header {
        color: #38BDF8;
        font-size: 18px;
        font-weight: 800;
        border-bottom: 1px solid #1E293B;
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

# Ánh xạ tên Lĩnh vực & Nhóm ngành TradingView sang Tiếng Việt
SECTOR_VI_MAP = {
    "Finance": "Tài chính (Ngân hàng, Chứng khoán, BĐS, Bảo hiểm)",
    "Consumer Non-Durables": "Hàng tiêu dùng thiết yếu (Thực phẩm, Đồ uống)",
    "Transportation": "Vận tải & Logistics (Hàng không, Cảng biển)",
    "Utilities": "Tiện ích công cộng (Điện, Nước, Khí đốt)",
    "Process Industries": "Công nghiệp chế biến (Hóa chất, Phân bón, Nông sản)",
    "Non-Energy Minerals": "Khoáng sản & Vật liệu (Thép, Xi măng, Đá)",
    "Retail Trade": "Bán lẻ",
    "Consumer Services": "Dịch vụ tiêu dùng & Du lịch",
    "Distribution Services": "Dịch vụ phân phối & Bán buôn",
    "Energy Minerals": "Dầu khí & Năng lượng",
    "Technology Services": "Dịch vụ Công nghệ & Phần mềm",
    "Industrial Services": "Xây dựng & Dịch vụ công nghiệp",
    "Consumer Durables": "Hàng tiêu dùng lâu bền",
    "Producer Manufacturing": "Sản xuất chế tạo & Thiết bị điện",
    "Electronic Technology": "Công nghệ điện tử",
    "Health Technology": "Dược phẩm & Công nghệ y tế",
    "Commercial Services": "Dịch vụ thương mại",
    "Health Services": "Dịch vụ chăm sóc sức khỏe",
    "Communications": "Viễn thông & Truyền thông",
    "Miscellaneous": "Nhóm hỗn hợp",
}

INDUSTRY_VI_MAP = {
    "Major Banks": "Ngân hàng quy mô lớn",
    "Regional Banks": "Ngân hàng thương mại khu vực",
    "Investment Banks/Brokers": "Chứng khoán & Ngân hàng đầu tư",
    "Real Estate Development": "Phát triển Bất động sản",
    "Steel": "Thép & Kim loại",
    "Information Technology Services": "Dịch vụ Công nghệ thông tin",
    "Engineering & Construction": "Xây dựng & Hạ tầng",
    "Electric Utilities": "Điện lực",
    "Food: Major Diversified": "Thực phẩm đa ngành",
    "Food: Meat/Fish/Dairy": "Thủy sản, Thịt & Sữa",
    "Agricultural Commodities/Milling": "Nông sản & Lương thực",
    "Chemicals: Agricultural": "Phân bón & Hóa chất nông nghiệp",
    "Pharmaceuticals: Major": "Dược phẩm",
    "Marine Shipping": "Vận tải biển",
    "Airlines": "Hàng không",
    "Oil Refining/Marketing": "Lọc hóa dầu & Xăng dầu",
    "Gas Distributors": "Phân phối Khí đốt",
    "Specialty Stores": "Bán lẻ chuyên doanh",
    "Life/Health Insurance": "Bảo hiểm nhân thọ & Sức khỏe",
    "Multi-Line Insurance": "Bảo hiểm phi nhân thọ / Hỗn hợp",
}


def normalize_vn_price(val, default: float = 0.0) -> float:
  if val is None or pd.isna(val):
    return default
  p = float(val)
  return p / 1000.0 if p > 500 else p


def safe_float(val, default=np.nan) -> float:
  try:
    if val is None or pd.isna(val):
      return default
    return float(val)
  except Exception:
    return default


# ==========================================
# 1. TẢI TOÀN BỘ CỔ PHIẾU VN KÈM NGÀNH & BCTC CẢ NĂM (FY)
# ==========================================
@st.cache_data(ttl=180)
def fetch_vn_market_with_fundamentals() -> pd.DataFrame:
  """
    Quét toàn bộ cổ phiếu Việt Nam trên TradingView kèm:
    - Phân ngành (sector, industry)
    - Giá & thanh khoản
    - Báo cáo tài chính cả năm (ROE FY, ROA FY, P/E, P/B, Tăng trưởng doanh thu/EPS YoY, Nợ/VCSH, Cổ tức)
    """
  url = "https://scanner.tradingview.com/vietnam/scan"
  payload = {
      "options": {"lang": "vi"},
      "markets": ["vietnam"],
      "symbols": {"query": {"types": ["stock", "dr"]}},
      "columns": [
          "name",                         # 0: Mã CK
          "description",                  # 1: Tên công ty
          "exchange",                     # 2: Sàn
          "sector",                       # 3: Lĩnh vực (Sector)
          "industry",                     # 4: Nhóm ngành chi tiết (Industry)
          "close",                        # 5: Giá khớp
          "change",                       # 6: % Thay đổi
          "volume",                       # 7: Khối lượng
          "market_cap_basic",             # 8: Vốn hóa
          "price_earnings_ttm",           # 9: P/E
          "price_book_fq",                # 10: P/B
          "return_on_equity_fy",          # 11: ROE cả năm (%)
          "return_on_assets_fy",          # 12: ROA cả năm (%)
          "total_revenue_yoy_growth_fy",  # 13: Tăng trưởng doanh thu cả năm YoY (%)
          "earnings_per_share_diluted_yoy_growth_fy",  # 14: Tăng trưởng EPS cả năm YoY (%)
          "debt_to_equity_fq",            # 15: Nợ / Vốn chủ sở hữu
          "dividend_yield_recent",        # 16: Tỷ suất cổ tức (%)
          "ATR",                          # 17: ATR biến động giá
      ],
      "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
      "range": [0, 2000],
  }
  try:
    resp = requests.post(url, json=payload, headers=TV_HEADERS, timeout=18)
    resp.raise_for_status()
    rows = []
    for item in resp.json().get("data", []):
      d = item.get("d", [])
      if len(d) < 18 or not d[0] or d[5] is None:
        continue

      sym = str(d[0]).upper().strip()
      comp_name = str(d[1] or sym).strip()
      exch = str(d[2] or "HOSE").upper().strip()
      sec_raw = str(d[3] or "Miscellaneous").strip()
      ind_raw = str(d[4] or sec_raw).strip()

      sec_vi = SECTOR_VI_MAP.get(sec_raw, sec_raw)
      ind_vi = INDUSTRY_VI_MAP.get(ind_raw, ind_raw)

      close_p = normalize_vn_price(d[5])
      chg_pct = safe_float(d[6], 0.0)
      vol = int(safe_float(d[7], 0.0))
      mkt_cap_bil = safe_float(d[8], 0.0) / 1e9  # Tỷ VNĐ
      pe = safe_float(d[9], np.nan)
      pb = safe_float(d[10], np.nan)
      roe_fy = safe_float(d[11], np.nan)
      roa_fy = safe_float(d[12], np.nan)
      rev_g_fy = safe_float(d[13], np.nan)
      eps_g_fy = safe_float(d[14], np.nan)
      de_ratio = safe_float(d[15], np.nan)
      div_yield = safe_float(d[16], 0.0)
      atr_val = normalize_vn_price(d[17], close_p * 0.02)

      rows.append({
          "Mã CK": sym,
          "Doanh nghiệp": comp_name,
          "Sàn": exch,
          "TV_Ticker": f"{exch}:{sym}",
          "Sector_Raw": sec_raw,
          "Lĩnh vực": sec_vi,
          "Industry_Raw": ind_raw,
          "Nhóm ngành": f"{ind_vi} ({ind_raw})",
          "Giá Khớp": round(close_p, 2),
          "% Ngày": round(chg_pct, 2),
          "Khối lượng": vol,
          "Vốn hóa (Tỷ)": round(mkt_cap_bil, 1),
          "P/E": round(pe, 2) if pd.notna(pe) and 0 < pe < 200 else np.nan,
          "P/B": round(pb, 2) if pd.notna(pb) and 0 < pb < 50 else np.nan,
          "ROE FY (%)": round(roe_fy, 2) if pd.notna(roe_fy) else np.nan,
          "ROA FY (%)": round(roa_fy, 2) if pd.notna(roa_fy) else np.nan,
          "TT Doanh thu FY (%)": round(rev_g_fy, 2) if pd.notna(rev_g_fy) else np.nan,
          "TT EPS FY (%)": round(eps_g_fy, 2) if pd.notna(eps_g_fy) else np.nan,
          "Nợ/VCSH": round(de_ratio, 2) if pd.notna(de_ratio) else np.nan,
          "Cổ tức (%)": round(div_yield, 2) if pd.notna(div_yield) else 0.0,
          "ATR": round(atr_val, 2),
      })
    return pd.DataFrame(rows)
  except Exception:
    return pd.DataFrame()


@st.cache_data(ttl=120)
def fetch_stock_ohlc(symbol: str, days: int = 120) -> pd.DataFrame:
  sym = symbol.upper().strip()
  end_ts = int(datetime.now().timestamp())
  start_ts = int((datetime.now() - timedelta(days=days + 40)).timestamp())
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
  return pd.DataFrame()


# ==========================================
# 2. BOT SO SÁNH BCTC CẢ NĂM TRONG CÙNG NGÀNH
# ==========================================
def score_sector_peers(df_sector: pd.DataFrame, is_bank_sector: bool = False) -> pd.DataFrame:
  """
    Chấm điểm từng cổ phiếu dựa trên Báo cáo tài chính cả năm (FY) so với
    trung vị của các doanh nghiệp cùng ngành, từ đó ước tính:
    - Điểm BCTC Tổng hợp (0 - 100)
    - Xác suất tăng giá (%)
    - Mức độ rủi ro (%)
    - Khuyến nghị hành động
    """
  df = df_sector.copy().reset_index(drop=True)
  if df.empty:
    return df

  # Trung vị ngành để làm chuẩn so sánh ngang (Peer Benchmarking)
  med_roe = df["ROE FY (%)"].median() if df["ROE FY (%)"].notna().any() else 12.0
  med_rev_g = df["TT Doanh thu FY (%)"].median() if df["TT Doanh thu FY (%)"].notna().any() else 8.0
  med_eps_g = df["TT EPS FY (%)"].median() if df["TT EPS FY (%)"].notna().any() else 10.0
  med_pe = df["P/E"].median() if df["P/E"].notna().any() else 12.0
  med_pb = df["P/B"].median() if df["P/B"].notna().any() else 1.5
  med_de = df["Nợ/VCSH"].median() if df["Nợ/VCSH"].notna().any() else 1.2

  scores = []
  win_probs = []
  risk_pcts = []
  actions = []
  reasons = []

  for _, row in df.iterrows():
    pts = 50.0  # Điểm nền trung tính
    note_list = []

    roe = row["ROE FY (%)"]
    roa = row["ROA FY (%)"]
    rev_g = row["TT Doanh thu FY (%)"]
    eps_g = row["TT EPS FY (%)"]
    pe = row["P/E"]
    pb = row["P/B"]
    de = row["Nợ/VCSH"]
    div_y = row["Cổ tức (%)"]
    price = row["Giá Khớp"]
    atr = row["ATR"]
    vol = row["Khối lượng"]

    # 1. Chất lượng sinh lời cả năm (ROE & ROA FY) - tối đa +/- 18 điểm
    if pd.notna(roe):
      if roe >= max(15.0, med_roe * 1.15):
        pts += 14
        note_list.append(f"ROE năm đạt {roe:.1f}% (vượt trung vị ngành {med_roe:.1f}%)")
      elif roe >= med_roe:
        pts += 7
      elif roe < 5.0:
        pts -= 12
        note_list.append(f"ROE năm thấp ({roe:.1f}%)")
    if pd.notna(roa) and roa >= (1.2 if is_bank_sector else 6.0):
      pts += 4

    # 2. Tăng trưởng kết quả kinh doanh cả năm (Doanh thu & EPS YoY) - tối đa +/- 18 điểm
    if pd.notna(eps_g):
      if eps_g >= max(15.0, med_eps_g * 1.1):
        pts += 11
        note_list.append(f"EPS năm tăng mạnh +{eps_g:.1f}%")
      elif eps_g > 0:
        pts += 5
      elif eps_g < -10.0:
        pts -= 10
        note_list.append(f"EPS năm suy giảm {eps_g:.1f}%")

    if pd.notna(rev_g):
      if rev_g >= max(10.0, med_rev_g):
        pts += 7
      elif rev_g < -5.0:
        pts -= 6

    # 3. Định giá tương đối so với ngành (P/E, P/B) - tối đa +/- 12 điểm
    if pd.notna(pe) and pe > 0:
      if pe <= med_pe * 0.85:
        pts += 7
        note_list.append(f"Định giá P/E {pe:.1f}x hấp dẫn hơn ngành ({med_pe:.1f}x)")
      elif pe > med_pe * 1.6:
        pts -= 6
    if pd.notna(pb) and pb > 0:
      if pb <= med_pb * 0.9:
        pts += 5
      elif pb > med_pb * 1.8:
        pts -= 4

    # 4. Cổ tức tiền mặt
    if div_y >= 3.0:
      pts += 4

    # 5. Tính Rủi ro (%) dựa trên: Đòn bẩy Nợ/VCSH (nếu không phải Ngân hàng), biến động ATR%, thanh khoản & thiếu dữ liệu BCTC
    risk = 28.0
    atr_pct = (atr / price * 100) if price > 0 else 2.5
    risk += min(25.0, max(0.0, (atr_pct - 1.5) * 6.5))

    if not is_bank_sector and pd.notna(de):
      if de > max(2.0, med_de * 1.4):
        risk += 14.0
        pts -= 6.0
        note_list.append(f"Đòn bẩy Nợ/VCSH cao ({de:.2f}x)")
      elif de < 0.8:
        risk -= 5.0

    if vol < 50_000:
      risk += 16.0
      pts -= 5.0
      note_list.append("Thanh khoản thấp")
    elif vol >= 1_000_000:
      risk -= 6.0

    missing_bctc = sum(pd.isna(x) for x in [roe, pe, pb, eps_g])
    risk += missing_bctc * 4.5

    final_score = float(np.clip(pts, 10.0, 96.0))
    risk_pct = round(float(np.clip(risk, 12.0, 88.0)), 1)
    # Xác suất tăng giá tích cực (kết hợp điểm BCTC và mức độ ổn định rủi ro)
    prob_up = round(float(np.clip(38.0 + (final_score - 40.0) * 0.65 - (risk_pct - 30.0) * 0.18, 22.0, 84.0)), 1)

    if final_score >= 68 and prob_up >= 58 and risk_pct <= 48:
      rec = "ƯU TIÊN MUA"
    elif final_score >= 56 and prob_up >= 52:
      rec = "THEO DÕI / MUA THĂM DÒ"
    elif final_score < 42 or risk_pct >= 65:
      rec = "TRÁNH / RỦI RO CAO"
    else:
      rec = "TRUNG LẬP"

    scores.append(round(final_score, 1))
    win_probs.append(prob_up)
    risk_pcts.append(risk_pct)
    actions.append(rec)
    reasons.append("; ".join(note_list[:2]) if note_list else "Chỉ số BCTC ở mức trung bình ngành")

  df["Điểm BCTC"] = scores
  df["Xác suất tăng (%)"] = win_probs
  df["Rủi ro (%)"] = risk_pcts
  df["Khuyến nghị Bot"] = actions
  df["Luận điểm BCTC"] = reasons

  df = df.sort_values(by=["Điểm BCTC", "Xác suất tăng (%)"], ascending=[False, False]).reset_index(drop=True)
  df.insert(0, "Hạng", range(1, len(df) + 1))
  return df


def render_tv_widget(tv_symbol: str, height: int = 410):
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


# ==========================================
# SIDEBAR: LỌC HOÀN TOÀN THEO NHÓM NGÀNH
# ==========================================
df_all = fetch_vn_market_with_fundamentals()

if df_all.empty:
  st.error("Không tải được dữ liệu phân ngành từ TradingView lúc này. Vui lòng bấm làm mới.")
  if st.button("🔄 Thử tải lại"):
    st.cache_data.clear()
    st.rerun()
  st.stop()

with st.sidebar:
  st.title("🏦 Bộ Lọc Nhóm Ngành VN")
  st.caption(f"Dữ liệu cập nhật: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")
  if st.button("🔄 Cập nhật BCTC & Giá ngành", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

  st.divider()

  # Thống kê tổng số lĩnh vực & nhóm ngành
  all_sectors = sorted(df_all["Lĩnh vực"].unique().tolist())
  all_industries = sorted(df_all["Nhóm ngành"].unique().tolist())
  st.info(
      f"📊 Toàn thị trường hiện có **{len(all_sectors)} Lĩnh vực lớn** "
      f"và **{len(all_industries)} Nhóm ngành chi tiết** ({len(df_all)} cổ phiếu)."
  )

  filter_level = st.radio(
      "Chế độ lọc ngành:",
      options=["Theo Nhóm ngành chi tiết (VD: Ngân hàng, Thép, Chứng khoán...)", "Theo Lĩnh vực lớn (20 nhóm cấp 1)"],
  )

  if filter_level.startswith("Theo Nhóm ngành chi tiết"):
    # Ưu tiên đặt nhóm Ngân hàng lên đầu mặc định để người dùng thấy ngay ví dụ
    bank_industries = [x for x in all_industries if "Banks" in x]
    default_idx = all_industries.index(bank_industries[0]) if bank_industries else 0
    selected_group = st.selectbox(
        "🏭 Chọn Nhóm ngành cần Bot so sánh:",
        options=all_industries,
        index=default_idx,
    )
    df_group = df_all[df_all["Nhóm ngành"] == selected_group].copy()
  else:
    default_sec_idx = 0
    for i, s in enumerate(all_sectors):
      if "Tài chính" in s:
        default_sec_idx = i
        break
    selected_group = st.selectbox(
        "🌐 Chọn Lĩnh vực lớn:",
        options=all_sectors,
        index=default_sec_idx,
    )
    df_group = df_all[df_all["Lĩnh vực"] == selected_group].copy()

  min_vol_filter = st.number_input(
      "Lọc thanh khoản tối thiểu (CP/phiên):",
      min_value=0,
      max_value=50_000_000,
      value=10_000,
      step=10_000,
  )
  if min_vol_filter > 0:
    df_filtered = df_group[df_group["Khối lượng"] >= min_vol_filter].copy()
    if df_filtered.empty:
      df_filtered = df_group.copy()
  else:
    df_filtered = df_group.copy()

# ==========================================
# GIAO DIỆN CHÍNH: TỔNG HỢP NGÀNH & BOT KHUYẾN NGHỊ MUA
# ==========================================
st.title("🤖 Bot Phân Tích & So Sánh Cổ Phiếu Cùng Ngành (BCTC Cả Năm)")

tab_bot, tab_overview = st.tabs([
    f"🏆 Bot So Sánh Ngành: {selected_group}",
    f"🗂️ Tổng Hợp Tất Cả {len(all_industries)} Nhóm Ngành Chứng Khoán VN",
])

with tab_bot:
  is_bank = "Bank" in selected_group or "Ngân hàng" in selected_group
  df_ranked = score_sector_peers(df_filtered, is_bank_sector=is_bank)

  if df_ranked.empty:
    st.warning("Nhóm ngành này hiện chưa có mã đạt điều kiện lọc.")
  else:
    top1 = df_ranked.iloc[0]
    top_buy = df_ranked[df_ranked["Khuyến nghị Bot"].str.contains("MUA")].head(3)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số cổ phiếu cùng ngành", f"{len(df_ranked)} mã")
    c2.metric("Ứng viên số 1 ngành", f"{top1['Mã CK']} ({top1['Sàn']})", delta=f"Điểm BCTC: {top1['Điểm BCTC']}/100")
    c3.metric("Xác suất tăng ước tính", f"{top1['Xác suất tăng (%)']}%", delta=f"ROE FY: {top1['ROE FY (%)']}%")
    c4.metric("Mức độ rủi ro ước tính", f"{top1['Rủi ro (%)']}%", delta=f"P/E: {top1['P/E']}x")

    # Hộp kết luận của Bot
    rec_lines = ""
    for _, r in df_ranked.head(3).iterrows():
      badge_color = "#00C853" if "ƯU TIÊN" in r["Khuyến nghị Bot"] else ("#38BDF8" if "MUA" in r["Khuyến nghị Bot"] else "#FACC15")
      rec_lines += (
          f"<div style='margin-bottom:6px;'>"
          f"<b>#{int(r['Hạng'])} {r['Mã CK']}</b> ({r['Doanh nghiệp']}) — "
          f"<span style='color:{badge_color}; font-weight:700;'>{r['Khuyến nghị Bot']}</span> | "
          f"Xác suất tăng: <b>{r['Xác suất tăng (%)']}%</b> | Rủi ro: <b>{r['Rủi ro (%)']}%</b> | "
          f"<span style='color:#9CA3AF;'>{r['Luận điểm BCTC']}</span>"
          f"</div>"
      )

    st.markdown(
        f"""
        <div class="bot-box">
          <div class="bot-header">💡 KẾT LUẬN SO SÁNH BCTC CẢ NĂM — NGÀNH: {selected_group.upper()}</div>
          <div style="margin-bottom:10px; color:#CBD5E1;">
            Bot đã đối chiếu <b>ROE cả năm, ROA cả năm, Tăng trưởng Doanh thu/EPS YoY, Định giá P/E – P/B</b> và <b>Độ biến động/Đòn bẩy nợ</b> của toàn bộ {len(df_ranked)} doanh nghiệp cùng ngành:
          </div>
          {rec_lines}
          <div style="margin-top:10px; font-size:12px; color:#94A3B8;">
            * Lưu ý: Xác suất tăng và Rủi ro (%) là chỉ số định lượng tương đối từ mô hình chấm điểm BCTC năm & biến động giá lịch sử, dùng để tham khảo phân tích đầu tư.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 📋 Bảng Xếp Hạng & So Sánh Chỉ Số BCTC Cả Năm Trong Ngành")
    show_cols = [
        "Hạng", "Mã CK", "Sàn", "Giá Khớp", "% Ngày",
        "Điểm BCTC", "Xác suất tăng (%)", "Rủi ro (%)", "Khuyến nghị Bot",
        "ROE FY (%)", "ROA FY (%)", "TT Doanh thu FY (%)", "TT EPS FY (%)",
        "P/E", "P/B", "Nợ/VCSH", "Cổ tức (%)", "Vốn hóa (Tỷ)",
    ]

    def style_bot_action(val):
      if "ƯU TIÊN MUA" in str(val):
        return "color: #00C853; font-weight: bold;"
      if "MUA THĂM DÒ" in str(val):
        return "color: #38BDF8; font-weight: bold;"
      if "TRÁNH" in str(val):
        return "color: #FF3B30; font-weight: bold;"
      return "color: #FACC15;"

    styled_rank = df_ranked[show_cols].style.map(style_bot_action, subset=["Khuyến nghị Bot"]).format(
        {
            "Giá Khớp": "{:.2f}",
            "% Ngày": "{:+.2f}%",
            "Điểm BCTC": "{:.1f}",
            "Xác suất tăng (%)": "{:.1f}%",
            "Rủi ro (%)": "{:.1f}%",
            "ROE FY (%)": "{:.2f}%",
            "ROA FY (%)": "{:.2f}%",
            "TT Doanh thu FY (%)": "{:+.2f}%",
            "TT EPS FY (%)": "{:+.2f}%",
            "P/E": "{:.2f}",
            "P/B": "{:.2f}",
            "Nợ/VCSH": "{:.2f}",
            "Cổ tức (%)": "{:.2f}%",
            "Vốn hóa (Tỷ)": "{:,.1f}",
        },
        na_rep="—",
    )
    st.dataframe(styled_rank, use_container_width=True, height=420, hide_index=True)

    # Biểu đồ trực quan so sánh Xác suất tăng vs Rủi ro của các mã trong ngành
    col_g1, col_g2 = st.columns([1.15, 1.25])
    with col_g1:
      st.subheader("📊 Ma trận Xác suất tăng vs Rủi ro trong ngành")
      top_plot = df_ranked.head(15)
      fig_scatter = go.Figure()
      fig_scatter.add_trace(
          go.Scatter(
              x=top_plot["Rủi ro (%)"],
              y=top_plot["Xác suất tăng (%)"],
              mode="markers+text",
              text=top_plot["Mã CK"],
              textposition="top center",
              marker=dict(
                  size=14,
                  color=top_plot["Điểm BCTC"],
                  colorscale="Viridis",
                  showscale=True,
                  colorbar=dict(title="Điểm BCTC"),
              ),
          )
      )
      fig_scatter.update_layout(
          template="plotly_dark",
          height=410,
          xaxis_title="Mức độ Rủi ro (%) — Càng thấp càng an toàn",
          yaxis_title="Xác suất tăng (%) — Càng cao càng tiềm năng",
          margin=dict(l=15, r=15, t=25, b=20),
      )
      st.plotly_chart(fig_scatter, use_container_width=True)

    with col_g2:
      st.subheader("📈 Biểu đồ TradingView mã top ngành")
      inspect_sym = st.selectbox(
          "Xem đồ thị mã trong nhóm ngành đang chọn:",
          options=df_ranked["Mã CK"].tolist(),
          index=0,
      )
      tv_t = df_ranked[df_ranked["Mã CK"] == inspect_sym].iloc[0]["TV_Ticker"]
      render_tv_widget(tv_t, height=350)

with tab_overview:
  st.subheader(f"Danh Mục Toàn Bộ {len(all_sectors)} Lĩnh Vực & {len(all_industries)} Nhóm Ngành Chứng Khoán VN")
  summary_ind = (
      df_all.groupby(["Lĩnh vực", "Nhóm ngành"], as_index=False)
      .agg(
          Số_mã=("Mã CK", "count"),
          Tổng_vốn_hóa_Tỷ=("Vốn hóa (Tỷ)", "sum"),
          ROE_FY_trung_vị=("ROE FY (%)", "median"),
          PE_trung_vị=("P/E", "median"),
          Mã_tiêu_biểu=("Mã CK", lambda s: ", ".join(s.head(5))),
      )
      .sort_values(by="Tổng_vốn_hóa_Tỷ", ascending=False)
      .reset_index(drop=True)
  )
  st.dataframe(
      summary_ind.style.format(
          {
              "Tổng_vốn_hóa_Tỷ": "{:,.0f}",
              "ROE_FY_trung_vị": "{:.2f}%",
              "PE_trung_vị": "{:.2f}",
          },
          na_rep="—",
      ),
      use_container_width=True,
      height=540,
      hide_index=True,
  )
